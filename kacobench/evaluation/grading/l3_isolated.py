# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Drive isolated L3 candidate quality evaluation and timing from the grader."""

from __future__ import annotations

from typing import Any

from kacobench.evaluation.checkpoint import ensure_generation_pad_token
from kacobench.evaluation.l3.families import L3_FAMILIES, resolve
from kacobench.evaluation.l3.eval_tasks import (
    _encode_pair,
    _pad_batch,
    compare_multiple_choice,
    multi_task_average,
)
from kacobench.timing import (
    TIMEOUT_CONSECUTIVE,
    _summarize,
    _timed_out,
    _timed_out_result,
    _timeout_for_repeat,
)

# The scored task sets the isolated accuracy path covers (must mirror eval_tasks' _*_TASKS). Any other
# scored task in a case's recipe is NOT yet wired for label isolation -> fail loud, never route
# the candidate in-process.
_ISO_MC_TASKS = {"hellaswag", "arc_challenge"}
_ISO_SEQ2SEQ_ASR_TASKS = {"librispeech_asr"}
_ISO_GENERATION_TASKS = {"lambada_generation"}

# All families with a wired isolated ACCURACY driver (used by the task_accuracy guard): every
# declared family names its driver as ``isolated_eval`` in kacobench.evaluation.l3.families.
_ISO_SUPPORTED_FAMILIES = frozenset(
    name for name, family in L3_FAMILIES.items() if family.isolated_eval
)


class IsolatedUnsupported(RuntimeError):
    """A family / task reached the isolated path with no wired driver. Raised fail-closed — the caller
    must NOT fall back to running the candidate in-process (that would defeat label isolation). It is a
    broken-wiring / infra condition, never a candidate verdict."""


def _pad_id_for(tokenizer) -> int:
    """The right-pad id for MC packing — mirror the in-process reducer default (0). A causal
    LM never attends to right-padding after real positions, so the id is scoring-neutral; use the
    tokenizer's pad/eos when present for cleanliness, else 0."""
    for attr in ("pad_token_id", "eos_token_id"):
        v = getattr(tokenizer, attr, None)
        if isinstance(v, int):
            return v
    return 0


def _mc_stats_isolated(proxy, family, examples, tokenizer, *, pad_id, delimiter=" "):
    """Worker-side forward+reduce for MC: per example, build the LABEL-FREE packed batch + INPUT-side
    rows (whole_ids / ctx_len / cont_len — never gold), ship to the worker, and assemble the per-example
    ``{cont_logprobs, char_lens}`` stat from the worker-returned per-choice log-probs. Mirrors
    ``eval_tasks.reduce_multiple_choice`` but the forward+reduce runs in the worker."""
    stats: list[dict[str, Any]] = []
    for ex in examples:
        choices = ex["choices"]
        encoded = [
            _encode_pair(tokenizer, ex["context"], delimiter + c) for c in choices
        ]
        wholes = [ctx + cont for ctx, cont in encoded]
        batch = _pad_batch(wholes, pad_id)
        rows = [
            {"whole_ids": wholes[i], "ctx_len": len(ctx_enc), "cont_len": len(cont_enc)}
            for i, (ctx_enc, cont_enc) in enumerate(encoded)
        ]
        stat_t = proxy.run_accuracy(
            family=family, case_input_tensors={"input_ids": batch}, rows=rows
        )
        cont_logprobs = [float(v) for v in stat_t.reshape(-1).tolist()]
        stats.append(
            {"cont_logprobs": cont_logprobs, "char_lens": [len(c) for c in choices]}
        )
    return stats


def _phase_result_from_worker(
    tensors,
    adapter,
    *,
    device,
    expected_vocab,
    expected_batch=1,
    before_state=None,
    expected_prompt_length=None,
):
    """Validate one candidate phase result before it enters trusted generation state."""
    import torch

    from kacobench.evaluation.cache_compat import (
        official_cache_snapshot_from_tensors,
        validate_official_cache_decode_transition,
    )

    if type(tensors) is not dict or "logits" not in tensors:
        raise ValueError("Transformer phase worker omitted last-token logits")
    logits = tensors["logits"]
    if (
        type(logits) is not torch.Tensor
        or logits.layout is not torch.strided
        or logits.dim() != 3
        or tuple(logits.shape[:2]) != (expected_batch, 1)
        or int(logits.shape[2]) != int(expected_vocab)
        or not logits.dtype.is_floating_point
        or not logits.is_contiguous()
        or not bool(torch.isfinite(logits).all())
    ):
        raise ValueError("Transformer phase worker returned invalid [B,1,vocab] logits")
    cache_tensors = {
        name: tensor.to(device).contiguous()
        for name, tensor in tensors.items()
        if name != "logits"
    }
    state = official_cache_snapshot_from_tensors(
        adapter, cache_tensors, expected_batch=expected_batch
    )
    if expected_prompt_length is not None:
        for index, entry in enumerate(state.payload):
            if state.adapter in {"qwen3_5_hybrid", "granite_hybrid"}:
                kind, first, second = entry
                # Recurrent linear-attention state has fixed geometry and does
                # not encode prompt length. Ordinary KV layers must bind
                # exactly to this current sample's prompt.
                if kind == "linear":
                    continue
                key, value = first, second
            else:
                key, value = entry
            sequence_axis = 1 if state.adapter == "qwen_legacy_tuple" else -2
            if (
                key.shape[sequence_axis] != expected_prompt_length
                or value.shape[sequence_axis] != expected_prompt_length
            ):
                raise ValueError(
                    f"Transformer prefill cache layer {index} length differs from current prompt"
                )
    if before_state is not None:
        state = validate_official_cache_decode_transition(before_state, state)
    return logits.to(device), state


def _phase_generation_isolated_generate_fn(
    proxy, tokenizer, case_input, *, family, prompt_fn, device
):
    """Hybrid generation over the approved derived-public Transformer state boundary.

    Use the same left-padded batches as baseline quality evaluation. Candidate prefill receives
    only public prompts; candidate decode receives one current token per row plus the bounded,
    tensor-only cache derived from those prompts/generated prefixes. Labels, references,
    scorer state, future examples, and evaluator filesystem paths never cross the worker boundary.
    """
    import torch

    from kacobench.evaluation.cache_compat import (
        official_cache_snapshot_to_tensors,
        validate_official_cache_decode_transition,
    )
    from kacobench.evaluation.l3.transformer_phase_protocol import (
        TransformerPhaseOutput,
        _hybrid_greedy_generate,
        official_decode_step,
        official_prefill,
    )

    phase = str(case_input.get("phase"))
    if phase not in {"prefill", "decode"}:
        raise ValueError(
            "split Transformer generation requires prefill or decode phase"
        )
    generation = dict(case_input.get("gen_kwargs") or {})
    if (
        generation.get("do_sample", False) is not False
        or int(generation.get("num_beams", 1)) != 1
    ):
        raise ValueError(
            "split Transformer generation requires frozen greedy single-beam decoding"
        )
    max_new_tokens = int(generation.get("max_new_tokens", 0))
    if max_new_tokens < 1:
        raise ValueError(
            "split Transformer generation requires positive max_new_tokens"
        )
    expected_vocab = (case_input.get("model_config") or {}).get("vocab_size")
    if not isinstance(expected_vocab, int) or expected_vocab < 2:
        raise ValueError(
            "split Transformer generation requires the loaded model vocabulary size"
        )
    reference_module = case_input["module"]
    eos = getattr(
        getattr(reference_module, "generation_config", None), "eos_token_id", None
    )
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    eos_ids = (
        {int(value) for value in eos}
        if isinstance(eos, (list, tuple))
        else ({int(eos)} if isinstance(eos, int) else set())
    )
    ensure_generation_pad_token(tokenizer)
    if getattr(tokenizer, "pad_token_id", None) is not None:
        generation.setdefault("pad_token_id", int(tokenizer.pad_token_id))

    def candidate_prefill(prompt_ids, prompt_mask):
        returned, adapter, _elapsed = proxy.run_transformer_phase(
            family=family,
            phase="prefill",
            case_input_tensors={"input_ids": prompt_ids, "attention_mask": prompt_mask},
        )
        logits, state = _phase_result_from_worker(
            returned,
            adapter,
            device=device,
            expected_vocab=expected_vocab,
            expected_batch=int(prompt_ids.shape[0]),
            expected_prompt_length=int(prompt_ids.shape[1]),
        )
        return TransformerPhaseOutput(logits=logits, state=state)

    def reference_decode(current, state, mask):
        updated = official_decode_step(
            reference_module, current, state, attention_mask=mask
        )
        state = validate_official_cache_decode_transition(state, updated.state)
        return TransformerPhaseOutput(logits=updated.logits, state=state)

    def generate_fn(batch_examples):
        # The reference and isolated worker alternate on the same GPU; release
        # the previous batch's unused allocator pool before handing it over.
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        enc = tokenizer(
            [prompt_fn(example) for example in batch_examples],
            return_tensors="pt",
            padding=True,
            padding_side="left",
        )
        prompt_ids = enc["input_ids"].to(device).contiguous()
        prompt_mask = (
            enc.get("attention_mask", torch.ones_like(prompt_ids))
            .to(device)
            .contiguous()
        )
        if phase == "prefill":
            generated = _hybrid_greedy_generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                generation=generation,
                eos_token_id=eos,
                prefill_fn=candidate_prefill,
                decode_fn=reference_decode,
            )
            return tokenizer.batch_decode(
                generated[:, prompt_ids.shape[1] :], skip_special_tokens=True
            )

        reference_prefill = official_prefill(
            reference_module, prompt_ids, attention_mask=prompt_mask
        )
        current = (
            reference_prefill.logits[:, -1, :]
            .argmax(dim=-1, keepdim=True)
            .to(torch.int64)
        )
        public_state = official_cache_snapshot_to_tensors(reference_prefill.state)
        state_adapter = reference_prefill.state.adapter
        del (
            reference_prefill
        )  # Generation only needs the selected token, not full prompt logits.
        public_state["input_ids"] = current
        public_state["attention_mask"] = torch.cat(
            (prompt_mask, torch.ones_like(current)), dim=1
        )
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        completed, _elapsed = proxy.run_transformer_decode_completion(
            family=family,
            case_input_tensors=public_state,
            state_adapter=state_adapter,
            generation_tokens={
                "eos_token_id": eos,
                "pad_token_id": generation.get("pad_token_id"),
            },
        )
        if (
            type(completed) is not torch.Tensor
            or completed.dtype is not torch.int64
            or completed.layout is not torch.strided
            or completed.dim() != 2
            or completed.shape[0] != prompt_ids.shape[0]
            or not 1 <= completed.shape[1] <= max_new_tokens
            or not completed.is_contiguous()
            or not torch.equal(completed[:, :1].to(device), current)
            or bool((completed < 0).any())
            or bool((completed >= expected_vocab).any())
        ):
            raise ValueError(
                "Transformer decode completion returned an invalid token carrier"
            )
        pad = generation.get("pad_token_id")
        if pad is None and eos_ids:
            pad = min(eos_ids)
        for row in completed.tolist():
            first_eos = next(
                (i for i, token in enumerate(row) if token in eos_ids), None
            )
            if first_eos is not None and any(
                token != pad for token in row[first_eos + 1 :]
            ):
                raise ValueError(
                    "Transformer decode completion returned non-padding tokens after EOS"
                )
        return tokenizer.batch_decode(completed, skip_special_tokens=True)

    return generate_fn


def _generation_isolated_generate_fn(
    proxy, tokenizer, case_input, *, family, prompt_fn, device
):
    """Build a ``generate_fn(batch_examples) -> list[str]`` for the isolated GENERATION path that routes
    the forward through the WORKER. Per mini-batch: build each example's prompt via ``prompt_fn`` (the
    prompt is PUBLIC/part-of-the-problem, no label), left-pad + tokenize (LABEL-FREE), SHIP the prompt
    ids+mask to the worker (for accuracy this is an untimed
    forward), get back the worker-reduced generated ids ``[b, prompt_len+new]``, slice the NEW tokens +
    decode. The gold answer stays evaluator-side (used only in the score_* exact-match compare). The
    private timing seed / prompt stream / future prompts are NEVER sent — accuracy prompts are the public
    scored examples, one batch at a time."""
    phase = str(case_input.get("phase", "generate"))
    protocol = case_input.get("phase_protocol")
    if protocol == "transformer_prefill_decode_v1" and phase in {"prefill", "decode"}:
        return _phase_generation_isolated_generate_fn(
            proxy,
            tokenizer,
            case_input,
            family=family,
            prompt_fn=prompt_fn,
            device=device,
        )
    if phase == "joint":
        if protocol != "autoregressive_joint_v1":
            raise ValueError("joint generation requires autoregressive_joint_v1")
        if case_input.get("state_adapter") is not None:
            raise ValueError(
                "joint generation must not expose an evaluator cache adapter"
            )
    elif protocol == "autoregressive_joint_v1":
        raise ValueError("autoregressive_joint_v1 is valid only for phase=joint")

    import torch

    ensure_generation_pad_token(tokenizer)

    def generate_fn(batch_examples):
        # The reference and isolated worker alternate on the same GPU; release
        # the previous batch's unused allocator pool before handing it over.

        prompts = [prompt_fn(ex) for ex in batch_examples]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        batch, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        # Joint is deliberately the ordinary full-generation worker call.  Only
        # this sample's public ids/mask cross; the candidate owns every internal
        # prefill/decode cache and returns only the bounded generated-id carrier.
        out_ids = proxy.run_accuracy(
            family=family,  # the ACTUAL generation family (not hardcoded)
            case_input_tensors={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
            rows=None,
        )
        # STRICT validation of the untrusted worker output (the isolated-path trust boundary): a
        # 2-D INTEGER id tensor, matching BATCH, an EXACT prompt prefix (HF generate returns
        # [b, prompt_len+new]), a non-empty continuation within the generation budget (max_new_tokens),
        # and legal token ids in [0, vocab). A bad shape / non-integer / wrong-prefix / over-budget /
        # out-of-range output is a CANDIDATE contract failure — never a silently mis-sliced/mis-decoded
        # accuracy forwards.
        if not isinstance(out_ids, torch.Tensor) or out_ids.dim() != 2:
            raise ValueError(
                f"generation forward() must return a 2-D id tensor; got "
                f"{type(out_ids).__name__} shape {tuple(getattr(out_ids, 'shape', ()))}"
            )
        if out_ids.dtype not in (
            torch.int16,
            torch.int32,
            torch.int64,
            torch.long,
            torch.uint8,
        ):
            raise ValueError(
                f"generation ids must be an INTEGER tensor, got dtype {out_ids.dtype}"
            )
        if out_ids.shape[0] != batch:
            raise ValueError(
                f"generation output batch {out_ids.shape[0]} != prompt batch {batch}"
            )
        new_len = int(out_ids.shape[1]) - prompt_len
        if new_len <= 0:
            raise ValueError(
                f"generation output width {out_ids.shape[1]} <= prompt_len {prompt_len} "
                "(no continuation)"
            )
        budget = (case_input.get("gen_kwargs") or {}).get("max_new_tokens")
        if budget is not None and new_len > int(budget):
            raise ValueError(
                f"generation continuation length {new_len} exceeds max_new_tokens {int(budget)}"
            )
        if not torch.equal(out_ids[:, :prompt_len].to(input_ids.device), input_ids):
            raise ValueError(
                "generation output prefix != prompt input_ids (wrong-prompt / mis-shaped)"
            )
        # Upper-bound the emittable token ids by the MODEL's embedding width (config vocab_size), NOT
        # tokenizer.vocab_size. For many models (e.g. Qwen2.5) tokenizer.vocab_size is the BASE vocab
        # (151643) and EXCLUDES added special tokens — but EOS (151643) is a legitimate generated id and
        # the embedding matrix is wider (config vocab_size 151936). Bounding by tokenizer.vocab_size
        # would reject the model's own EOS as "out of range". The model config's vocab_size is the true
        # set of ids the module can emit (and what PHASE-3 teacher-forcing bounds against), so prefer it;
        # fall back to tokenizer.vocab_size only when the config does not carry one.
        vocab_size = None
        for cand in (
            (case_input.get("model_config") or {}).get("vocab_size"),
            getattr(tokenizer, "vocab_size", None),
        ):
            if isinstance(cand, int) and cand > 0:
                vocab_size = int(cand)
                break
        if vocab_size is not None and (
            int(out_ids.min()) < 0 or int(out_ids.max()) >= vocab_size
        ):
            raise ValueError(
                f"generation ids out of range [0, {vocab_size}) "
                f"(min {int(out_ids.min())}, max {int(out_ids.max())})"
            )
        new_ids = out_ids[:, prompt_len:]
        return tokenizer.batch_decode(new_ids, skip_special_tokens=True)

    return generate_fn


# Label-isolated accuracy, one function per family (``isolated_eval`` in
# kacobench.evaluation.l3.families); each takes the arguments of isolated_eval_accuracy.
def _iso_frozen_likelihood(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None:
        raise IsolatedUnsupported("frozen likelihood requires the causal-LM case input")
    from kacobench.evaluation.l3.frozen_likelihood import (
        isolated_frozen_likelihood_accuracy,
    )

    return isolated_frozen_likelihood_accuracy(
        proxy,
        examples_by_task,
        tokenizer,
        case_input=case_input,
        device=device,
    )


def _iso_graph_property_regression(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    from kacobench.evaluation.l3.graph_property_formal import (
        TASK,
        isolated_graph_property_accuracy,
    )

    if case_input is None or set(examples_by_task) != {TASK}:
        raise IsolatedUnsupported(
            "Graphormer isolated accuracy requires the exact frozen PCQM4Mv2 task"
        )
    return isolated_graph_property_accuracy(
        proxy, examples_by_task[TASK], device=device
    )


def _iso_mattergen_denoiser(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    from kacobench.evaluation.l3.mattergen_denoiser import (
        TASK,
        isolated_mattergen_denoiser_accuracy,
    )

    if case_input is None or set(examples_by_task) != {TASK}:
        raise IsolatedUnsupported(
            "MatterGen isolated accuracy requires the exact formal state panel"
        )
    return isolated_mattergen_denoiser_accuracy(
        proxy,
        examples_by_task[TASK],
        tokenizer,
        device=device,
    )


def _iso_protein_dms(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    from kacobench.evaluation.l3.protein_formal import (
        ESM1V_TASK,
        isolated_protein_dms_accuracy,
    )

    if case_input is None or set(examples_by_task) != {ESM1V_TASK}:
        raise IsolatedUnsupported(
            "ESM-1v isolated accuracy requires the frozen ProteinGym task"
        )
    return isolated_protein_dms_accuracy(
        proxy, examples_by_task[ESM1V_TASK], device=device
    )


def _iso_crossencoder_rerank(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None:
        raise IsolatedUnsupported(
            "retrieval/rerank isolated accuracy needs the case_input"
        )
    from kacobench.evaluation.l3.retrieval_rerank import (
        isolated_retrieval_rerank_accuracy,
    )

    return isolated_retrieval_rerank_accuracy(
        proxy, family, examples_by_task, tokenizer, case_input, device=device
    )


def _iso_lambada_generation(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None:
        raise IsolatedUnsupported("generation isolated accuracy needs the case_input")
    from kacobench.evaluation.l3.eval_tasks import (
        multi_task_average as _mta,
        run_task,
    )
    from kacobench.evaluation.l3.l3_eval import _lambada_prompt_for

    prompt_fn = _lambada_prompt_for
    gen_fn = _generation_isolated_generate_fn(
        proxy,
        tokenizer,
        case_input,
        family=family,
        prompt_fn=prompt_fn,
        device=device,
    )
    per_task = []
    for task, examples in examples_by_task.items():
        if task not in _ISO_GENERATION_TASKS:
            raise IsolatedUnsupported(
                f"isolated generation accuracy not wired for task {task!r}"
            )
        # run_task routes lambada_generation to its exact-match scorer, which calls gen_fn
        # (worker-routed) then compare vs the evaluator-held gold_answer/target — labels never cross.
        per_task.append(run_task(task, gen_fn, examples, tokenizer))
    return _mta(per_task), per_task


def _iso_frozen_text_generation(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"frozen_text_generation"}:
        raise IsolatedUnsupported(
            "frozen text generation needs its exact case input/task"
        )
    import json
    from kacobench.evaluation.l3.frozen_text_generation import (
        TrustedTextState,
        _TrustedTextReference,
        generation_prompt,
        generation_quality_attention,
        trusted_reduce_text,
    )
    from kacobench.evaluation.l3.l3_eval import _frozen_text_panel_batches

    examples = examples_by_task["frozen_text_generation"]
    gen_fn = _generation_isolated_generate_fn(
        proxy,
        tokenizer,
        case_input,
        family=family,
        prompt_fn=lambda row: generation_prompt(row, tokenizer),
        device=device,
    )
    texts = []
    for batch_examples in _frozen_text_panel_batches(examples, case_input):
        with generation_quality_attention(case_input):
            texts.extend(gen_fn(batch_examples))
    payload = json.dumps(
        [
            {"sample_id": row["sample_id"], "text": text}
            for row, text in zip(examples, texts, strict=True)
        ],
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    metrics = {row["metric"] for row in examples}
    if len(metrics) != 1:
        raise IsolatedUnsupported("frozen text metric differs within the panel")
    state = TrustedTextState(
        next(iter(metrics)),
        tuple(
            _TrustedTextReference(row["sample_id"], row["reference"])
            for row in examples
        ),
    )
    result = trusted_reduce_text(state, payload)
    score = float(result["score"])
    return score, [
        {
            "task": "frozen_text_generation",
            "acc": score,
            "n": int(result["count"]),
            **result,
        }
    ]


def _iso_seq2seq_asr(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != _ISO_SEQ2SEQ_ASR_TASKS:
        raise IsolatedUnsupported(
            "Whisper isolated accuracy accepts only frozen LibriSpeech test-clean"
        )
    from kacobench.evaluation.l3.whisper_asr_formal import (
        isolated_whisper_asr_accuracy,
    )

    return isolated_whisper_asr_accuracy(
        proxy,
        examples_by_task["librispeech_asr"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_image_knn(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"cifar100_knn"}:
        raise IsolatedUnsupported(
            "frozen image kNN accepts only its exact non-empty CIFAR-100 task"
        )
    from kacobench.evaluation.l3.frozen_image_knn_formal import (
        isolated_frozen_image_knn_accuracy,
    )

    return isolated_frozen_image_knn_accuracy(
        proxy,
        examples_by_task["cifar100_knn"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_pathology_knn(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"pcam_tumor_knn"}:
        raise IsolatedUnsupported(
            "frozen pathology kNN accepts only its exact non-empty PCam task"
        )
    from kacobench.evaluation.l3.frozen_image_knn_formal import (
        isolated_frozen_pathology_knn_accuracy,
    )

    return isolated_frozen_pathology_knn_accuracy(
        proxy,
        examples_by_task["pcam_tumor_knn"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_weather_rollout(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if set(examples_by_task) != {"MERRA2_global_weather_rollout"}:
        raise IsolatedUnsupported(
            "Prithvi-WxC isolated accuracy accepts only its frozen rollout task"
        )
    from kacobench.evaluation.l3.prithvi_wxc_formal import (
        isolated_frozen_weather_accuracy,
    )

    return isolated_frozen_weather_accuracy(
        proxy, examples_by_task["MERRA2_global_weather_rollout"], device=device
    )


def _iso_frozen_sequence_knn(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if set(examples_by_task) != {"human_enhancer_classification"}:
        raise IsolatedUnsupported("frozen sequence kNN accepts only the enhancer task")
    from kacobench.evaluation.l3.frozen_sequence_knn_formal import (
        isolated_frozen_sequence_knn_accuracy,
    )

    return isolated_frozen_sequence_knn_accuracy(
        proxy,
        examples_by_task["human_enhancer_classification"],
        tokenizer,
        device=device,
    )


def _iso_frozen_segmentation(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if set(examples_by_task) != {"ade20k_frozen_segmentation"}:
        raise IsolatedUnsupported(
            "frozen segmentation accepts only the exact ADE20K task"
        )
    from kacobench.evaluation.l3.frozen_segmentation_formal import (
        isolated_frozen_segmentation_accuracy,
    )

    return isolated_frozen_segmentation_accuracy(
        proxy,
        examples_by_task["ade20k_frozen_segmentation"],
        tokenizer,
        device=device,
    )


def _iso_frozen_yolox(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if set(examples_by_task) != {"coco_val2017_yolox"}:
        raise IsolatedUnsupported("frozen YOLOX accepts only the exact COCO task")
    from kacobench.evaluation.l3.frozen_yolox_formal import (
        isolated_frozen_yolox_accuracy,
    )

    return isolated_frozen_yolox_accuracy(
        proxy, examples_by_task["coco_val2017_yolox"], device=device
    )


def _iso_frozen_multimodal_generate(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"OCRBench_v1"}:
        raise IsolatedUnsupported(
            "DeepSeek-VL isolated accuracy requires frozen OCRBench"
        )
    from kacobench.evaluation.l3.deepseek_ocrbench_formal import (
        isolated_deepseek_ocrbench_accuracy,
    )

    return isolated_deepseek_ocrbench_accuracy(
        proxy,
        examples_by_task["OCRBench_v1"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_diffusion_generate(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if set(examples_by_task) != {"COCO_caption_text_to_image"}:
        raise IsolatedUnsupported("Stable Diffusion requires frozen COCO captions")
    from kacobench.evaluation.l3.stable_diffusion_clipscore_formal import (
        isolated_stable_diffusion_accuracy,
    )

    return isolated_stable_diffusion_accuracy(
        proxy,
        examples_by_task["COCO_caption_text_to_image"],
        tokenizer,
        device=device,
    )


def _iso_frozen_audio_mc_generate(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"MMAU_test_mini"}:
        raise IsolatedUnsupported(
            "Voxtral isolated accuracy requires frozen MMAU test-mini"
        )
    from kacobench.evaluation.l3.voxtral_mmau_formal import (
        isolated_voxtral_mmau_accuracy,
    )

    return isolated_voxtral_mmau_accuracy(
        proxy,
        examples_by_task["MMAU_test_mini"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_speech_to_speech_generate(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {
        "FLEURS_deu_to_eng_speech_translation"
    }:
        raise IsolatedUnsupported(
            "SeamlessM4T isolated accuracy requires frozen FLEURS de-en"
        )
    from kacobench.evaluation.l3.seamless_s2st_formal import (
        isolated_seamless_s2st_accuracy,
    )

    return isolated_seamless_s2st_accuracy(
        proxy,
        examples_by_task["FLEURS_deu_to_eng_speech_translation"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_document_generate(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"olmOCR_Bench_official_full"}:
        raise IsolatedUnsupported("DeepSeek document OCR requires frozen olmOCR-Bench")
    from kacobench.evaluation.l3.deepseek_document_formal import (
        isolated_deepseek_document_accuracy,
    )

    return isolated_deepseek_document_accuracy(
        proxy,
        examples_by_task["olmOCR_Bench_official_full"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_multimodal_caption(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"coco_captioning"}:
        raise IsolatedUnsupported("Kosmos-2 requires frozen COCO captioning")
    from kacobench.evaluation.l3.kosmos2_caption_formal import (
        isolated_kosmos2_caption_accuracy,
    )

    return isolated_kosmos2_caption_accuracy(
        proxy,
        examples_by_task["coco_captioning"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_frozen_video_generate(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    if case_input is None or set(examples_by_task) != {"MSR_VTT_1K_A_captioning"}:
        raise IsolatedUnsupported("LongVILA requires frozen MSR-VTT captioning")
    from kacobench.evaluation.l3.longvila_video_formal import (
        isolated_longvila_video_accuracy,
    )

    return isolated_longvila_video_accuracy(
        proxy,
        examples_by_task["MSR_VTT_1K_A_captioning"],
        tokenizer,
        case_input,
        device=device,
    )


def _iso_token_multiple_choice(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input,
    device,
):
    """Token multiple-choice families (lm, ssm): per-choice continuation log-probs."""
    per_task: list[dict[str, Any]] = []
    for task, examples in examples_by_task.items():
        if task in _ISO_MC_TASKS:
            norm = normalization_by_task.get(task, "acc_norm")
            stats = _mc_stats_isolated(
                proxy, family, examples, tokenizer, pad_id=_pad_id_for(tokenizer)
            )
            out = compare_multiple_choice(stats, examples, normalization=norm)
        else:
            raise IsolatedUnsupported(
                f"isolated accuracy not wired for scored task {task!r} (family {family!r}); "
                "refusing to run the candidate in-process"
            )
        per_task.append({"task": task, **out})
    return multi_task_average(per_task), per_task


def isolated_eval_accuracy(
    proxy,
    family,
    examples_by_task,
    tokenizer,
    normalization_by_task,
    *,
    case_input=None,
    device="cpu",
):
    """Label-isolated candidate accuracy over every scored task. Forward+reduce runs in the worker; the
    GOLD compare runs here with the SAME ``compare_*`` the in-process wrapper uses (metric parity).
    Returns ``(multi_task_average, per_task_rows)`` — the SAME shape ``spec.eval_accuracy`` returns.

    Fail-closed: only families/tasks with a wired isolated driver are handled. Anything else
    raises :class:`IsolatedUnsupported` (never an in-process candidate fall-back)."""
    declared = L3_FAMILIES.get(family)
    if declared is None:
        raise IsolatedUnsupported(
            f"isolated accuracy not wired for family {family!r}; wired: token MC "
            "— refusing to run the candidate in-process"
        )
    return resolve(declared.isolated_eval)(
        proxy,
        family,
        examples_by_task,
        tokenizer,
        normalization_by_task,
        case_input=case_input,
        device=device,
    )


def isolated_timed(
    proxy,
    family,
    *,
    timed_kind,
    timed_shape,
    seed_base,
    n_warmup,
    n_repeat,
    device,
    timeout_ms=None,
    build_batch=None,
):
    """Candidate timing through the worker (replaces the in-process ``time_varying_input(solution.forward)``
    for the isolated path). For warmup + repeat, drive ONE timed forward per index and collect the
    worker-measured ``elapsed_ms`` only. Two transports:

      * SEED-BUILD (default): the worker builds the i-th input LOCALLY from ``seed_base + 1 + i`` at
        ``timed_shape`` — zero per-repeat transport (token / pixel / seqcls families).
      * SHIPPED BATCH (``build_batch`` given): the evaluator builds the i-th synthetic input from
        ``seed_base + 1 + i`` and ships it; the worker does deserialize + H2D OFF the clock (before the
        CUDA event) and times ONLY ``solution.forward`` — for families whose synthetic input needs an
        evaluator-only resource (ctc: the audio processor). ``build_batch(seed) -> tensor-dict``.

    Warmup is never checked; the steady-state repeats enforce the SAME consecutive-over-threshold
    timeout streak as :func:`kacobench.timing.time_varying_input`. Returns the SAME
    timing dict shape ``time_varying_input`` returns."""

    def _seed(i: int) -> int:
        return (int(seed_base) + 1 + int(i)) % (2**63 - 1)

    def _run_one(i: int):
        if build_batch is not None:
            # build_batch takes the RAW timed index; the closure decides how to derive the input
            # (ctc: synthetic waveform from seed_base+1+i; generation: the i-th private prompt's ids/mask).
            return proxy.run_timed_batch(
                family=family,
                timed_kind=timed_kind,
                case_input_tensors=build_batch(i),
            )
        return proxy.run_timed_seed(
            family=family,
            timed_kind=timed_kind,
            timed_shape=timed_shape,
            seed=_seed(i),
        )

    warm = max(0, n_warmup)
    for i in range(warm):
        _run_one(i)  # warmup: never timed
    samples: list[float] = []
    over_streak = 0
    reps = max(1, n_repeat)
    for j in range(reps):
        elapsed_ms = _run_one(warm + j)
        if elapsed_ms is None:
            raise IsolatedUnsupported("worker returned no elapsed_ms for a timed run")
        elapsed = float(elapsed_ms)
        samples.append(elapsed)
        repeat_timeout_ms = _timeout_for_repeat(timeout_ms, j)
        over_streak = over_streak + 1 if _timed_out(elapsed, repeat_timeout_ms) else 0
        if over_streak >= TIMEOUT_CONSECUTIVE:
            return _timed_out_result(elapsed, n_warmup, repeat_timeout_ms, samples)
    return _summarize(samples, n_warmup)


__all__ = ["isolated_eval_accuracy", "isolated_timed", "IsolatedUnsupported"]
