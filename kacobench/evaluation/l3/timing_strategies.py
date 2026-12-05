# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare per-family L3 timing inputs and compose task strategies."""

from __future__ import annotations

from .token_reroll import fresh_token_ids_like
from .timing_inputs import _representative_batch
from kacobench.evaluation.l3.l3_eval import (
    L3TaskSpec,
    _eval_forward,
    _eval_generate,
    _lambada_prompt_for,
)
from kacobench.evaluation.l3.families import l3_family


def _prepare_token_timing(
    *,
    scored_by_task,
    helper,
    case_input,
    params,
    device,
    timed_input_seed=None,
):
    """Shared token-timing core. Times one representative whole-model forward over a token batch.

    Returns ``(make_call, input_for, timing_phase)`` for :func:`kacobench.timing.time_varying_input`:
    ``make_call(fn)`` wraps a forward into ``call((ci, ids))``; ``input_for(i)`` returns a FRESH
    ``(ci, ids)`` for timed call ``i``. Anti-memoization: each timed call re-rolls the
    token batch from a distinct per-call secret seed while the model is held fixed, so a genuinely
    correct solution is unaffected while a forward() that memoized logits keyed on the batch it
    was shown cache-MISSES every repeat and must recompute. ``timed_input_seed`` is the per-run secret
    BASE (each call derives ``base + 1 + i``); ``None`` disables variation (debug only)."""
    rep_ids = _representative_batch(scored_by_task, helper, case_input, device=device)
    declared_phase = str(params.get("phase", "prefill"))
    timing_phase = (
        "choice_loglikelihood_forward"
        if declared_phase == "choice_loglikelihood_forward"
        else "prefill"
    )

    def _ids_for(i):
        if timed_input_seed is None:
            return rep_ids
        seed_i = (int(timed_input_seed) + 1 + int(i)) % (2**63 - 1)
        return fresh_token_ids_like(
            rep_ids, case_input, secret_seed=seed_i, device=device
        )

    def input_for(i):
        return (case_input, _ids_for(i))

    def make_call(fn):
        if declared_phase == "label_loglikelihood":
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                phase_output_logits,
            )

            return lambda x: phase_output_logits(_eval_forward(fn, x[0], x[1]))
        return lambda x: _eval_forward(fn, x[0], x[1])

    return make_call, input_for, timing_phase


def _token_prepare_timing(
    *,
    scored_by_task,
    helper,
    case_input,
    params,
    ref_dtype,
    baseline_fn,
    device,
    timed_input_seed=None,
    n_prompts=None,
):
    """Timing strategy of the token log-likelihood families (lm, ssm, frozen_likelihood)."""
    return _prepare_token_timing(
        scored_by_task=scored_by_task,
        helper=helper,
        case_input=case_input,
        params=params,
        device=device,
        timed_input_seed=timed_input_seed,
    )


def _make_generation_prepare_timing(family, prompt_fn):
    """Time generation on distinct, seeded prompts with a fixed decode budget.

    Only the current tokenized prompt is sent to the candidate. Accuracy keeps
    the case's original generation policy, including EOS stopping.
    """

    def _prepare(
        *,
        scored_by_task,
        helper,
        case_input,
        params,
        ref_dtype,
        baseline_fn,
        device,
        timed_input_seed=None,
        n_prompts=None,
    ):
        from kacobench.evaluation.l3.generation_timing import (
            build_generation_timing_stream,
        )

        tokenizer = helper
        # LAYER 1: a non-repeating secret-seeded stream of DISJOINT timing prompts, one per timed index.
        # n_prompts = n_warmup + n_repeat (the exact number of distinct prompts the timing loop pulls);
        # default 64 covers the L3 default (5+30) with headroom when the caller does not pass it.
        count = int(n_prompts) if n_prompts is not None else 64
        prompt_texts = build_generation_timing_stream(
            family, count, secret_seed=timed_input_seed
        )
        prompts_ids = []
        for ex in prompt_texts:
            enc = tokenizer(
                prompt_fn({"question": ex, "context": ex}), return_tensors="pt"
            )
            prompts_ids.append(
                (enc["input_ids"].to(device), enc["attention_mask"].to(device))
            )

        # Fixed decode budget for timing; scored generation keeps EOS stopping.
        timing_gen_kwargs = dict(case_input.get("gen_kwargs") or {})
        _budget = timing_gen_kwargs.get("max_new_tokens")
        if _budget is not None:
            timing_gen_kwargs["min_new_tokens"] = int(_budget)
        timing_case_input = dict(case_input)
        timing_case_input["gen_kwargs"] = timing_gen_kwargs

        def input_for(i):
            if int(i) >= len(prompts_ids):
                raise IndexError(
                    f"generation timing requested index {i} but only {len(prompts_ids)} distinct "
                    "prompts were built; raise n_prompts (do not recycle)."
                )
            ids, mask = prompts_ids[int(i)]
            return (ids, mask)

        def make_call(fn):
            from kacobench.evaluation.l3.generation_timing import (
                check_timed_generation_length,
            )

            def call(pair):
                out = _eval_generate(fn, timing_case_input, pair[0], pair[1])
                check_timed_generation_length(
                    out, {**timing_case_input, "input_ids": pair[0]}
                )
                return out

            return call

        return make_call, input_for, "generate"

    return _prepare


_lambada_generate_prepare_timing = _make_generation_prepare_timing(
    "lambada_generation", _lambada_prompt_for
)

_frozen_text_generate_prepare_timing = _make_generation_prepare_timing(
    "frozen_text_generation", _lambada_prompt_for
)


def _make_transformer_generation_phase_prepare_timing(fallback, task, prompt_fn):
    """Wrap a generation family with the unified full-prompt prefill/one-step decode ABI."""

    def _prepare(
        *,
        scored_by_task,
        helper,
        case_input,
        params,
        ref_dtype,
        baseline_fn,
        device,
        timed_input_seed=None,
        n_prompts=None,
    ):
        phase = str(params.get("phase", "generate"))
        if phase not in {"prefill", "decode"}:
            return fallback(
                scored_by_task=scored_by_task,
                helper=helper,
                case_input=case_input,
                params=params,
                ref_dtype=ref_dtype,
                baseline_fn=baseline_fn,
                device=device,
                timed_input_seed=timed_input_seed,
                n_prompts=n_prompts,
            )
        del ref_dtype, baseline_fn
        import torch
        from kacobench.evaluation.cache_compat import rebuild_official_transformer_cache
        from kacobench.evaluation.l3.transformer_phase_protocol import official_prefill

        examples = scored_by_task.get(task) or []
        if not examples:
            raise ValueError(f"{task} phase timing requires a prompt")
        count = int(n_prompts) if n_prompts is not None else 64
        offset = (
            0 if timed_input_seed is None else int(timed_input_seed) % len(examples)
        )
        prompts = []
        for index in range(count):
            row = examples[(offset + index) % len(examples)]
            encoded = helper(prompt_fn(row), return_tensors="pt")
            ids = encoded["input_ids"].to(device).contiguous()
            mask = encoded.get("attention_mask")
            if mask is None:
                mask = torch.ones_like(ids)
            prompts.append((ids, mask.to(device).contiguous()))

        def input_for(index: int):
            ids, mask = prompts[int(index)]
            if phase == "prefill":
                ci = dict(case_input)
                ci.update(
                    {
                        "input_ids": ids,
                        "attention_mask": mask,
                        "_timing_phase": "prefill",
                    }
                )
                return ci
            prefill = official_prefill(case_input["module"], ids, attention_mask=mask)
            step = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True).to(torch.int64)
            ci = dict(case_input)
            ci.update(
                {
                    "input_ids": step,
                    "attention_mask": torch.cat(
                        (mask, torch.ones_like(step, dtype=mask.dtype)), dim=1
                    ),
                    "official_cache_snapshot": prefill.state,
                    "_prebuilt_baseline_cache": rebuild_official_transformer_cache(
                        prefill.state, case_input["module"]
                    ),
                    "_decode_context_ids": ids,
                    "_timing_phase": "decode",
                }
            )
            return ci

        from kacobench.evaluation.l3.transformer_phase_protocol import (
            phase_output_logits,
        )

        return (lambda fn: lambda ci: phase_output_logits(fn(ci))), input_for, phase

    return _prepare


_lambada_generation_prepare_timing = _make_transformer_generation_phase_prepare_timing(
    _lambada_generate_prepare_timing, "lambada_generation", _lambada_prompt_for
)


def _frozen_text_generation_prepare_timing(
    *,
    scored_by_task,
    helper,
    case_input,
    params,
    ref_dtype,
    baseline_fn,
    device,
    timed_input_seed=None,
    n_prompts=None,
):
    """Keep scored generation unchanged while timing a declared Transformer phase."""
    phase = str(params.get("phase", "generate"))
    if phase not in {"prefill", "decode"}:
        model_family = str((params.get("model_config") or {}).get("model_family", ""))
        if phase == "joint" and model_family == "ernie":
            examples = scored_by_task.get("frozen_text_generation") or []
            if not examples:
                raise ValueError("ERNIE joint timing requires NTREX examples")
            count = int(n_prompts) if n_prompts is not None else 64
            offset = (
                0 if timed_input_seed is None else int(timed_input_seed) % len(examples)
            )
            selected = [
                examples[(offset + index) % len(examples)] for index in range(count)
            ]
            prompts = []
            for row in selected:
                encoded = helper(row["prompt"], return_tensors="pt")
                prompts.append(
                    (
                        encoded["input_ids"].to(device).contiguous(),
                        encoded["attention_mask"].to(device).contiguous(),
                    )
                )
            # Preserve the scored generation budget and EOS stopping policy for NTREX timing.
            timing_case_input = dict(case_input)

            def input_for(index: int):
                ids, mask = prompts[int(index)]
                return ids, mask

            def make_call(fn):
                return lambda pair: _eval_generate(
                    fn, timing_case_input, pair[0], pair[1]
                )

            return make_call, input_for, "generate"
        return _frozen_text_generate_prepare_timing(
            scored_by_task=scored_by_task,
            helper=helper,
            case_input=case_input,
            params=params,
            ref_dtype=ref_dtype,
            baseline_fn=baseline_fn,
            device=device,
            timed_input_seed=timed_input_seed,
            n_prompts=n_prompts,
        )
    del ref_dtype, baseline_fn
    import torch
    from kacobench.evaluation.cache_compat import rebuild_official_transformer_cache
    from kacobench.evaluation.l3.transformer_phase_protocol import official_prefill

    examples = scored_by_task.get("frozen_text_generation") or []
    if not examples:
        raise ValueError("frozen text phase timing requires a prompt")
    count = int(n_prompts) if n_prompts is not None else 64
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)
    prompts = []
    for index in range(count):
        row = examples[(offset + index) % len(examples)]
        encoded = helper(row["prompt"], return_tensors="pt")
        prompts.append(
            (encoded["input_ids"].to(device), encoded["attention_mask"].to(device))
        )

    def input_for(index: int):
        ids, mask = prompts[int(index)]
        if phase == "prefill":
            ci = dict(case_input)
            ci.update(
                {"input_ids": ids, "attention_mask": mask, "_timing_phase": "prefill"}
            )
            return ci
        prefill = official_prefill(case_input["module"], ids, attention_mask=mask)
        step = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True).to(torch.int64)
        ci = dict(case_input)
        ci.update(
            {
                "input_ids": step,
                "attention_mask": torch.cat(
                    (mask, torch.ones_like(step, dtype=mask.dtype)), dim=1
                ),
                "official_cache_snapshot": prefill.state,
                "_prebuilt_baseline_cache": rebuild_official_transformer_cache(
                    prefill.state, case_input["module"]
                ),
                "_decode_context_ids": ids,
                "_timing_phase": "decode",
            }
        )
        return ci

    from kacobench.evaluation.l3.transformer_phase_protocol import phase_output_logits

    return (lambda fn: lambda ci: phase_output_logits(fn(ci))), input_for, phase


def _l3_task_spec_for(meta) -> L3TaskSpec:
    """Compose the timing-bearing L3TaskSpec for a task_accuracy meta: the answer-free evaluation
    fields of ``l3_eval.l3_eval_spec_for`` plus the family's declared ``prepare_timing``."""
    from dataclasses import fields

    from kacobench.evaluation.l3 import l3_eval as _l3

    ev = _l3.l3_eval_spec_for(meta)
    return L3TaskSpec(
        **{field.name: getattr(ev, field.name) for field in fields(ev)},
        prepare_timing=l3_family(ev.name).fn("prepare_timing"),
    )
