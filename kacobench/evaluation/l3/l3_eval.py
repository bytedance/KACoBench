# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared L3 reference execution and task-quality strategies.

Formal grading and public self-checks use the same model and metric functions
with their respective samples. ``L3EvalSpec`` resolves each family's builder,
helper, reference forward and quality evaluation from its single declaration in
``kacobench.evaluation.l3.families``; ``timing_strategies`` adds timing
preparation to form ``L3TaskSpec`` for the formal grader.

The grading flow and optional recorded-baseline checks live in ``kacobench.evaluation.grading``;
public self-checks use this module without importing that flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, Callable

from kacobench.evaluation.l3.eval_tasks import multi_task_average, run_task
from kacobench.evaluation.checkpoint import ensure_generation_pad_token, load_tokenizer
from kacobench.evaluation.l3.families import l3_family


# --------------------------------------------------------------------------- #
# forward-swap helpers (swap ONLY the per-call batch into the shared prototype) #
# --------------------------------------------------------------------------- #
def _eval_forward(fn, case_input: dict[str, Any], input_ids) -> Any:
    """Run one forward over ``input_ids`` by shallow-copying the prototype and swapping ONLY
    the token batch (the live ``module`` is shared). ``fn`` is the candidate ``run`` or the
    baseline live-HF-forward closure — both consume the identical dict (the live-module pattern
    every L3 family uses)."""
    ci = dict(case_input)
    ci["input_ids"] = input_ids
    return fn(ci)


def _eval_generate(
    fn, case_input: dict[str, Any], input_ids, attention_mask=None
) -> Any:
    """Generation analog of :func:`_eval_forward`: swap the prompt batch (and its attention mask)
    into a shallow copy of the prototype and call ``fn`` — which returns generated token ids (not
    logits). ``fn`` is the candidate ``run`` or ``_generation_baseline_fn``; both consume the identical
    dict (prompt ``input_ids`` + ``attention_mask`` + shared ``gen_kwargs``), so candidate and
    baseline generate under the same policy AND the same (left-pad) mask."""
    ci = dict(case_input)
    ci["input_ids"] = input_ids
    if attention_mask is not None:
        ci["attention_mask"] = attention_mask
    return fn(ci)


def _phase_candidate_texts(
    forward_fn,
    case_input: dict[str, Any],
    tokenizer,
    prompts: list[str],
    *,
    device: str,
) -> list[str] | None:
    """Return batched hybrid continuations for a split-phase candidate, or ``None`` otherwise.

    Both baseline and candidate attach a separately loaded reference module.
    Exactly the selected phase comes from the supplied forward function.
    """
    protocol = case_input.get("phase_protocol")
    phase = str(case_input.get("phase", "generate"))
    reference_module = case_input.get("_phase_reference_module")
    if protocol != "transformer_prefill_decode_v1" or phase not in {
        "prefill",
        "decode",
    }:
        return None
    if reference_module is None:
        return None

    from kacobench.evaluation.l3.transformer_phase_protocol import (
        hybrid_candidate_greedy_generate,
    )

    eos = getattr(
        getattr(reference_module, "generation_config", None), "eos_token_id", None
    )
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left")
    input_ids = encoded["input_ids"].to(device).contiguous()
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device).contiguous()
    generation = dict(case_input.get("gen_kwargs") or {})
    if getattr(tokenizer, "pad_token_id", None) is not None:
        generation.setdefault("pad_token_id", int(tokenizer.pad_token_id))
    generated = hybrid_candidate_greedy_generate(
        candidate_fn=forward_fn,
        candidate_case_input=case_input,
        reference_module=reference_module,
        input_ids=input_ids,
        attention_mask=attention_mask,
        generation=generation,
        candidate_phase=phase,
        eos_token_id=eos,
    )
    prompt_len = int(input_ids.shape[1])
    return tokenizer.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# per-family reference-forward closures (the live module IS the reference)     #
# ANSWER-FREE: just call module(...); NOT the private torch_ref oracle.        #
# --------------------------------------------------------------------------- #


def _token_logits_baseline(ci):
    """Token-logit reference forward (dense causal LM, native Mamba, frozen likelihood): a plain
    whole-sequence ``module(input_ids).logits`` forward."""
    return ci["module"](ci["input_ids"]).logits


def _generation_baseline_fn(ci, *, return_cache=False):
    """Generation reference forward (shared by every L3 GENERATION case — GSM8K, LAMBADA): standard
    HF greedy generation over the prompt (the deployment default). Returns the generated token ids
    ``[b, prompt_len + new]`` (NOT logits) — the eval closure decodes only the NEW tokens and parses
    the answer. The candidate's ``run(ci)`` receives the identical ci (prompt ``input_ids`` +
    ``attention_mask`` + shared ``gen_kwargs``) and must return generated ids the same way; it is free
    to make generation faster however it likes (the case fixes the greedy decode policy, not the
    implementation).

    ``attention_mask`` MUST be passed to ``generate``: the eval batches prompts with LEFT padding
    (so a batch's generated tokens all start at the same column), and (for Qwen) pad_token == eos_token,
    so without the mask the model would attend to pad tokens as real context and corrupt every
    left-padded row. It is threaded through ``ci`` so the candidate gets it too.
    ``return_cache`` retains the phase result carrier for baseline hybrid quality;
    timing continues to return logits alone."""
    import torch

    module = ci["module"]
    timing_phase = ci.get("_timing_phase")
    if timing_phase == "prefill":
        from kacobench.evaluation.l3.granite_phase_runtime import (
            granite_prefill_forward,
            is_granite_hybrid_module,
        )

        if is_granite_hybrid_module(module):
            output = granite_prefill_forward(
                module,
                ci["input_ids"],
                attention_mask=ci.get("attention_mask"),
            )
            return output if return_cache else output.logits
        kwargs = {"use_cache": True}
        if ci.get("attention_mask") is not None:
            kwargs["attention_mask"] = ci["attention_mask"]
        if return_cache and ci.get("position_ids") is not None:
            kwargs["position_ids"] = ci["position_ids"]
        output = (
            module(input_ids=ci["input_ids"], **kwargs)
            if return_cache
            else module(ci["input_ids"], **kwargs)
        )
        return output if return_cache else output.logits
    if timing_phase == "decode":
        cache = ci.get(
            "_prebuilt_candidate_cache" if return_cache else "_prebuilt_baseline_cache"
        )
        if cache is None and ci.get("official_cache_snapshot") is not None:
            from kacobench.evaluation.cache_compat import (
                rebuild_official_transformer_cache,
            )

            cache = rebuild_official_transformer_cache(
                ci["official_cache_snapshot"], module
            )
        if cache is None:
            raise ValueError("generation decode timing requires a real KV cache")
        from kacobench.evaluation.l3.granite_phase_runtime import (
            granite_decode_forward,
            is_granite_hybrid_module,
        )

        if is_granite_hybrid_module(module):
            output = granite_decode_forward(
                module,
                ci["input_ids"],
                cache,
                attention_mask=ci.get("attention_mask"),
            )
            return output if return_cache else output.logits
        kwargs = {"past_key_values": cache, "use_cache": True}
        if return_cache:
            for key in ("attention_mask", "position_ids"):
                if ci.get(key) is not None:
                    kwargs[key] = ci[key]
        output = (
            module(input_ids=ci["input_ids"], **kwargs)
            if return_cache
            else module(ci["input_ids"], **kwargs)
        )
        return output if return_cache else output.logits
    kwargs = dict(ci["gen_kwargs"])
    mask = ci.get("attention_mask")
    if mask is not None:
        kwargs["attention_mask"] = mask
    with torch.no_grad():
        return module.generate(ci["input_ids"], **kwargs)


# --------------------------------------------------------------------------- #
# accuracy orchestrators (forward-agnostic; the metric differs per family)     #
# --------------------------------------------------------------------------- #
def _accuracy_over_tasks(
    forward_fn,
    examples_by_task: dict[str, list[dict[str, Any]]],
    tokenizer,
    normalization_by_task: dict[str, str],
    case_input: dict[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    """Run every task through ``eval_tasks.run_task`` with a forward closure that swaps the
    token batch into the shared prototype. Returns (multi_task_average, per_task_rows)."""
    import torch

    def make_forward(fn):
        def _f(batch):
            ids = (
                batch.to(device)
                if hasattr(batch, "to")
                else torch.tensor(batch, device=device)
            )
            with torch.no_grad():
                return _eval_forward(fn, case_input, ids)

        return _f

    fwd = make_forward(forward_fn)
    per_task: list[dict[str, Any]] = []
    for task, examples in examples_by_task.items():
        norm = normalization_by_task.get(task, "acc_norm")
        per_task.append(run_task(task, fwd, examples, tokenizer, normalization=norm))
    return multi_task_average(per_task), per_task


# --- generation eval (GSM8K / LAMBADA): shared closure, per-dataset prompt only -------------
# GSM8K 8-shot chain-of-thought prompt (the canonical Wei et al. / lm-eval exemplars, abbreviated
# to the standard 8). Fixed and SHARED by baseline + candidate — the prompt is part of the PROBLEM,
# not the solution. Each exemplar ends "#### N"; the model is expected to continue in the same form.
_GSM8K_FEWSHOT = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did she sell altogether in April and May?\n"
    "Answer: In May she sold 48 / 2 = 24 clips. Altogether she sold 48 + 24 = 72 clips. #### 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of "
    "babysitting. How much did she earn?\n"
    "Answer: Per minute she earns 12 / 60 = $0.2. For 50 minutes she earned 0.2 x 50 = $10. #### 10\n\n"
    "Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the "
    "money she needs. Her parents decided to give her $15 for that purpose, and her grandparents "
    "twice as much as her parents. How much more money does Betty need to buy the wallet?\n"
    "Answer: Betty has 100 / 2 = $50. Her grandparents gave 15 x 2 = $30. Now she has "
    "50 + 15 + 30 = $95. She needs 100 - 95 = $5 more. #### 5\n\n"
    "Question: Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, "
    "she read twice as many pages as yesterday. If she wants to read half of the remaining pages "
    "tomorrow, how many pages should she read?\n"
    "Answer: Today she read 12 x 2 = 24 pages. So far she read 12 + 24 = 36 pages. Remaining: "
    "120 - 36 = 84 pages. Half of that is 84 / 2 = 42 pages. #### 42\n\n"
    "Question: James writes a 3-page letter to 2 different friends twice a week. How many pages does "
    "he write a year?\n"
    "Answer: Each time he writes 3 x 2 = 6 pages. Twice a week that is 6 x 2 = 12 pages. In a year "
    "that is 12 x 52 = 624 pages. #### 624\n\n"
    "Question: Mark has a garden with flowers. He planted plants of three different colors in it. "
    "Ten of them are yellow, and there are 80% more of those in purple. There are only 25% as many "
    "green flowers as there are yellow and purple flowers. How many flowers does Mark have in his "
    "garden?\n"
    "Answer: Purple: 10 + 80% of 10 = 10 + 8 = 18. Yellow + purple = 10 + 18 = 28. Green: 25% of 28 "
    "= 7. Total = 28 + 7 = 35. #### 35\n\n"
    "Question: Albert is wondering how much pizza he can eat in one day. He buys 2 large pizzas and "
    "2 small pizzas. A large pizza has 16 slices and a small pizza has 8 slices. If he eats it all, "
    "how many pieces does he eat that day?\n"
    "Answer: Large: 2 x 16 = 32 slices. Small: 2 x 8 = 16 slices. Total 32 + 16 = 48 slices. #### 48\n\n"
    "Question: Ken created a care package to send to his brother. He placed a box on a scale, and "
    "poured into it enough jelly beans to bring the weight to 2 pounds. Then, he added enough "
    "brownies to cause the weight to triple. Next, he added another 2 pounds of jelly beans. And "
    "finally, he added enough gummy worms to double the weight once again. What was the final weight "
    "of the box of goodies, in pounds?\n"
    "Answer: After jelly beans: 2. After brownies (triple): 2 x 3 = 6. After more jelly beans: "
    "6 + 2 = 8. After gummy worms (double): 8 x 2 = 16. #### 16\n\n"
)


def _gsm8k_prompt(question: str) -> str:
    """The full 8-shot CoT prompt for one GSM8K question (shared by baseline + candidate)."""
    return f"{_GSM8K_FEWSHOT}Question: {question}\nAnswer:"


def _lambada_prompt_for(example: dict[str, Any]) -> str:
    """LAMBADA prompt_fn: the prompt IS the passage context (all-but-last word); the model must
    generate the final word. Zero-shot — no few-shot exemplars (the task is single-word completion)."""
    return example["context"]


# --------------------------------------------------------------------------- #
# Generation TIMING prompts live in kacobench.evaluation.l3.generation_timing    #
# --------------------------------------------------------------------------- #
# Timing prompts use the evaluator-held seeded stream in generation_timing.py.


def _make_generation_eval(prompt_fn):
    """Build a generation-accuracy ``eval_accuracy`` for a GENERATION family. The ONLY per-dataset
    difference is ``prompt_fn(example) -> str`` (LAMBADA: the passage context);
    everything else — left-pad + tokenize, generate under the shared policy, decode only the new
    tokens, hand to ``run_task`` (which routes to the dataset's exact-match scorer) — is shared, so
    the ``attention_mask`` handling lives in one place.

    The returned closure builds a ``generate_fn(batch_examples) -> list[str]`` that: (1) builds the
    prompt per example via ``prompt_fn``, (2) left-pads + tokenizes the batch, (3) calls ``forward_fn``
    (candidate ``run`` or the baseline generate) with the prompt ids + shared ``gen_kwargs`` swapped
    into a shallow-copied case_input, (4) decodes ONLY the newly generated tokens. Mirrors
    ``_accuracy_over_tasks`` but for generation."""

    def _eval(
        forward_fn, by_task, *, helper, normalization_by_task, case_input, device
    ):
        import torch

        tokenizer = helper
        # A left pad is required so every prompt in a batch ends at the same position for generation.
        # Some causal tokenizers ship without a pad token. Bind their frozen terminal token as
        # padding; the attention mask tells the model those positions are not real context.
        ensure_generation_pad_token(tokenizer)

        def generate_fn(batch_examples):
            prompts = [prompt_fn(ex) for ex in batch_examples]
            phase_texts = _phase_candidate_texts(
                forward_fn, case_input, tokenizer, prompts, device=device
            )
            if phase_texts is not None:
                return phase_texts
            enc = tokenizer(
                prompts, return_tensors="pt", padding=True, padding_side="left"
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            prompt_len = input_ids.shape[1]
            with torch.no_grad():
                out_ids = _eval_generate(
                    forward_fn, case_input, input_ids, attention_mask
                )
            # Standard HF generate returns [b, prompt_len + new] with LEFT padding, so every row's new
            # tokens start at column prompt_len. Guard the contract: a candidate that returns
            # new-tokens-only or a non-tensor would otherwise be silently mis-sliced.
            if (
                not hasattr(out_ids, "shape")
                or out_ids.dim() != 2
                or out_ids.shape[1] <= prompt_len
            ):
                raise ValueError(
                    f"generation forward() must return generated ids [batch, prompt_len+new]; got "
                    f"{tuple(getattr(out_ids, 'shape', ()))} for prompt_len={prompt_len}"
                )
            new_ids = out_ids[:, prompt_len:]  # only the freshly generated continuation
            return tokenizer.batch_decode(new_ids, skip_special_tokens=True)

        per_task = [
            run_task(task, generate_fn, examples, tokenizer)
            for task, examples in by_task.items()
        ]
        return multi_task_average(per_task), per_task

    return _eval


# Per-dataset generation evals (the ONLY per-dataset difference is the prompt builder).
_eval_lambada_generation_accuracy = _make_generation_eval(_lambada_prompt_for)


def _frozen_text_panel_batches(examples, case_input):
    """Yield stable source-order scoring batches without changing panel membership.

    Cases that omit ``panel_batch_size`` score the panel as a single batch.  A
    case may explicitly freeze a positive cap when a full-panel tensor batch is
    not a valid production geometry on the reference device.  Both candidate and pristine baseline call this exact helper.
    """

    size = case_input.get("panel_batch_size")
    if size is None:
        size = len(examples)
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("panel_batch_size must be a positive integer")
    for start in range(0, len(examples), size):
        yield examples[start : start + size]


def _eval_frozen_text_generation_accuracy(
    forward_fn, by_task, *, helper, normalization_by_task, case_input, device
):
    """Generic frozen-text generation with strict primitive trusted reduction."""
    import json
    from kacobench.evaluation.l3.frozen_text_generation import (
        TrustedTextState,
        _TrustedTextReference,
        generation_prompt,
        generation_quality_attention,
        trusted_reduce_text,
    )

    tokenizer = helper
    ensure_generation_pad_token(tokenizer)

    per_task = []
    for task, examples in by_task.items():
        if task != "frozen_text_generation" or not examples:
            raise ValueError("frozen text generation requires its exact non-empty task")
        metrics = {row.get("metric") for row in examples}
        if len(metrics) != 1:
            raise ValueError("frozen text generation metric differs within the panel")
        texts = []
        for batch_examples in _frozen_text_panel_batches(examples, case_input):
            prompts = [generation_prompt(row, tokenizer) for row in batch_examples]
            with generation_quality_attention(case_input):
                phase_texts = _phase_candidate_texts(
                    forward_fn, case_input, tokenizer, prompts, device=device
                )
            if phase_texts is not None:
                texts.extend(phase_texts)
                continue
            enc = tokenizer(
                prompts, return_tensors="pt", padding=True, padding_side="left"
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            prompt_len = ids.shape[1]
            with generation_quality_attention(case_input):
                generated = _eval_generate(forward_fn, case_input, ids, mask)
            if (
                not hasattr(generated, "shape")
                or generated.dim() != 2
                or generated.shape[1] <= prompt_len
            ):
                raise ValueError(
                    "frozen text generation output must include prompt plus continuation"
                )
            texts.extend(
                tokenizer.batch_decode(
                    generated[:, prompt_len:], skip_special_tokens=True
                )
            )
        payload = json.dumps(
            [
                {"sample_id": row["sample_id"], "text": text}
                for row, text in zip(examples, texts, strict=True)
            ],
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        state = TrustedTextState(
            next(iter(metrics)),
            tuple(
                _TrustedTextReference(row["sample_id"], row["reference"])
                for row in examples
            ),
        )
        result = trusted_reduce_text(state, payload)
        score = float(result["score"])
        per_task.append(
            {"task": task, "acc": score, "n": int(result["count"]), **result}
        )
    return multi_task_average(per_task), per_task


# --- per-family accuracy helpers (uniform signature; the metric differs) ---------------------
def _eval_token_accuracy(
    forward_fn, by_task, *, helper, normalization_by_task, case_input, device
):
    """Token MC eval (LM, SSM): threads a tokenizer + per-task
    normalization through the forward-agnostic token scorer."""
    return _accuracy_over_tasks(
        forward_fn, by_task, helper, normalization_by_task, case_input, device=device
    )


# --------------------------------------------------------------------------- #
# per-family strategy: TIMING-FREE (L3EvalSpec) + the full (L3TaskSpec)        #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class L3EvalSpec:
    """The TIMING-FREE per-family evaluation strategy (the eval half of ``L3TaskSpec``). Holds
    everything needed to compute a downstream-task accuracy for one family: the prototype builder,
    the helper (tokenizer/processor) loader, the reference-forward factory, and the accuracy metric.
    Consumed by both the grader (composed with local timing) and the solver self-check (against
    train-split proxy data)."""

    name: str
    default_timing_phase: str
    build_case_input: Callable[..., dict[str, Any]]
    load_helper: Callable[..., Any]
    make_baseline_fn: Callable[..., Callable]
    eval_accuracy: Callable[..., tuple[float, list[dict[str, Any]]]]


@dataclass(frozen=True)
class L3TaskSpec(L3EvalSpec):
    """The per-family strategy consumed by the unified ``_run_case_task_accuracy`` grader: the
    :class:`L3EvalSpec` fields plus ``prepare_timing`` (composed by ``timing_strategies``).

    Each field captures the ONE thing a family changes; everything else (threshold resolution,
    gate, status machine, row build) is shared."""

    prepare_timing: Callable[..., tuple[Callable, Callable, str]]


# Family-specific adapters referenced from ``kacobench.evaluation.l3.families``.
def load_tokenizer_helper(recipe, *, allow_download=True):
    """Helper loader of the token families: the checkpoint's tokenizer."""
    return load_tokenizer(recipe, allow_download=allow_download)


def make_token_logits_baseline_fn(*, case_input, ref_dtype):
    return _token_logits_baseline


def make_generation_baseline_fn(*, case_input, ref_dtype):
    return _generation_baseline_fn


def make_graphormer_baseline_fn(*, case_input, ref_dtype):
    from kacobench.evaluation.l3.graph_property_formal import graphormer_baseline

    return graphormer_baseline


def make_protein_dms_baseline_fn(*, case_input, ref_dtype):
    from kacobench.evaluation.l3.protein_formal import protein_dms_baseline

    return protein_dms_baseline


@cache
def _eval_spec_for_family(family: str) -> L3EvalSpec:
    declared = l3_family(family)
    return L3EvalSpec(
        name=declared.name,
        default_timing_phase=declared.default_timing_phase,
        build_case_input=declared.fn("build_case_input"),
        load_helper=declared.fn("load_helper"),
        make_baseline_fn=declared.fn("make_baseline_fn"),
        eval_accuracy=declared.fn("eval_accuracy"),
    )


def l3_eval_family(meta: dict[str, Any]) -> str:
    """The family key for a task_accuracy meta — the model_config.task discriminator, resolved via the
    single-source operator registry (kacobench.operators.route_task_family); ``lm`` is the dense
    default."""
    from kacobench.operators import route_task_family

    return route_task_family(meta)


def l3_eval_spec_for(meta: dict[str, Any]) -> L3EvalSpec:
    """Pick the timing-free :class:`L3EvalSpec` for a task_accuracy meta (declared once per family
    in :mod:`kacobench.evaluation.l3.families`)."""
    return _eval_spec_for_family(l3_eval_family(meta))


# --------------------------------------------------------------------------- #
# Compiled-baseline timing denominator (SHARED by grader + self_check).        #
#                                                                              #
# Formal grading and public self-check share the same compiled baseline.
# This code only compiles the public model; it does not read private inputs.
_BASELINE_COMPILE_MODE = "max-autotune"


def compiled_timing_baseline_fn(baseline_fn, case_input, *, device):
    """Return a baseline forward whose ``ci["module"]`` is a torch.compile'd clone of the
    reference module (compiled ONCE here, off the timing clock — the timer's warmup then re-triggers
    nothing new). Falls back to the eager ``baseline_fn`` unchanged on CPU or if compilation is
    unavailable / raises, so a non-CUDA self-check or an old torch never breaks.

    The baseline uses the SAME "max-autotune" (kernel autotuning + CUDA-graph capture) that a freeload
    ``torch.compile`` submission would use — it MUST, or the design breaks: cudagraph capture removes
    the per-forward CPU launch overhead (~3.5x of a tiny 0.5B forward's runtime), so a no-cudagraph
    baseline is ~3.5x slower than a cudagraph candidate and a pure torch.compile submission scores
    ~3.5x for free. Matching the modes makes such a submission score ~1.0 -> ``failed``.

    Two-layer robustness:
      * COMPILE-TIME: if ``torch.compile`` itself raises (torch too old / inductor unavailable), fall
        back to the eager ``baseline_fn`` here, before any timing.
      * RUN-TIME: the compiled forward is guarded — if it raises (e.g. a model whose forward still
        trips cudagraph/inductor capture), the closure degrades to the eager ``baseline_fn`` (fed the
        ORIGINAL, un-substituted ci) for the rest of the run and records the reason in
        ``case_input["_timing_baseline_compile_fallback"]``, so a single model's compile failure marks
        the row instead of failing the whole case loud (the eager baseline still runs, so this is a
        graceful degrade, not a BrokenBaseline).

    GRAD MODE — the compiled forward runs under ``torch.no_grad()`` (NOT ``torch.inference_mode()``;
    empirically settled on the reference GPU). Both disable autograd, so the timed latency is identical
    (measured <0.3% apart, within run-to-run noise). The difference is a GLOBAL side-effect: a
    max-autotune cudagraph captured while ``inference_mode`` is active taints the process-global
    cudagraph mempool with "inference tensors", so a candidate that later does its OWN cudagraph capture
    (reduce-overhead / max-autotune / hand-rolled ``torch.cuda.CUDAGraph``) reuses that poisoned pool and
    dies with "Inplace update to inference tensor outside InferenceMode is not allowed" — even though the
    candidate never used inference_mode and ran on a freshly-reloaded module. i.e. wrapping the BASELINE
    in inference_mode does not fix a crash, it MOVES it onto every legitimate cudagraph-capturing
    candidate. ``no_grad`` permits the reference module's in-place KV-cache / buffer writes WITHOUT
    tainting the shared pool, so the ruler stays a clean max-autotune baseline and the candidate is free
    to use whatever grad mode / capture strategy it likes."""
    import sys
    import torch

    # DeepSeek-OCR's public module wraps the complete official ``model.infer``
    # pipeline: image file I/O, Python control flow, and autoregressive text
    # generation. Compiling that wrapper causes Inductor to spend many minutes
    # tracing/recompiling dynamic generation instead of timing a stable tensor
    # graph, so use the official eager pipeline as its baseline ruler.
    if case_input.get("model_kind") == "frozen_document_generate":
        case_input["_timing_baseline_compile_fallback"] = (
            "unsupported_model_kind: frozen_document_generate_dynamic_infer"
        )
        return baseline_fn
    module = case_input.get("module")
    if (
        module is None
        or not str(device).startswith("cuda")
        or not torch.cuda.is_available()
    ):
        return baseline_fn  # nothing to compile against (CPU / no live module) -> eager baseline
    # Transformers' GraniteMoeHybrid selective-state-space graph currently produces an
    # illegal-memory-access kernel under Torch 2.9.1 Inductor/max-autotune on the reference GPU.  A CUDA
    # fault poisons the process, so the runtime exception fallback below cannot safely retry
    # eagerly.  Keep this exact public model family on the eager ruler from the outset.
    model_type = getattr(getattr(module, "config", None), "model_type", None)
    model_config_id = (case_input.get("model_config") or {}).get("config_id")
    # Independent max-autotune builds changed ERNIE prefill's public chrF++
    # by more than its 1% quality budget. Use the same eager reference for
    # timing and quality in self-check and the grader; candidates may compile.
    if model_config_id == "ernie_4_5_0_3b" and case_input.get("phase") == "prefill":
        case_input["_timing_baseline_compile_fallback"] = (
            "numerical_stability: ernie_prefill_eager_baseline"
        )
        return baseline_fn
    if model_type == "granitemoehybrid":
        case_input["_timing_baseline_compile_fallback"] = (
            "unsupported_model_type: granitemoehybrid"
        )
        return baseline_fn
    # The frozen Qwen-1.8B remote implementation keeps rotary caches as module
    # buffers. Torch 2.9 max-autotune cudagraphs overwrite those buffers, and
    # the generic runtime fallback cannot safely retry the now-poisoned eager
    # module. Select the official eager forward before compilation for this
    # exact workload/runtime pair.
    if model_type == "qwen" and model_config_id == "qwen_1_8b":
        case_input["_timing_baseline_compile_fallback"] = (
            "unsupported_model_config: qwen_1_8b_remote_rotary_cache"
        )
        return baseline_fn
    try:
        compiled = torch.compile(module, mode=_BASELINE_COMPILE_MODE)
    except (
        Exception
    ) as exc:  # torch too old / inductor unavailable -> honest eager baseline
        print(
            f"  ! baseline torch.compile unavailable ({exc}); timing eager baseline",
            file=sys.stderr,
        )
        case_input["_timing_baseline_compile_fallback"] = f"compile_error: {exc}"
        return baseline_fn

    state = {
        "eager": False
    }  # flips True on the first compiled-forward crash -> eager thereafter

    def _fn(ci):
        # substitute the compiled module for THIS forward only; the dict is a per-call shallow copy
        # (see _eval_forward/_eval_generate), so the shared case_input / candidate module is untouched.
        if state["eager"]:
            return baseline_fn(
                ci
            )  # already degraded: eager on the caller's (original-module) ci
        compiled_ci = dict(ci)
        compiled_ci["module"] = compiled
        try:
            with torch.no_grad():
                return baseline_fn(compiled_ci)
        except (
            Exception
        ) as exc:  # runtime capture/inductor crash -> degrade to eager, mark the row
            print(
                f"  ! baseline torch.compile forward crashed ({exc}); "
                "timing eager baseline for the rest of this case",
                file=sys.stderr,
            )
            state["eager"] = True
            case_input["_timing_baseline_compile_fallback"] = f"runtime_error: {exc}"
            return baseline_fn(
                ci
            )  # retry THIS forward eagerly on the original-module ci

    return _fn


def compiled_quality_baseline_fn(
    baseline_fn, case_input, *, device, reference_module=None
):
    """Use the timing compiler policy for quality, including split-phase generation.

    Only the selected phase is compiled for a prefill/decode case. Its
    complementary phase remains pristine, just as in candidate quality evaluation.
    Ordinary tasks reuse their existing forward and all existing compile exceptions.
    """
    phase = str(case_input.get("phase", ""))
    if case_input.get(
        "phase_protocol"
    ) == "transformer_prefill_decode_v1" and phase in {"prefill", "decode"}:
        if reference_module is None:
            raise ValueError(
                "split-phase baseline quality requires an independent reference module"
            )
        case_input["_phase_reference_module"] = reference_module
        baseline_fn = lambda ci: _generation_baseline_fn(ci, return_cache=True)
    return compiled_timing_baseline_fn(baseline_fn, case_input, device=device)
