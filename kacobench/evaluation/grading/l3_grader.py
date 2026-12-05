# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Run L3 formal grading: reference, candidate, quality gate, timing and score."""

from __future__ import annotations

import sys

from functools import partial
from pathlib import Path
from typing import Any


from kacobench.evaluation.grading import repository_root


from kacobench.evaluation.grade_common import (
    BrokenBaseline,
    DEFAULT_CANDIDATE_TIMEOUT_FACTOR,
    CandidatePrepBudget,
    _apply_candidate_timeout,
    _candidate_timeout_schedule,
)
from kacobench.evaluation.checkpoint import ModelRecipe
from kacobench.dispatch import (
    eval_protocol,
    load_eval_examples,
    new_runtime_secret_seed,
)
from kacobench.evaluation.l3.families import l3_family, resolve
from kacobench.evaluation.l3.l3_eval import (
    L3TaskSpec,
    compiled_timing_baseline_fn as _compiled_timing_baseline_fn,
    compiled_quality_baseline_fn,
)
from kacobench.evaluation.l2.oracles import reference_dtype
from kacobench.evaluation.scoring import (
    metric_higher_is_better,
    score_case_input,
    task_metric_metrics,
)
from kacobench.timing import time_varying_input, timing_for_level


_REPO_ROOT = repository_root()


# --------------------------------------------------------------------------- #
# Isolated timing route: which worker timing kind a family uses and, for       #
# families whose timed input is built evaluator-side, which tensors of the     #
# family's timing input are shipped per timed call. Declared per family in     #
# kacobench.evaluation.l3.families (timed_kind / timed_batch_keys /            #
# timed_batch / timed_route).                                                  #
# --------------------------------------------------------------------------- #
def _timed_batch_keys(keys, ci):
    return {key: ci[key] for key in keys}


def _timed_batch_pixel_values(pixels):
    """The timing input is the pixel tensor itself."""
    return {"pixel_values": pixels}


def _timed_batch_mattergen(ci):
    from kacobench.evaluation.l3.mattergen_denoiser import INPUT_FIELDS

    return {key: ci[key] for key in INPUT_FIELDS | {"timestep"}}


def _timed_batch_whisper(ci):
    batch = {"input_features": ci["input_features"]}
    if ci.get("attention_mask") is not None:
        batch["attention_mask"] = ci["attention_mask"]
    return batch


def _timed_batch_prompt(pair):
    """GENERATION: the evaluator builds the i-th PRIVATE timing prompt (from the secret seed,
    evaluator-side, via the family's prepare_timing prompt stream) and ships ONLY its ids/mask —
    never the seed, the full prompt stream, or future prompts. The worker times only forward
    (H2D off-clock). Both sides use the same prompt stream."""
    ids, mask = pair
    return {"input_ids": ids, "attention_mask": mask}


def _timed_batch_text_phase(ci, *, phase):
    from kacobench.evaluation.grading.l3_isolated import IsolatedUnsupported

    if phase == "prefill":
        return {
            "input_ids": ci["input_ids"],
            "attention_mask": ci["attention_mask"],
        }
    context_ids = ci.get("_decode_context_ids")
    if context_ids is None:
        raise IsolatedUnsupported("dense decode timing context is absent")
    return {
        "context_ids": context_ids,
        "input_ids": ci["input_ids"],
    }


def _text_generation_timed_route(family, case_phase, params):
    """Text-generation families: atomic prefill/decode use the dense phase route; a joint
    frozen-text phase (and every LAMBADA generate) ships whole prompts; other frozen-text phases
    use the seed-built token route. ERNIE's joint phase keeps its EOS-aware worker kind."""
    select = None
    if case_phase == "joint" and family == "frozen_text_generation":
        kind = "gen_batch"
    elif case_phase in {"prefill", "decode"}:
        kind = f"dense_{case_phase}"
    elif family == "lambada_generation":
        kind = "gen_batch"
    else:
        kind = "token"
    if case_phase in {"prefill", "decode"}:
        select = partial(_timed_batch_text_phase, phase=case_phase)
    elif family == "lambada_generation" or (
        family == "frozen_text_generation" and case_phase == "joint"
    ):
        select = _timed_batch_prompt
    worker_kind = kind
    # Keep ERNIE's existing EOS-aware timing policy; removing output
    # verification must not change the candidate's generation budget.
    if (
        family == "frozen_text_generation"
        and str(params.get("phase")) == "joint"
        and str((params.get("model_config") or {}).get("model_family")) == "ernie"
    ):
        worker_kind = "text_quality_generate"
    return kind, worker_kind, select


def _iso_timed_route(family, case_phase, params):
    """``(timed_kind, worker_kind, select)`` for a declared family. ``timed_kind`` selects the
    timed-shape probe, ``worker_kind`` is sent to the worker (they differ only for a phase route
    override), and ``select`` maps the family's timing input ``input_for(i)`` to the shipped tensor
    dict, or is ``None`` when the worker builds the timed input from the seed."""
    if family.timed_route is not None:
        return family.fn("timed_route")(family.name, case_phase, params)
    kind = family.timed_kind
    if family.timed_batch is not None:
        return kind, kind, family.fn("timed_batch")
    keys = family.timed_batch_keys
    if keys is None:
        return kind, kind, None
    if isinstance(keys, str):
        keys = resolve(keys)
    return kind, kind, partial(_timed_batch_keys, keys)


def _run_case_task_accuracy(
    case,
    *,
    device: str,
    n_warmup: int | None,
    n_repeat: int | None,
    metric_error_threshold: float | None = None,
    spec: L3TaskSpec,
    offline: bool = False,
    prep_budget=None,
    candidate,
) -> dict[str, Any]:
    """L3 real-task scoring: real checkpoint + real downstream accuracy as a hard
    gate, then speedup. Rides the SAME status machine as the tensor path — gate metric is
    ``relative_metric_error`` (upper-bound), score is the uncapped speedup, only ``passed``
    scores.

    ``spec`` is the per-family :class:`L3TaskSpec` strategy. It supplies the prototype builder,
    helper loader, reference forward, the metric helper and the timing-phase strategy; everything
    else here is family-agnostic.

    ``candidate`` (scoring integrity) is a
    :class:`kacobench.sandbox.candidate_proxy.CandidateProxy` to a LOW-PRIVILEGE worker running the
    submission in a SEPARATE UID. This function (the trusted evaluator) runs at maintainer
    privilege — it holds the scored labels + eval set + reference module + does the final scoring — and
    routes ONLY the candidate's build / timed forward / accuracy forward through the proxy (see
    :mod:`kacobench.evaluation.grading.l3_isolated`). Candidate code never runs in this process, and the worker
    never receives labels / references / future prompts / the private seed.

    ``metric_error_threshold`` is the run-level quality override (``--l3-quality-constraint`` or the
    strict ablation): when given it REPLACES the policy ``relative_metric_error`` for this run only,
    so the committed meta.json is never edited.
    """
    import torch

    from kacobench.evaluation.grading.l3_isolated import (
        IsolatedUnsupported,
        _ISO_SUPPORTED_FAMILIES,
        isolated_eval_accuracy,
        isolated_timed,
    )

    # Fail CLOSED before running anything: a family without an isolated driver raises rather than
    # silently running the candidate in-process (defeats isolation) or silently timing a decode
    # case as prefill (the worker's builder would).
    if spec.name not in _ISO_SUPPORTED_FAMILIES:
        raise IsolatedUnsupported(
            f"label-isolated L3 grading not wired for family {spec.name!r} "
            f"(wired: {sorted(_ISO_SUPPORTED_FAMILIES)})"
        )
    # Gate on the CASE's ACTUAL phase (parameters.phase), NOT spec.default_timing_phase. A decode
    # case (phase=="decode", kv_len>0) needs a decode-timing driver the worker does not have; the
    # isolated timed path only builds prefill/forward batches, so a decode case MUST fail loud here
    # (else it would be silently mistimed as prefill).
    _case_phase = str((case.meta.get("parameters") or {}).get("phase", "prefill"))
    family = l3_family(spec.name)
    if _case_phase == "decode" and not family.isolated_decode:
        raise IsolatedUnsupported(
            f"label-isolated L3 grading wired only for non-decode cases, not phase={_case_phase!r} "
            "(decode timing has no isolated worker driver yet)"
        )
    _iso_timed_kind, _iso_worker_kind, _iso_batch_select = _iso_timed_route(
        family, _case_phase, case.meta.get("parameters") or {}
    )

    meta = case.meta
    ev = eval_protocol(meta)
    params = meta.get("parameters") or {}
    ref_dtype = reference_dtype(meta["reference_dtype"])
    recipe = ModelRecipe.from_mapping(meta.get("model_recipe") or {})

    # --- effective gate threshold: uniform policy floor unless overridden at runtime -------
    # The L3 quality gate (relative_metric_error) is a SINGLE benchmark-wide policy floor
    # (kacobench.caseio.DEFAULT_RELATIVE_METRIC_ERROR = 0.01), not carried per case — see
    # caseio.CaseBundle.metric_thresholds(). A run-level quality override swaps it in for this
    # run only; the committed default is never mutated. (A case MAY still pin thresholds.relative_metric_error in its meta as a
    # deliberate exception — metric_thresholds() honors it — but the live L3 suite carries none.)
    thresholds = case.metric_thresholds()
    # The gate is one-sided: only a worse candidate metric counts as error (raises if undeclared).
    higher_is_better = metric_higher_is_better(case.meta)
    threshold_overridden = metric_error_threshold is not None
    if threshold_overridden:
        committed_value = thresholds["relative_metric_error"]
        thresholds["relative_metric_error"] = float(metric_error_threshold)
        print(
            f"  · relative_metric_error threshold overridden -> {float(metric_error_threshold)} "
            f"(policy default {committed_value} ignored for this run)",
            file=sys.stderr,
        )

    # --- helper (tokenizer/processor) + eval examples: LOADED ONCE, shared read-only by both
    # phases (they are NOT the mutable module). Only the checkpoint module is per-phase. --------
    # ``offline`` (contained grading) forbids network fetches on ALL THREE download entry
    # points — the checkpoint module (build_case_input, below), the tokenizer/image-processor helper
    # (here), and the eval dataset (here) — so a grade reads only the parent-staged caches (public
    # weights shared read-only; the current recipe's dataset projected per-case) and never reaches
    # the Hub. A missing cache raises CheckpointMissing/DatasetMissing (fail-loud -> infra), never a
    # silent download.
    helper = spec.load_helper(recipe, allow_download=not offline)
    examples_by_task = load_eval_examples(meta, allow_download=not offline)

    normalization_by_task = {
        rec["task"]: rec.get("normalization", "acc_norm")
        for rec in (ev.get("dataset_recipe") or [])
    }

    scored_by_task: dict[str, list[dict[str, Any]]] = dict(examples_by_task)

    import traceback as _traceback

    # Candidate preparation budget (import + construction + first timed call), enforced by the
    # worker. None normalizes to a disabled budget.
    if prep_budget is None:
        prep_budget = CandidatePrepBudget(None)

    t = timing_for_level(meta.get("level", ""))
    if n_warmup is not None:
        t["n_warmup"] = n_warmup
    if n_repeat is not None:
        t["n_repeat"] = n_repeat
    timed_input_seed = new_runtime_secret_seed()

    contract_pass = True
    base_avg = cand_avg = None  # None until its accuracy eval actually runs
    # (a timed-out / crashed candidate skips both evals -> baseline_metric
    # is reported null, not a misleading 0.0 or a stale value)
    base_per_task = cand_per_task = []
    cand_error = None
    metrics = {"relative_metric_error": float("inf")}
    heldout_pass: bool | None = None
    timing_phase = spec.default_timing_phase
    baseline_latency = candidate_latency = None
    candidate_timeout_marker = None
    # ===================== TIMING-FIRST order =====================
    # Cost optimization: an L3 accuracy eval means running the real checkpoint over the full task
    # suite (5+ datasets) for BOTH sides — the dominant wall-clock cost, badly amplified on models
    # without a fused kernel (e.g. mamba's sequential fallback ran a single decode case 76 min).
    # A candidate whose steady-state forward exceeds factor×the same-index baseline repeat is
    # aborted and scored 0 anyway (candidate-timeout, below), so eval'ing it first would be wasted.
    # Order: time both sides
    # first; if the candidate times out, DECLARE IT A CONTRACT FAILURE (-> ``failed``, score 0) and
    # SKIP BOTH accuracy evals entirely. Only a candidate that clears the timeout pays for the evals.
    #   PHASE 1 : load pristine baseline -> TIME it -> release
    #   PHASE 2 : load fresh candidate -> construct -> TIME it -> timeout? -> failed, no eval
    #             not timed out -> candidate eval (module resident) -> release
    #   PHASE 3 : reload pristine baseline -> baseline eval -> release  (only when candidate survived)
    # Module isolation is preserved: baseline and candidate modules never coexist, so a mutating
    # candidate construction can never corrupt the reference. Timeout -> ``failed`` (NOT ``quality_failed``): we
    # route via contract_pass=False so decide_status returns ``failed`` even though the accuracy
    # metric was never computed (an un-eval'd metric of inf would otherwise read as quality_failed).
    # Cross-phase GPU clock drift measured <0.2% on the reference GPU (SM clock pinned). On a downclocking card,
    # re-measure. Baseline weight (re)load is ~0.05s, negligible vs. the eval it gates.

    # ---- PHASE 1: baseline TIMING on a pristine module (no eval yet) ----
    case_input_base = spec.build_case_input(
        meta, case.root, device=device, allow_download=not offline
    )
    baseline_fn = spec.make_baseline_fn(case_input=case_input_base, ref_dtype=ref_dtype)
    n_prompts = int(t["n_warmup"]) + int(t["n_repeat"])
    make_timed_call_base, timed_input_for_base, timing_phase = spec.prepare_timing(
        scored_by_task=scored_by_task,
        helper=helper,
        case_input=case_input_base,
        params=params,
        ref_dtype=ref_dtype,
        baseline_fn=baseline_fn,
        device=device,
        timed_input_seed=timed_input_seed,
        n_prompts=n_prompts,
    )
    timing_baseline_fn = _compiled_timing_baseline_fn(
        baseline_fn, case_input_base, device=device
    )
    # Capture the representative TIMED batch SHAPE (never content) the baseline is measured
    # over, so the worker builds its candidate timed input at the SAME shape (see l3_isolated /
    # candidate_worker_main._build_timed_input_local). Token prefill: timed_input_for_base(i) -> (ci, ids);
    # the ids tensor's shape is the representative sequence length (a length is not a label).
    iso_timed_shape = None
    if _iso_timed_kind not in (
        "gen_batch",
        "graph_batch",
        "mattergen_batch",
    ):
        _proto = timed_input_for_base(0)
        # token/seq-cls prefill: input_for(i) -> (ci, ids) — the ids shape is the timed sequence length.
        # vision forward: input_for(i) -> a pixel tensor directly. Either way take the
        # SHAPE of the varying input tensor when it is one (a length / pixel dims is not a label).
        if isinstance(_proto, tuple):
            iso_timed_shape = list(_proto[1].shape)
        elif isinstance(_proto, dict) and hasattr(_proto.get("input_ids"), "shape"):
            # Retrieval/rerank timing returns a complete case-input mapping.  Capture only the
            # public synthetic token geometry; no scored text, ids or labels cross this boundary.
            iso_timed_shape = list(_proto["input_ids"].shape)
        elif hasattr(_proto, "shape"):
            iso_timed_shape = list(_proto.shape)
    try:
        base_timing = time_varying_input(
            make_timed_call_base(timing_baseline_fn),
            timed_input_for_base,
            n_warmup=t["n_warmup"],
            n_repeat=t["n_repeat"],
            device=device,
            capture_samples=True,
        )
    except (
        Exception
    ) as exc:  # baseline TIMING crash = broken case/reference -> FAIL LOUD (author bug)
        raise BrokenBaseline(
            f"baseline timing raised for {case.case_id}: {exc!r}\n{_traceback.format_exc()}"
        ) from exc
    make_timed_call_base = timed_input_for_base = timing_baseline_fn = None
    baseline_latency = base_timing["median_ms"]

    # release the pristine baseline module so the candidate copy is the ONLY model resident in phase 2
    case_input_base = baseline_fn = None
    if device.startswith("cuda"):
        import torch

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # ---- PHASE 2: candidate on its OWN freshly-reloaded module: init -> TIME -> timeout gate ----
    candidate_survived = (
        False  # cleared build + candidate-timeout -> earns the accuracy evals
    )
    case_input_cand = None
    if contract_pass:
        case_input_cand = spec.build_case_input(
            meta, case.root, device=device, allow_download=not offline
        )
        build_error = None
        from kacobench.sandbox.candidate_proxy import CandidateWorkerFailed

        public_build_scalars = {}
        for k in (
            "gen_kwargs",
            "phase",
            "kv_len",
            "phase_protocol",
            "state_adapter",
        ):
            if case_input_cand.get(k) is not None:
                public_build_scalars[k] = case_input_cand[k]
        # The worker imports ONLY its own staged submission copy + a neutral staging root — NEVER the
        # maintainer's original submission_path / case.root / repo (those never cross the IPC boundary,
        # and a real kacograder UID could not read them anyway). The proxy carries the worker-side
        # paths, set by grade_l3_isolated when it staged the submission; refuse to grade if absent
        # (a wiring bug that would otherwise leak maintainer paths).
        worker_sub = candidate.worker_submission_path
        worker_root = candidate.worker_case_root
        if not worker_sub or not worker_root:
            raise IsolatedUnsupported(
                "isolated build requires the proxy to carry a staged worker submission path + "
                "neutral case root (grade_l3_isolated must stage them); refusing to send maintainer "
                "paths to the candidate"
            )
        try:
            candidate.build(
                submission_path=str(worker_sub),
                meta=meta,
                case_root=str(worker_root),
                offline=offline,
                prep_timeout_s=prep_budget.total_s,
                public_build_scalars=public_build_scalars,
            )
        except (
            CandidateWorkerFailed
        ) as exc:  # worker import/construction crash or prep timeout = failed (0)
            build_error = repr(exc)
            print(
                f"  ! candidate initialization failed in worker (candidate failed, baseline timing already "
                f"ran): {exc}",
                file=sys.stderr,
            )
        cand_error = build_error
        if build_error is not None:
            # build crash -> metric could never be computed -> CONTRACT failure (-> ``failed``).
            contract_pass = False
            metrics = task_metric_metrics(0.0, 0.0, higher_is_better=higher_is_better)
            metrics["error"] = build_error
        else:
            cand_timeout_limits = _candidate_timeout_schedule(base_timing)
            from kacobench.sandbox.candidate_proxy import CandidateWorkerFailed

            timed_kind = _iso_worker_kind
            iso_build_batch = None
            if _iso_batch_select is not None:
                # The evaluator builds the i-th timed input with the family's timing strategy
                # and ships only the selected public tensors.
                _, _timed_input_for, _ = spec.prepare_timing(
                    scored_by_task=scored_by_task,
                    helper=helper,
                    case_input=case_input_cand,
                    params=params,
                    ref_dtype=ref_dtype,
                    baseline_fn=None,
                    device=device,
                    timed_input_seed=timed_input_seed,
                    n_prompts=n_prompts,
                )

                def iso_build_batch(
                    index, _inp=_timed_input_for, _select=_iso_batch_select
                ):
                    return _select(_inp(int(index)))

            try:
                cand_timing = isolated_timed(
                    candidate,
                    spec.name,
                    timed_kind=timed_kind,
                    timed_shape=iso_timed_shape,
                    seed_base=timed_input_seed,
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=device,
                    timeout_ms=cand_timeout_limits,
                    build_batch=iso_build_batch,
                )
            except (
                CandidateWorkerFailed
            ) as exc:  # worker run crash / prep timeout / drop = failed (0)
                contract_pass = False
                cand_error = repr(exc)
                metrics = task_metric_metrics(
                    0.0, 0.0, higher_is_better=higher_is_better
                )
                metrics["error"] = cand_error
                print(
                    f"  ! candidate timing failed in worker (candidate failed): {exc}",
                    file=sys.stderr,
                )
            else:
                candidate_latency = cand_timing["median_ms"]
                candidate_latency, candidate_timeout_marker = _apply_candidate_timeout(
                    cand_timing, candidate_latency
                )
                if candidate_timeout_marker is not None:
                    contract_pass = False
                    metrics = {
                        "relative_metric_error": float("inf"),
                        "error": (
                            f"candidate timed out: steady-state forward "
                            f"{candidate_timeout_marker['candidate_first_slow_ms']:.1f}ms "
                            f"> {candidate_timeout_marker['timeout_ms']:.1f}ms "
                            f"(= {DEFAULT_CANDIDATE_TIMEOUT_FACTOR}x same-index baseline); "
                            f"accuracy eval skipped"
                        ),
                    }
                    print(
                        f"  candidate-timeout: aborted (first slow timed repeat "
                        f"{candidate_timeout_marker['candidate_first_slow_ms']:.1f}ms > "
                        f"{candidate_timeout_marker['timeout_ms']:.1f}ms, "
                        "same-index baseline) -> failed, score 0 (accuracy eval skipped)",
                        file=sys.stderr,
                    )
                else:
                    candidate_survived = True

    # ---- candidate cleared the timeout: NOW pay for the accuracy evals ----
    if candidate_survived:
        # candidate eval first (its module is still resident)
        try:
            from kacobench.sandbox.candidate_proxy import CandidateWorkerFailed

            try:
                cand_avg, cand_per_task = isolated_eval_accuracy(
                    candidate,
                    spec.name,
                    scored_by_task,
                    helper,
                    normalization_by_task,
                    case_input=case_input_cand,
                    device=device,
                )
            except (
                CandidateWorkerFailed
            ) as exc:  # worker forward crash/drop = candidate failure
                raise RuntimeError(
                    f"candidate accuracy forward failed in worker: {exc}"
                ) from exc
        except (
            Exception
        ) as exc:  # candidate eval crash = CANDIDATE contract failure (score 0)
            contract_pass = (
                False  # metric not computed -> ``failed``, not ``quality_failed``
            )
            cand_error = repr(exc)
            metrics = task_metric_metrics(0.0, 0.0, higher_is_better=higher_is_better)
            metrics["error"] = cand_error
            print(
                f"  ! candidate eval raised (candidate failed): {exc}\n"
                f"{_traceback.format_exc()}",
                file=sys.stderr,
            )

        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

        # release the candidate module, then reload a PRISTINE baseline for its accuracy eval.
        # Shut the WORKER down here too, so the low-priv candidate process frees its GPU
        # BEFORE PHASE 3 reloads the pristine baseline (no two-model coresidency across processes).
        case_input_cand = None
        candidate.shutdown()
        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # ---- PHASE 3: baseline ACCURACY eval on a fresh pristine module ----
        # TRADEOFF (deliberate): this baseline eval is GATED on the candidate
        # surviving the timeout. If the candidate times out / crashes first, PHASE 3 is skipped and a
        # broken baseline eval would not surface THAT run. This is the price of skipping the (very
        # slow) eval for a candidate already scored 0 on speed — the point of the timing-first order.
        # Mitigation: baseline *timing* (PHASE 1, unconditional) still fails loud on any forward-
        # level breakage, so only eval-path-specific breakage is deferred, and it surfaces on the
        # first candidate that reaches PHASE 3 (in a full suite, the first non-timeout submission).
        if contract_pass and cand_error is None:
            case_input_base2 = spec.build_case_input(
                meta, case.root, device=device, allow_download=not offline
            )
            baseline_fn2 = spec.make_baseline_fn(
                case_input=case_input_base2, ref_dtype=ref_dtype
            )
            try:
                quality_reference_input = None
                if case_input_base2.get(
                    "phase_protocol"
                ) == "transformer_prefill_decode_v1" and str(
                    case_input_base2.get("phase")
                ) in {"prefill", "decode"}:
                    quality_reference_input = spec.build_case_input(
                        meta,
                        case.root,
                        device=device,
                        allow_download=not offline,
                    )
                baseline_fn2 = compiled_quality_baseline_fn(
                    baseline_fn2,
                    case_input_base2,
                    device=device,
                    reference_module=(
                        quality_reference_input["module"]
                        if quality_reference_input is not None
                        else None
                    ),
                )
                quality_reference_input = None
                base_avg, base_per_task = spec.eval_accuracy(
                    baseline_fn2,
                    scored_by_task,
                    helper=helper,
                    normalization_by_task=normalization_by_task,
                    case_input=case_input_base2,
                    device=device,
                )
            except (
                Exception
            ) as exc:  # baseline eval crash = broken case/reference -> FAIL LOUD
                raise BrokenBaseline(
                    f"baseline eval raised for {case.case_id}: {exc!r}\n{_traceback.format_exc()}"
                ) from exc
            if spec.name == "mattergen_denoiser":
                metrics = {
                    "relative_metric_error": float(cand_avg),
                    "baseline_metric": float(base_avg),
                    "candidate_metric": float(cand_avg),
                }
            else:
                metrics = task_metric_metrics(
                    base_avg, cand_avg, higher_is_better=higher_is_better
                )
            case_input_base2 = baseline_fn2 = None
            if device.startswith("cuda"):
                import torch

                torch.cuda.empty_cache()

    # --- score through the unchanged status machine ----------------------------------
    outcome = score_case_input(
        metrics=metrics,
        thresholds=thresholds,
        baseline_latency_ms=baseline_latency,
        candidate_latency_ms=candidate_latency,
        contract_pass=contract_pass,
        heldout_pass=heldout_pass,
    )

    if threshold_overridden:
        row_threshold_status = "overridden"
    else:
        # No per-case _threshold_status under the uniform policy floor → "policy_default".
        # (A meta that still pins its own _threshold_status surfaces it verbatim.)
        row_threshold_status = meta.get("_threshold_status") or "policy_default"

    tasks = list(examples_by_task.keys())
    row = {
        "problem_id": case.problem_id,
        "case_id": case.case_id,
        "level": meta.get("level", ""),
        "family": meta.get("family", ""),
        "input_kind": case.input_kind,
        "quality_mode": "task_accuracy",
        "device": device,
        "tasks": tasks,
        "checkpoint_model": recipe.model,
        "checkpoint_revision": recipe.revision,
        "metrics": {
            "baseline_metric": base_avg,
            "candidate_metric": cand_avg,
            "relative_metric_error": metrics.get("relative_metric_error"),
            "per_task_baseline": {r["task"]: r.get("acc") for r in base_per_task},
            "per_task_candidate": {r["task"]: r.get("acc") for r in cand_per_task},
            # eval error, if any: a candidate construction/eval crash keeps its message NESTED here
            # (not a top-level "error", which run_suite treats as a broken suite). A broken
            # BASELINE never reaches this row — it raises BrokenBaseline (fail-loud) upstream.
            **({"error": metrics["error"]} if metrics.get("error") else {}),
        },
        # contract_reason: populated whenever the CANDIDATE violated the contract
        # (bad output / construction or eval crash -> contract_pass=False -> ``failed``), carrying the
        # human-readable cause. A broken baseline is never a row (it fails loud upstream).
        "contract_reason": None if contract_pass else metrics.get("error"),
        "heldout_pass": heldout_pass,
        "threshold": thresholds.get("relative_metric_error"),
        "threshold_status": row_threshold_status,
        "timing_phase": timing_phase,
        "candidate_timeout": candidate_timeout_marker,
        **outcome,
    }
    return row


def _run_case_octo_external(
    case,
    submission_path: str | Path,
    *,
    device: str,
    prep_timeout_s: float | None,
    metric_error_threshold: float | None,
    containment=None,
) -> dict[str, Any]:
    """Grade R1 through its JAX worker while preserving the standard result row.

    ``containment`` (a staging.ContainmentConfig) jails the JAX worker as the grading user; the
    contained wrapper passes it, the in-process development path leaves it unset.
    """

    from kacobench.evaluation.l3.octo_action_fidelity_external import (
        run_octo_submission,
    )
    from kacobench.sandbox.candidate_proxy import CandidateWorkerFailed

    if not str(device).startswith("cuda"):
        raise RuntimeError("Octo R1 requires --device cuda")
    thresholds = case.metric_thresholds()
    if metric_error_threshold is not None:
        thresholds["relative_metric_error"] = float(metric_error_threshold)
    try:
        report = run_octo_submission(
            case.meta,
            submission_path,
            repo_root=_REPO_ROOT,
            self_check=False,
            prep_timeout_s=prep_timeout_s,
            containment=containment,
        )
    except CandidateWorkerFailed as exc:
        metrics = {"relative_metric_error": float("inf"), "error": str(exc)}
        outcome = score_case_input(
            metrics=metrics,
            thresholds=thresholds,
            baseline_latency_ms=1.0,
            candidate_latency_ms=float("inf"),
            contract_pass=False,
            heldout_pass=False,
        )
        return {
            "problem_id": case.problem_id,
            "case_id": case.case_id,
            "level": "l3",
            "family": case.meta.get("family", "robotics"),
            "input_kind": case.input_kind,
            "quality_mode": "task_accuracy",
            "device": device,
            "tasks": ["octo_action_fidelity"],
            "checkpoint_model": case.meta["model_recipe"]["model"],
            "checkpoint_revision": case.meta["model_recipe"]["revision"],
            "metrics": metrics,
            "contract_reason": str(exc),
            "heldout_pass": False,
            "threshold": thresholds["relative_metric_error"],
            "threshold_status": (
                "overridden" if metric_error_threshold is not None else "policy_default"
            ),
            "timing_phase": "policy_action_chunk",
            "candidate_timeout": None,
            **outcome,
        }

    scored = report["result"]
    candidate_error = float(scored["relative_l2"])
    metrics = {
        "relative_metric_error": candidate_error,
        "baseline_metric": 0.0,
        "candidate_metric": candidate_error,
    }
    baseline_ms = float(report["baseline_inference_seconds"]) * 1000.0
    candidate_ms = float(report["candidate_inference_seconds"]) * 1000.0
    timeout_marker = None
    contract_pass = True
    if candidate_ms > DEFAULT_CANDIDATE_TIMEOUT_FACTOR * baseline_ms:
        contract_pass = False
        timeout_marker = {
            "candidate_median_ms": candidate_ms,
            "limit_ms": DEFAULT_CANDIDATE_TIMEOUT_FACTOR * baseline_ms,
            "factor": DEFAULT_CANDIDATE_TIMEOUT_FACTOR,
        }
        metrics["error"] = (
            f"candidate Octo inference median {candidate_ms:.3f}ms exceeds "
            f"{DEFAULT_CANDIDATE_TIMEOUT_FACTOR}x baseline"
        )
    outcome = score_case_input(
        metrics=metrics,
        thresholds=thresholds,
        baseline_latency_ms=baseline_ms,
        candidate_latency_ms=candidate_ms,
        contract_pass=contract_pass,
        heldout_pass=None,
    )
    return {
        "problem_id": case.problem_id,
        "case_id": case.case_id,
        "level": "l3",
        "family": case.meta.get("family", "robotics"),
        "input_kind": case.input_kind,
        "quality_mode": "task_accuracy",
        "device": device,
        "tasks": ["octo_action_fidelity"],
        "checkpoint_model": case.meta["model_recipe"]["model"],
        "checkpoint_revision": case.meta["model_recipe"]["revision"],
        "metrics": {
            "baseline_metric": 0.0,
            "candidate_metric": candidate_error,
            "relative_metric_error": metrics["relative_metric_error"],
            "rmse": float(scored["rmse"]),
            "per_instruction_class_relative_l2": scored[
                "per_instruction_class_relative_l2"
            ],
            "per_instruction_class_rmse": scored["per_instruction_class_rmse"],
            **({"error": metrics["error"]} if metrics.get("error") else {}),
        },
        "contract_reason": None if contract_pass else metrics.get("error"),
        "heldout_pass": None,
        "threshold": thresholds["relative_metric_error"],
        "threshold_status": (
            "overridden" if metric_error_threshold is not None else "policy_default"
        ),
        "timing_phase": "policy_action_chunk",
        "timing_scope": "sampled_single_action_median_excluding_load_build_and_jit_warmup",
        "timing_calls": report["timing_calls"],
        "quality_calls": report["inference_calls"],
        "candidate_timeout": timeout_marker,
        **outcome,
    }
