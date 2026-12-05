# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal schema-v3 L1 Case scorer.

One Case is evaluated on the three opaque seeds owned by the shared harness.
Each seed gets a fresh complete payload, fresh candidate worker/build, scored
and held-out correctness checks, and timing over runtime-only rerolls. The
three fallback-aware seed speedups are geometrically averaged into the single
formal Case score.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import math
import os
import shutil
import statistics
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from kacobench.evaluation.grading.l1_case_runtime import (
    L1CaseRuntimeError,
    accuracy_mode_from_meta,
    candidate_build_input,
    candidate_runtime_input,
    flatten_output,
    int8_relative_l2,
    is_formal_l1_case_dir,
    load_case_meta,
    materialize_case_instance,
    native_baseline,
    private_reference,
    recurrent_continuation_operands,
    replace_runtime_operands,
)
from kacobench.evaluation.grading.l1_reference import check_accuracy_contract
from kacobench.evaluation.grading import repository_root
from kacobench.workspace_policy import public_runtime_ignore
from kacobench.evaluation.grading.scoring_seeds import derive_case_scoring_seeds
from kacobench.evaluation.scoring import (
    effective_l1_int8_relative_l2_limit,
    strict_output_equivalence,
    parse_l12_quality_constraint,
    validate_quality_constraints,
)
from kacobench.evaluation.grading.timing_verify import TimedOutputVerifier
from kacobench.sandbox import candidate_proxy as CP
from kacobench.sandbox import staging as S
from kacobench.evaluation.grading.containment.grade_context import ContainmentContext
from kacobench.evaluation.grading.containment.grade_l3_isolated import (
    _stage_worker_cwd,
    _worker_jail_env,
)
from kacobench.timing import time_varying_input, timing_for_level


ROOT = repository_root()
_PUBLIC_META_FIELDS = (
    "schema_version",
    "artifact_kind",
    "level",
    "family",
    "problem_id",
    "case_id",
    "semantic_role",
    "public_operation",
    "tensor_boundary",
    "dtype",
    "shape",
    "operand_visibility",
)


class L1RunnerError(RuntimeError):
    """The requested formal L1 Case cannot be evaluated safely."""


def is_l1_case_dir(case_dir: str | os.PathLike[str]) -> bool:
    """Compatibility name used by ``run_case`` for formal schema-v3 leaves."""

    return is_formal_l1_case_dir(case_dir)


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu")
    if isinstance(value, Mapping):
        return {str(key): _to_cpu(nested) for key, nested in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_cpu(nested) for nested in value)
    if isinstance(value, list):
        return [_to_cpu(nested) for nested in value]
    return value


def _runtime_seed(
    scoring_seed: int, case_id: str, domain: str, ordinal: int = 0
) -> int:
    payload = "\x1f".join(
        (
            "kaco-l1-runtime-v3",
            str(scoring_seed),
            case_id,
            domain,
            str(ordinal),
        )
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _failed_accuracy() -> dict[str, Any]:
    return {"passed": False, "structural": False, "metrics": {}, "metric_checks": {}}


def _strict_accuracy(candidate: Any, reference: Any) -> dict[str, Any]:
    passed, reason = strict_output_equivalence(_to_cpu(reference), candidate)
    return {
        "passed": passed,
        "structural": passed,
        "metrics": {},
        "metric_checks": {"strict_output_equivalence": passed},
        "reason": reason,
    }


def _public_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {key: meta[key] for key in _PUBLIC_META_FIELDS}


def _recurrent_rollout(
    proxy: CP.CandidateProxy,
    meta: Mapping[str, Any],
    instance: Any,
    first_candidate: Any,
    first_reference: Any,
    *,
    scoring_seed: int,
    accuracy_mode: str,
    ablation_quality: str,
    l12_quality_constraint: str | float,
) -> list[dict[str, Any]]:
    if not (
        isinstance(first_reference, Mapping)
        and set(first_reference) == {"output", "new_state"}
    ):
        return []
    if not isinstance(first_candidate, Mapping) or "new_state" not in first_candidate:
        return [_failed_accuracy()]
    future = recurrent_continuation_operands(
        instance,
        master_seed=scoring_seed,
        future_steps=2,
    )
    candidate_state = first_candidate["new_state"]
    reference_state = first_reference["new_state"]
    reports: list[dict[str, Any]] = []
    for operands in future:
        step_instance = dataclasses.replace(
            instance,
            warmup_len=0,
            scored_steps=1,
            operands=dict(operands),
            incoming_state=reference_state,
        )
        step_reference = private_reference(step_instance)
        runtime = candidate_runtime_input(
            instance,
            recurrent_operands=operands,
            incoming_state=candidate_state,
        )
        step_candidate = proxy.run_l1(runtime, expected_output=_to_cpu(step_reference))
        report = (
            _strict_accuracy(step_candidate, native_baseline(step_instance))
            if ablation_quality == "strict"
            else check_accuracy_contract(
                step_candidate,
                _to_cpu(step_reference),
                step_instance,
                accuracy_mode=accuracy_mode,
                relative_l2_max=(
                    l12_quality_constraint
                    if l12_quality_constraint != "INT8"
                    else effective_l1_int8_relative_l2_limit(
                        int8_relative_l2(meta, step_instance, step_reference)
                    )
                ),
                expose_metrics=False,
            )
        )
        reports.append(report)
        if not isinstance(step_candidate, Mapping) or "new_state" not in step_candidate:
            break
        candidate_state = step_candidate["new_state"]
        reference_state = step_reference["new_state"]
    return reports


def _timing_instance(
    meta: Mapping[str, Any],
    fixed_instance: Any,
    scoring_seed: int,
    index: int,
    device: str,
) -> Any:
    rerolled = materialize_case_instance(
        meta,
        _runtime_seed(scoring_seed, str(meta["case_id"]), "timing", index),
        device=device,
    )
    return replace_runtime_operands(fixed_instance, rerolled)


def _time_seed(
    proxy: CP.CandidateProxy,
    meta: Mapping[str, Any],
    instance: Any,
    *,
    scoring_seed: int,
    device: str,
    n_warmup: int,
    n_repeat: int,
) -> dict[str, Any]:
    verifier = TimedOutputVerifier(
        secret_seed=_runtime_seed(scoring_seed, str(meta["case_id"]), "verifier"),
        device=device,
        extract=flatten_output,
    )

    def baseline_input(index: int) -> Any:
        return _timing_instance(meta, instance, scoring_seed, index, device)

    baseline_timing = time_varying_input(
        native_baseline,
        baseline_input,
        n_warmup=n_warmup,
        n_repeat=n_repeat,
        device=device,
        on_result=verifier.stash_baseline,
    )

    warm = max(0, n_warmup)
    reps = max(1, n_repeat)
    # Prepare this seed's candidate inputs/references before the worker timing
    # loop. Parent-side CUDA work between requests perturbs short worker runs,
    # even when that work is outside the CUDA event interval. Keep the pool on
    # CPU; only the current runtime input crosses into the candidate worker.
    prepared_inputs: list[tuple[dict[str, Any], Any]] = []
    for index in range(warm + reps):
        timed_instance = _timing_instance(meta, instance, scoring_seed, index, device)
        expected = _to_cpu(native_baseline(timed_instance))
        runtime = _to_cpu(candidate_runtime_input(timed_instance))
        prepared_inputs.append((runtime, expected))
    del timed_instance

    for index in range(warm):
        runtime, expected = prepared_inputs[index]
        proxy.run_l1(runtime, expected_output=expected)

    samples: list[float] = []
    for offset in range(reps):
        index = warm + offset
        runtime, expected = prepared_inputs[index]
        output, elapsed_ms = proxy.run_l1_timed(
            runtime,
            expected_output=expected,
        )
        # A missing or non-positive reported time cannot yield a speedup; record it as unbounded
        # so the seed fails timing instead of crashing the grade.
        valid_time = isinstance(elapsed_ms, (int, float)) and elapsed_ms > 0
        samples.append(float(elapsed_ms) if valid_time else float("inf"))
        verifier.check_candidate(index, output)

    candidate_median = statistics.median(samples) if samples else float("inf")
    return {
        "baseline_latency_ms": float(baseline_timing["median_ms"]),
        "candidate_latency_ms": float(candidate_median),
        "candidate_timed_out": False,
        "timed_output_verification": verifier.diverged,
        "timing_passed": bool(samples)
        and math.isfinite(candidate_median)
        and verifier.diverged is None,
        "n_warmup": warm,
        "n_repeat": len(samples),
    }


def _score_one_seed(
    *,
    meta: Mapping[str, Any],
    scoring_seed: int,
    seed_ordinal: int,
    device: str,
    prep_timeout_s: float | None,
    worker_deadline_s: float,
    n_warmup: int,
    n_repeat: int,
    context: ContainmentContext,
    staging_dir: str,
    staged_submission: str,
    staging_root: str,
    jail_env: Mapping[str, str],
    runtime_python: str,
    ablation_quality: str,
    l12_quality_constraint: str | float,
) -> dict[str, Any]:
    accuracy_mode = accuracy_mode_from_meta(meta)
    instance = materialize_case_instance(meta, scoring_seed, device=device)
    private = private_reference(instance)
    reference = _to_cpu(private)
    scored_quality_limit = (
        l12_quality_constraint
        if l12_quality_constraint != "INT8"
        else effective_l1_int8_relative_l2_limit(
            int8_relative_l2(meta, instance, private)
        )
    )
    heldout_reroll = materialize_case_instance(
        meta,
        _runtime_seed(scoring_seed, str(meta["case_id"]), "heldout"),
        device=device,
    )
    heldout_instance = replace_runtime_operands(instance, heldout_reroll)
    heldout_private = private_reference(heldout_instance)
    heldout_reference = _to_cpu(heldout_private)
    heldout_quality_limit = (
        l12_quality_constraint
        if l12_quality_constraint != "INT8"
        else effective_l1_int8_relative_l2_limit(
            int8_relative_l2(meta, heldout_instance, heldout_private)
        )
    )

    scored_accuracy = _failed_accuracy()
    heldout_accuracy = _failed_accuracy()
    rollout_accuracy: list[dict[str, Any]] = []
    timing: dict[str, Any] = {
        "baseline_latency_ms": None,
        "candidate_latency_ms": None,
        "candidate_timed_out": False,
        "timed_output_verification": None,
        "timing_passed": False,
    }
    candidate_error = None
    proxy = None
    try:
        proxy = CP.launch_candidate_worker(
            context.cfg,
            cwd=staging_dir,
            jail_env=dict(jail_env),
            device=device,
            deadline_s=worker_deadline_s,
            runtime_python=runtime_python,
            worker_submission_path=staged_submission,
            worker_case_root=staging_root,
        )
        proxy.build_l1(
            public_meta=_public_meta(meta),
            candidate_build_input=candidate_build_input(instance),
            prep_timeout_s=prep_timeout_s,
        )
        candidate = proxy.run_l1(
            candidate_runtime_input(instance),
            expected_output=reference,
        )
        scored_accuracy = (
            _strict_accuracy(candidate, native_baseline(instance))
            if ablation_quality == "strict"
            else check_accuracy_contract(
                candidate,
                reference,
                instance,
                accuracy_mode=accuracy_mode,
                relative_l2_max=scored_quality_limit,
                expose_metrics=False,
            )
        )
        if scored_accuracy["passed"]:
            rollout_accuracy = _recurrent_rollout(
                proxy,
                meta,
                instance,
                candidate,
                private,
                scoring_seed=scoring_seed,
                accuracy_mode=accuracy_mode,
                ablation_quality=ablation_quality,
                l12_quality_constraint=l12_quality_constraint,
            )
        heldout_candidate = proxy.run_l1(
            candidate_runtime_input(heldout_instance),
            expected_output=heldout_reference,
        )
        heldout_accuracy = (
            _strict_accuracy(heldout_candidate, native_baseline(heldout_instance))
            if ablation_quality == "strict"
            else check_accuracy_contract(
                heldout_candidate,
                heldout_reference,
                heldout_instance,
                accuracy_mode=accuracy_mode,
                relative_l2_max=heldout_quality_limit,
                expose_metrics=False,
            )
        )
        recurrent = isinstance(reference, Mapping) and set(reference) == {
            "output",
            "new_state",
        }
        correctness_passed = (
            scored_accuracy["passed"]
            and heldout_accuracy["passed"]
            and (
                not recurrent
                or (
                    len(rollout_accuracy) == 2
                    and all(r["passed"] for r in rollout_accuracy)
                )
            )
        )
        if correctness_passed:
            timing = _time_seed(
                proxy,
                meta,
                instance,
                scoring_seed=scoring_seed,
                device=device,
                n_warmup=n_warmup,
                n_repeat=n_repeat,
            )
    except CP.CandidateWorkerFailed as exc:
        candidate_error = str(exc)
    finally:
        if proxy is not None:
            proxy.shutdown()

    recurrent = isinstance(reference, Mapping) and set(reference) == {
        "output",
        "new_state",
    }
    correctness_passed = (
        scored_accuracy["passed"]
        and heldout_accuracy["passed"]
        and (
            not recurrent
            or (
                len(rollout_accuracy) == 2
                and all(r["passed"] for r in rollout_accuracy)
            )
        )
    )
    passed = correctness_passed and bool(timing["timing_passed"])
    baseline_ms = timing["baseline_latency_ms"]
    candidate_ms = timing["candidate_latency_ms"]
    raw_speedup = (
        float(baseline_ms) / float(candidate_ms)
        if passed
        and baseline_ms
        and candidate_ms
        and 0 < float(candidate_ms) < float("inf")
        else None
    )
    passed = passed and raw_speedup is not None
    return {
        "seed_ordinal": seed_ordinal,
        "status": "passed" if passed else "failed",
        "correctness_pass": correctness_passed,
        "timing_pass": bool(timing["timing_passed"]),
        "raw_speedup": raw_speedup,
        "baseline_latency_ms": baseline_ms,
        "candidate_latency_ms": candidate_ms,
        "accuracy": scored_accuracy,
        "heldout_accuracy": heldout_accuracy,
        "rollout_accuracy": rollout_accuracy,
        "timing": timing,
        "candidate_error": candidate_error,
    }


def run_l1_case(
    case_dir: str | os.PathLike[str],
    submission_path: str | os.PathLike[str],
    *,
    master_seed: int,
    device: str = "cpu",
    prep_timeout_s: float | None = 120.0,
    worker_deadline_s: float = 1200.0,
    n_warmup: int | None = None,
    n_repeat: int | None = None,
    ablation_quality: str = "default",
    l12_quality_constraint: str | float | None = None,
) -> dict[str, Any]:
    """Score one formal L1 Case and return one fallback-aware Case row."""

    validate_quality_constraints(
        l12_quality_constraint, None, strict=ablation_quality == "strict"
    )
    l12_quality_constraint = parse_l12_quality_constraint(
        l12_quality_constraint if l12_quality_constraint is not None else "INT8"
    )
    if type(master_seed) is not int:
        raise L1RunnerError("master_seed must be an evaluator-private integer")
    case_path = Path(case_dir).resolve()
    submission = Path(submission_path).resolve()
    submission_entry = submission / "solution.py" if submission.is_dir() else submission
    if not submission_entry.is_file():
        raise L1RunnerError(f"submission does not exist: {submission}")
    try:
        meta = load_case_meta(case_path)
    except L1CaseRuntimeError as exc:
        raise L1RunnerError(str(exc)) from exc

    timing_policy = timing_for_level("l1")
    warmup = timing_policy["n_warmup"] if n_warmup is None else int(n_warmup)
    repeat = timing_policy["n_repeat"] if n_repeat is None else int(n_repeat)
    if warmup < 0 or repeat <= 0:
        raise L1RunnerError(
            "n_warmup must be nonnegative and n_repeat must be positive"
        )

    context = ContainmentContext.from_env(repo=str(ROOT))
    if context.cfg.attestable and (
        context.preflight_result is None or not context.preflight_result.ok
    ):
        problems = (
            []
            if context.preflight_result is None
            else context.preflight_result.problems
        )
        raise L1RunnerError(f"candidate containment preflight failed: {problems}")

    temp_parent = submission.parent / ".tmp"
    temp_parent.mkdir(exist_ok=True)
    staging_dir, staged_submission, staging_root = _stage_worker_cwd(
        str(submission), parent_dir=str(temp_parent)
    )
    # The grading user has no home directory: point HOME and the compiler caches (Triton, Inductor,
    # torch extensions) into the job's writable scratch, as for L3 workers.
    jail_env: dict[str, str] = _worker_jail_env(
        context.cfg,
        checkpoint_cache_dir=None,
        offline=True,
        hf_modules_dir=os.path.join(staging_root, "hf_modules"),
        scratch_dir=staging_root,
        meta=meta,
    )
    if not context.cfg.attestable:
        public_runtime = Path(staging_dir) / "public_runtime"
        shutil.copytree(
            Path(__file__).resolve().parents[2],
            public_runtime / "kacobench",
            ignore=public_runtime_ignore,
        )
        jail_env["PYTHONPATH"] = str(public_runtime)
    runtime_python = S._runtime_python(context.cfg)
    if not context.cfg.attestable and not S.resolve_runtime_python(
        context.cfg.runtime_dir
    ):
        # Dev-degrade has no provisioned official runtime.  Bind the worker to
        # the evaluator interpreter instead of an unrelated system `python3`
        # that may not satisfy this checkout's language/package contract.
        runtime_python = sys.executable
    seed_rows: list[dict[str, Any]] = []
    # Attested grades share one grading UID whose leftovers are reaped below; serialise them.
    grading_lock = contextlib.ExitStack()
    grading_lock.enter_context(S.grading_user_lock(context.cfg))
    try:
        seeds = derive_case_scoring_seeds(
            master_seed, level="l1", case_id=str(meta["case_id"])
        )
        for ordinal, scoring_seed in enumerate(seeds):
            seed_rows.append(
                _score_one_seed(
                    meta=meta,
                    scoring_seed=scoring_seed,
                    seed_ordinal=ordinal,
                    device=device,
                    prep_timeout_s=prep_timeout_s,
                    worker_deadline_s=worker_deadline_s,
                    n_warmup=warmup,
                    n_repeat=repeat,
                    context=context,
                    staging_dir=staging_dir,
                    staged_submission=staged_submission,
                    staging_root=staging_root,
                    jail_env=jail_env,
                    runtime_python=runtime_python,
                    ablation_quality=ablation_quality,
                    l12_quality_constraint=l12_quality_constraint,
                )
            )
    except CP.CandidateWorkerInfra as exc:
        raise L1RunnerError(
            f"candidate process boundary failed before READY: {exc}"
        ) from exc
    finally:
        if context.cfg.attestable:
            leftovers = S.kill_grading_user_procs(context.cfg.grading_user)
            if leftovers:
                S.remove_job_dir(staging_dir, context.cfg)
                grading_lock.close()
                raise L1RunnerError(
                    f"candidate containment left worker processes: {leftovers}"
                )
        S.remove_job_dir(staging_dir, context.cfg)
        grading_lock.close()
        try:
            temp_parent.rmdir()  # only when no other job still uses it
        except OSError:
            pass

    passed_count = sum(row["status"] == "passed" for row in seed_rows)
    all_passed = passed_count == len(seed_rows)
    if all_passed:
        raw_speedups = [float(row["raw_speedup"]) for row in seed_rows]
        raw_case_score = math.exp(
            sum(math.log(value) for value in raw_speedups) / len(raw_speedups)
        )
        speedup_score = max(raw_case_score, 1.0)
    else:
        speedup_score = 1.0
    return {
        "schema_version": 3,
        "row_kind": "formal_case",
        "level": "l1",
        "family": meta["family"],
        "problem_id": meta["problem_id"],
        "case_id": meta["case_id"],
        "status": "passed" if all_passed else "failed",
        "speedup_score": speedup_score,
        "fallback_applied": not all_passed,
        "num_scoring_seeds": len(seed_rows),
        "num_passed_seeds": passed_count,
        "candidate_process_boundary": True,
        "containment_attestable": context.cfg.attestable,
        "ablation_quality": ablation_quality,
        "quality_constraint": "strict"
        if ablation_quality == "strict"
        else l12_quality_constraint,
        "seed_results": seed_rows,
    }


__all__ = ["L1RunnerError", "is_l1_case_dir", "run_l1_case"]
