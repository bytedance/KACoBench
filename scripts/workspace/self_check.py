#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Run public self-checks for a solver submission inside its prepared workspace.

L1/L2 use the formal materialized proxy inputs; L3 uses public task-quality fixtures.
Results provide feedback during solving and do not replace formal grading.

Usage:
    python self_check.py solution.py [--device cpu|cuda] [--raw]
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import random
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def _resolve_lib_dir() -> Path:
    """Find the solver library beside this script, or in the source checkout."""
    here = Path(__file__).resolve().parent
    if (here / "kacobench").is_dir():
        return here
    if (here.parent / "kacobench").is_dir():
        return here.parent
    if (here.parent.parent / "kacobench").is_dir():
        return here.parent.parent  # scripts/workspace/self_check.py -> repo root
    return here  # not found: let the import raise the actionable error


# --------------------------------------------------------------------------- #
# Workspace policy constants (proxy-input file name/format) live in                   #
# kacobench/workspace_policy.py, which ships (frozen) beside this file. We exec that  #
# file DIRECTLY rather than `import kacobench.workspace_policy`, so loading it does   #
# not pull in the torch-dependent package __init__.                                  #
# --------------------------------------------------------------------------- #
def _load_workspace_policy():
    policy_path = _resolve_lib_dir() / "kacobench" / "workspace_policy.py"
    spec = importlib.util.spec_from_file_location("_kaco_workspace_policy", policy_path)
    if spec is None or spec.loader is None:
        raise SystemExit(
            f"error: cannot load the workspace policy from {policy_path}\n"
            "  The release build must ship one kacobench/ beside self_check.py."
        )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_policy = _load_workspace_policy()


DRIVER_CONTEXT_ENV = "KACO_DRIVER_CONTEXT"


def _driver_context() -> dict[str, Any]:
    """Settings the agent driver hands to this self-check (empty for a standalone run).

    ``KACO_DRIVER_CONTEXT`` names a JSON object written by the driver: ``device``,
    ``expected_python``, ``candidate_prep_timeout``, ``ablation_quality`` and, for L3 worker legs,
    ``selfcheck_lock_fd``."""
    path = os.environ.get(DRIVER_CONTEXT_ENV, "").strip()
    if not path:
        return {}
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {DRIVER_CONTEXT_ENV}={path!r} is unreadable: {exc}")
    if not isinstance(value, dict):
        raise SystemExit(f"error: {DRIVER_CONTEXT_ENV}={path!r} is not a JSON object")
    return value


def _strict_quality_ablation() -> bool:
    return _driver_context().get("ablation_quality", "default") == "strict"


def _l3_relative_metric_error_limit(spec: dict) -> float:
    from kacobench.caseio import DEFAULT_RELATIVE_METRIC_ERROR
    from kacobench.evaluation.scoring import parse_l3_quality_constraint

    return (
        0.0
        if _strict_quality_ablation()
        else parse_l3_quality_constraint(
            spec.get("l3_quality_constraint", DEFAULT_RELATIVE_METRIC_ERROR)
        )
    )


# --------------------------------------------------------------------------- #
# Spec loading — public machine-readable contract #
# --------------------------------------------------------------------------- #
def _load_spec(workspace: Path) -> tuple[dict, list[str]]:
    """Read the public machine spec written by the workspace builder."""
    spec_path = workspace / "spec.json"
    if not spec_path.is_file():
        raise SystemExit(
            f"error: spec.json is missing from {workspace}; rebuild the solver workspace"
        )
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise SystemExit(f"error: spec.json is not a JSON object: {spec_path}")
    return spec, []


# --------------------------------------------------------------------------- #
# Submission loading — mirrors kacobench/evaluation/grade_common.py:_load_submission  #
# --------------------------------------------------------------------------- #
def _load_submission(path: Path):
    mod_name = f"_kacosub_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import submission {path}")
    module = importlib.util.module_from_spec(spec)
    # Register BEFORE exec so a torch.compile / inductor worker subprocess (or any
    # `import _kacosub_solution` triggered during compilation) can re-resolve the module by
    # name instead of failing with ModuleNotFoundError — otherwise a candidate that uses
    # torch.compile(mode="reduce-overhead"/"max-autotune") crashes during construction through no fault
    # of the solution. Mirrors kacobench.evaluation.grade_common._load_submission.
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "SOLUTION"):
        raise AttributeError(f"{path} must define a module-level `SOLUTION` class")
    solution_class = module.SOLUTION
    if not isinstance(solution_class, type):
        raise TypeError(
            f"{path} must expose the solution class as `SOLUTION`, not an instance"
        )
    return solution_class


def _prep_budget_for_spec(spec, override_s=None, disabled=False):
    """A candidate-preparation budget for the self-check, matching how the grader bounds the
    candidate's untimed import/construction/first-call. self_check is the agent/iterate PROXY, so an
    agent whose construction/compile blows the per-level budget must see the SAME ``failed`` verdict it would get
    when scored — otherwise it iterates against feedback that does not match the grade.

    Resolution (highest first): explicit CLI ``--candidate-prep-timeout`` / ``--no-candidate-prep-
    timeout`` (``override_s`` / ``disabled``) > the per-level default. A bad value (non-numeric /
    NaN / Inf / negative) FAILS LOUD via the shared validator."""
    from kacobench.evaluation.grade_common import (
        CandidatePrepBudget,
        prep_timeout_for_level,
    )

    level = str(spec.get("level", "")).lower()
    if disabled:
        return CandidatePrepBudget(None)
    return CandidatePrepBudget(prep_timeout_for_level(level, override_s=override_s))


def _satisfies_contract(solution, KacoSolution) -> bool:
    """True iff a constructed solution exposes its id and timed forward method."""
    if isinstance(solution, KacoSolution):
        return True
    return hasattr(solution, "solution_id") and callable(
        getattr(solution, "forward", None)
    )


def _load_materialized_proxy_payload(workspace: Path, *, device: str) -> dict:
    """Load the one handoff-built L1/L2 proxy artifact, failing loud on any drift."""
    import torch

    proxy_path = workspace / _policy.PROXY_INPUT_NAME
    if not proxy_path.is_file():
        raise SystemExit(
            f"error: materialized proxy input is missing: {proxy_path}\n"
            "  Re-build this L1/L2 workspace with scripts/workspace/kaco_handoff.py; "
            "self-check will not fall back to regenerating the input."
        )
    try:
        payload = torch.load(proxy_path, map_location=device, weights_only=False)
    except Exception as exc:
        raise SystemExit(
            f"error: could not load materialized proxy input {proxy_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise SystemExit(
            f"error: malformed materialized proxy input {proxy_path}: payload is not a dict"
        )
    if payload.get("format") != _policy.PROXY_INPUT_FORMAT:
        raise SystemExit(
            f"error: malformed materialized proxy input {proxy_path}: "
            f"expected format {_policy.PROXY_INPUT_FORMAT!r}"
        )
    if payload.get("protocol") == "formal_l1":
        if not isinstance(payload.get("build_input"), dict) or not isinstance(
            payload.get("runtime_input"), dict
        ):
            raise SystemExit(
                f"error: malformed formal L1 proxy input {proxy_path}: "
                "build_input/runtime_input must be dicts"
            )
        return payload
    if payload.get("protocol") == "formal_l2":
        inputs = payload.get("inputs")
        if not isinstance(inputs, list) or not inputs:
            raise SystemExit(
                f"error: malformed formal L2 proxy input {proxy_path}: inputs must be non-empty"
            )
        for index, row in enumerate(inputs):
            if not isinstance(row, dict) or not isinstance(row.get("case_input"), dict):
                raise SystemExit(
                    f"error: malformed formal L2 proxy input {proxy_path}: inputs[{index}]"
                )
            if not isinstance(row.get("autocast"), dict):
                raise SystemExit(
                    f"error: malformed formal L2 execution metadata {proxy_path}: inputs[{index}]"
                )
        return payload
    raise SystemExit(f"error: unsupported proxy input protocol: {proxy_path}")


def _run_formal_l1_path(
    spec: dict,
    payload: dict,
    submission: Path,
    args,
    scoring,
    timing,
    KacoSolution,
) -> dict:
    """Run the public L1 proxy through the grader's candidate worker protocol."""

    from kacobench.sandbox.candidate_proxy import launch_candidate_worker
    from kacobench.sandbox.staging import ContainmentConfig

    proxy = None
    try:
        # The child inherits the self-check's interpreter and outer containment.
        # Use the answer-free library beside this checker, not the private grader.
        proxy = launch_candidate_worker(
            ContainmentConfig(grading_user=""),
            cwd=str(submission.resolve().parent),
            jail_env={"PYTHONPATH": str(_resolve_lib_dir())},
            device=args.device,
            deadline_s=None,
            runtime_python=sys.executable,
            worker_submission_path=str(submission.resolve()),
        )
        return _run_formal_l1_worker_path(spec, payload, args, scoring, timing, proxy)
    except Exception as exc:
        return {
            "route": "formal_l1",
            "seed": args.seed,
            "device": args.device,
            "input_source": "materialized_proxy",
            "run_pass": False,
            "run_reason": f"formal L1 worker failed: {exc}",
        }
    finally:
        if proxy is not None:
            proxy.shutdown()


def _run_formal_l1_worker_path(spec, payload, args, scoring, timing, proxy) -> dict:
    """Keep public quality checks in the parent; execute the candidate in the child."""

    import statistics
    import torch

    from kacobench.input_ownership import clone_case_input
    from kacobench.sandbox.candidate_worker_main import _tree_to_device
    from kacobench.evaluation.l1.public import (
        flatten_tensor_tree,
        int8_reference,
        public_reference,
        tensor_tree_signature,
        tree_relative_l2_error,
    )

    notes = [
        "formal L1 proxy: all operands came from one generated public realization; "
        "build-time and runtime views match the official candidate ABI"
    ]
    result: dict[str, Any] = {
        "route": "formal_l1",
        "seed": args.seed,
        "device": args.device,
        "input_source": "materialized_proxy",
    }
    prep_budget = _prep_budget_for_spec(
        spec,
        override_s=getattr(args, "candidate_prep_timeout_s", None),
        disabled=getattr(args, "no_candidate_prep_timeout", False),
    )
    try:
        proxy.build_l1(
            public_meta=spec,
            candidate_build_input=payload["build_input"],
            prep_timeout_s=prep_budget.total_s,
            retain_run_inputs=True,
        )
    except Exception as exc:
        result.update(
            run_pass=False, run_reason=f"import/SOLUTION error: {exc}", notes=notes
        )
        return result
    try:
        y_ref = public_reference(spec, payload["build_input"], payload["runtime_input"])
        y_cand = proxy.run_l1(payload["runtime_input"], expected_output=y_ref)
        # IPC returns CPU tensors. Restore the public comparison device off-clock.
        y_cand = _tree_to_device(y_cand, args.device)
    except Exception as exc:
        result.update(
            run_pass=False,
            run_reason=f"formal L1 proxy execution raised: {exc}",
            notes=notes,
        )
        return result

    try:
        reference_signature = tensor_tree_signature(y_ref)
        candidate_signature = tensor_tree_signature(y_cand)
    except Exception as exc:
        result.update(
            run_pass=False, run_reason=f"invalid output tree: {exc}", notes=notes
        )
        return result
    if candidate_signature != reference_signature:
        result.update(
            run_pass=False,
            run_reason=f"output tree mismatch: got {candidate_signature!r}, "
            f"expected {reference_signature!r}",
            notes=notes,
        )
        return result

    reference_flat = flatten_tensor_tree(y_ref)
    candidate_flat = flatten_tensor_tree(y_cand)
    relative_l2 = tree_relative_l2_error(y_ref, y_cand)
    constraint = scoring.parse_l12_quality_constraint(
        spec.get("l12_quality_constraint", "INT8")
    )
    int8_relative_l2 = None
    if constraint == "INT8":
        int8_output = int8_reference(
            spec, payload["build_input"], payload["runtime_input"]
        )
        int8_relative_l2 = tree_relative_l2_error(y_ref, int8_output)
        quality_limit_relative_l2 = scoring.effective_l1_int8_relative_l2_limit(
            int8_relative_l2
        )
    else:
        quality_limit_relative_l2 = constraint
    candidate_finite = bool(torch.isfinite(candidate_flat).all().item())
    if _strict_quality_ablation():
        strict_passed, strict_reason = scoring.strict_output_equivalence(y_ref, y_cand)
        proxy_passed = candidate_finite and strict_passed
        proxy_failed = [] if proxy_passed else ["strict_output_equivalence"]
    else:
        strict_reason = None
        proxy_passed = candidate_finite and relative_l2 <= quality_limit_relative_l2
        proxy_failed = [] if proxy_passed else ["relative_l2"]
    result.update(
        run_pass=candidate_finite,
        run_reason=None if candidate_finite else "candidate output contains NaN or Inf",
        output_shape=list(reference_flat.shape),
        output_dtype=str(reference_flat.dtype),
        candidate_dtype=str(candidate_flat.dtype),
        candidate_finite=candidate_finite,
        deviation={"relative_l2": relative_l2},
        int8_reference_relative_l2=int8_relative_l2,
        int8_quality_limit_relative_l2=quality_limit_relative_l2
        if constraint == "INT8"
        else None,
        quality_limit_relative_l2=quality_limit_relative_l2,
        quality_constraint=constraint,
        proxy_quality_pass=bool(proxy_passed),
        proxy_failed_metrics=proxy_failed,
        quality_policy=(
            "strict_output_equivalence"
            if _strict_quality_ablation()
            else "capped_int8_relative_l2"
            if constraint == "INT8"
            else "fixed_relative_l2"
        ),
        strict_failure_reason=strict_reason,
    )
    policy = timing.timing_for_level("l1")
    if args.n_warmup is not None:
        policy["n_warmup"] = args.n_warmup
    if args.n_repeat is not None:
        policy["n_repeat"] = args.n_repeat
    try:
        # Give each warmup/repeat its own equal-valued runtime input. Cloning is
        # off-clock; build-time operands keep their storage.
        input_count = max(0, policy["n_warmup"]) + max(1, policy["n_repeat"])
        baseline_inputs = [
            clone_case_input(payload["runtime_input"]) for _ in range(input_count)
        ]
        base_t = timing.time_varying_input(
            lambda runtime: public_reference(spec, payload["build_input"], runtime),
            lambda index: baseline_inputs[index],  # noqa: F821 (used before the del below)
            n_warmup=policy["n_warmup"],
            n_repeat=policy["n_repeat"],
            device=args.device,
        )
        del baseline_inputs
        # Each request is received into fresh child-local storage and retained
        # until shutdown. Transfer is off-clock; use the worker's forward timing.
        for _ in range(max(0, policy["n_warmup"])):
            proxy.run_l1(payload["runtime_input"], expected_output=y_ref)
        samples = []
        for _ in range(max(1, policy["n_repeat"])):
            _, elapsed_ms = proxy.run_l1_timed(
                payload["runtime_input"], expected_output=y_ref
            )
            samples.append(elapsed_ms)
        base_ms, cand_ms = base_t["median_ms"], statistics.median(samples)
        result["speed"] = {
            "baseline_latency_ms": base_ms,
            "candidate_latency_ms": cand_ms,
            "speedup": (base_ms / cand_ms) if cand_ms else 0.0,
            "speedup_score": (base_ms / cand_ms) if cand_ms else 0.0,
        }
    except Exception as exc:
        result.update(
            run_pass=False, run_reason=f"formal L1 timing raised: {exc}", notes=notes
        )
        return result
    result["notes"] = notes
    return result


def _run_formal_l2_path(
    spec: dict,
    payload: dict,
    submission: Path,
    args,
    dispatch,
    scoring,
    timing,
    KacoSolution,
) -> dict:
    """Run the candidate on every real alternate-layer L2 self-check input."""
    import torch

    from kacobench.input_ownership import clone_case_input
    from kacobench.inputs.l2.formal_input_panel import phase_precision_context

    entries = payload["inputs"]
    constraint = scoring.parse_l12_quality_constraint(
        spec.get("l12_quality_constraint", "INT8")
    )
    raw_int8_relative_l2 = cap_relative_l2 = None
    if constraint == "INT8":
        quality_reference = payload.get("int8_quality_reference")
        if not isinstance(quality_reference, dict):
            raise ValueError("formal L2 proxy lacks its frozen INT8 quality reference")
        raw_int8_relative_l2 = float(
            quality_reference["public_self_check_raw_relative_l2"]
        )
        cap_relative_l2 = float(quality_reference["tukey_cap_relative_l2"])
        effective_relative_l2 = float(
            quality_reference["public_self_check_effective_relative_l2"]
        )
        expected_effective = scoring.effective_int8_relative_l2_limit(
            raw_int8_relative_l2
        )
        if cap_relative_l2 != scoring.INT8_RELATIVE_L2_CAP or not math.isclose(
            effective_relative_l2, expected_effective, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "formal L2 INT8 quality reference differs from the scoring policy"
            )
    else:
        effective_relative_l2 = constraint
    prep_budget = _prep_budget_for_spec(
        spec,
        override_s=getattr(args, "candidate_prep_timeout_s", None),
        disabled=getattr(args, "no_candidate_prep_timeout", False),
    )
    policy = timing.timing_for_level("l2")
    if args.n_warmup is not None:
        policy["n_warmup"] = args.n_warmup
    if args.n_repeat is not None:
        policy["n_repeat"] = args.n_repeat

    rows: list[dict[str, Any]] = []
    speedups: list[float] = []
    first_shape = first_ref_dtype = first_candidate_dtype = None
    for index, entry in enumerate(entries):
        source_spec = copy.deepcopy(spec)
        source_spec["reference_dtype"] = str(entry.get("reference_dtype", "bf16"))
        precision = {"autocast": entry["autocast"]}
        case_input = clone_case_input(entry["case_input"])
        candidate_input = clone_case_input(case_input)
        try:
            with (
                torch.inference_mode(),
                phase_precision_context(precision, args.device),
            ):
                reference = dispatch.torch_ref(source_spec, case_input)
            with prep_budget.guard(f"submission import (input {index})"):
                solution_class = _load_submission(submission)
            with prep_budget.guard(f"__init__() (input {index})"):
                solution = solution_class(
                    {"meta": source_spec, "case_input": candidate_input}
                )
            if not _satisfies_contract(solution, KacoSolution):
                raise TypeError("SOLUTION does not satisfy the KacoSolution protocol")
            with prep_budget.guard(f"first forward() (input {index})"):
                with (
                    torch.inference_mode(),
                    phase_precision_context(precision, args.device),
                ):
                    candidate = solution.forward(candidate_input)
            relative_l2 = scoring.relative_l2_error(reference, candidate)
            finite = bool(torch.isfinite(candidate).all().item())
        except CandidatePreparationTimeout as exc:  # noqa: F821 (bound in globals() at startup)
            return {
                "route": "formal_l2",
                "run_pass": False,
                "run_reason": f"candidate preparation timeout on input {index}: {exc}",
                "notes": [],
            }
        except Exception as exc:
            return {
                "route": "formal_l2",
                "run_pass": False,
                "run_reason": f"formal L2 proxy input {index} raised: {exc}",
                "notes": [],
            }
        if not finite:
            return {
                "route": "formal_l2",
                "run_pass": False,
                "run_reason": f"candidate output contains NaN or Inf on input {index}",
                "notes": [],
            }

        if _strict_quality_ablation():
            passed, strict_reason = scoring.strict_output_equivalence(
                reference, candidate
            )
        else:
            passed, strict_reason = relative_l2 <= effective_relative_l2, None
        row = {
            "input_index": index,
            "relative_l2": relative_l2,
            "quality_pass": passed,
            "effective_relative_l2_limit": effective_relative_l2,
            "strict_failure_reason": strict_reason,
        }
        if first_shape is None:
            first_shape = list(reference.shape)
            first_ref_dtype = str(reference.dtype)
            first_candidate_dtype = str(candidate.dtype)

        def baseline_call():
            with (
                torch.inference_mode(),
                phase_precision_context(precision, args.device),
            ):
                return dispatch.torch_ref(source_spec, case_input)

        def candidate_call():
            with (
                torch.inference_mode(),
                phase_precision_context(precision, args.device),
            ):
                return solution.forward(candidate_input)

        base_t = timing.time_callable(
            baseline_call,
            n_warmup=policy["n_warmup"],
            n_repeat=policy["n_repeat"],
            device=args.device,
        )
        cand_t = timing.time_callable(
            candidate_call,
            n_warmup=policy["n_warmup"],
            n_repeat=policy["n_repeat"],
            device=args.device,
        )
        base_ms, cand_ms = base_t["median_ms"], cand_t["median_ms"]
        speedup = (base_ms / cand_ms) if cand_ms else 0.0
        row.update(
            baseline_latency_ms=base_ms,
            candidate_latency_ms=cand_ms,
            speedup=speedup,
        )
        speedups.append(speedup)
        rows.append(row)

    worst_relative_l2 = max(row["relative_l2"] for row in rows)
    result = {
        "route": "formal_l2",
        "run_pass": True,
        "run_reason": None,
        "input_source": "materialized_proxy",
        "output_shape": first_shape,
        "output_dtype": first_ref_dtype,
        "candidate_dtype": first_candidate_dtype,
        "deviation": {
            "relative_l2": worst_relative_l2,
        },
        "proxy_quality_pass": all(row["quality_pass"] for row in rows),
        "proxy_failed_metrics": []
        if all(row["quality_pass"] for row in rows)
        else [
            "strict_output_equivalence" if _strict_quality_ablation() else "relative_l2"
        ],
        "quality_policy": (
            "strict_output_equivalence"
            if _strict_quality_ablation()
            else "capped_int8_relative_l2"
            if constraint == "INT8"
            else "fixed_relative_l2"
        ),
        "quality_constraint": constraint,
        "quality_limit_relative_l2": effective_relative_l2,
        "int8_quality_reference": None
        if constraint != "INT8"
        else {
            "public_self_check_raw_relative_l2": raw_int8_relative_l2,
            "tukey_cap_relative_l2": cap_relative_l2,
            "public_self_check_effective_relative_l2": effective_relative_l2,
        },
        "input_results": rows,
        "notes": [],
    }
    speedup = math.exp(
        sum(math.log(max(value, 1e-30)) for value in speedups) / len(speedups)
    )
    result["speed"] = {
        "baseline_latency_ms": sum(row["baseline_latency_ms"] for row in rows)
        / len(rows),
        "candidate_latency_ms": sum(row["candidate_latency_ms"] for row in rows)
        / len(rows),
        "speedup": speedup,
        "speedup_score": speedup,
    }
    return result


def _run_l12_path(
    spec: dict,
    workspace: Path,
    submission: Path,
    args,
    dispatch,
    scoring,
    timing,
    KacoSolution,
) -> dict:
    payload = _load_materialized_proxy_payload(workspace, device=args.device)
    if spec.get("artifact_kind") == "kaco_l1_case":
        if payload.get("protocol") != "formal_l1":
            raise SystemExit("error: formal L1 case requires a formal_l1 proxy input")
        return _run_formal_l1_path(
            spec, payload, submission, args, scoring, timing, KacoSolution
        )
    if payload.get("protocol") == "formal_l2":
        return _run_formal_l2_path(
            spec, payload, submission, args, dispatch, scoring, timing, KacoSolution
        )
    raise SystemExit("error: formal L2 case requires a formal_l2 proxy input")


# --------------------------------------------------------------------------- #
# L3 task_accuracy path — REAL WEIGHTS, REAL forward, REAL speed.              #
# Public quality fixtures are disjoint from the private grading panel.         #
# --------------------------------------------------------------------------- #
def _run_octo_task_accuracy_path(
    spec: dict,
    workspace: Path,
    submission: Path,
    args,
) -> dict:
    """Run R1 in its dedicated JAX environment on the public fixture panel."""

    from kacobench.evaluation.grade_common import (
        DEFAULT_CANDIDATE_TIMEOUT_FACTOR,
        prep_timeout_for_level,
    )
    from kacobench.evaluation.l3.octo_action_fidelity_external import (
        run_octo_submission,
    )

    # The handoff ships the Octo worker support beside this checker. Use that
    # answer-free copy as the child PYTHONPATH; the agent never needs access to
    # the maintainer repository.
    repo_root = workspace.resolve()
    # Same resolution as the other routes: CLI flag > per-level default.
    disabled = getattr(args, "no_candidate_prep_timeout", False)
    override_s = getattr(args, "candidate_prep_timeout_s", None)
    prep_s = None if disabled else prep_timeout_for_level("l3", override_s=override_s)
    try:
        report = run_octo_submission(
            spec,
            submission,
            repo_root=repo_root,
            self_check=True,
            prep_timeout_s=prep_s,
            self_check_timing=(max(1, args.n_warmup), max(1, args.n_repeat)),
        )
    except Exception as exc:
        return {
            "route": "octo_external",
            "device": args.device,
            "run_pass": False,
            "run_reason": f"Octo self-check failed: {type(exc).__name__}: {exc}",
            "accuracy": "UNAVAILABLE",
            "accuracy_note": "the dedicated Octo JAX worker did not complete",
            "notes": [
                "R1 uses .kaco/envs/octo and the disjoint 16-example fixture panel"
            ],
        }

    scored = report["result"]
    candidate_error = float(scored["relative_l2"])
    baseline_ms = float(report["baseline_inference_seconds"]) * 1000.0
    candidate_ms = float(report["candidate_inference_seconds"]) * 1000.0
    speedup = baseline_ms / candidate_ms if candidate_ms > 0 else 0.0
    quality_limit = _l3_relative_metric_error_limit(spec)
    quality_passed = candidate_error <= quality_limit
    latency_passed = candidate_ms <= baseline_ms * DEFAULT_CANDIDATE_TIMEOUT_FACTOR
    return {
        "route": "octo_external",
        "device": args.device,
        "run_pass": latency_passed,
        "run_reason": (
            None
            if latency_passed
            else f"candidate exceeded 3x the baseline: {candidate_ms:.3f} ms > "
            f"{baseline_ms * DEFAULT_CANDIDATE_TIMEOUT_FACTOR:.3f} ms"
        ),
        "output_shape": [16, 4, 4, 7],
        "output_dtype": "float32",
        "proxy_quality_pass": quality_passed,
        "accuracy": {
            "baseline_metric": 0.0,
            "candidate_metric": candidate_error,
            "relative_metric_error": candidate_error,
            "rmse": float(scored["rmse"]),
            "per_instruction_class_relative_l2": scored[
                "per_instruction_class_relative_l2"
            ],
            "proxy_note": (
                "disjoint 16-example Octo fixture; formal grade uses 64 different examples"
            ),
        },
        "accuracy_note": (
            f"Octo macro relative L2 must be at most {quality_limit:.1%}"
        ),
        "speed": {
            "baseline_latency_ms": baseline_ms,
            "candidate_latency_ms": candidate_ms,
            "speedup": speedup,
            "speedup_score": speedup,
        },
        "notes": [
            "R1 uses one public input for repeated timing; model load, construction, warmup, and panel quality are untimed"
        ],
    }


def _load_frozen_text_selfcheck(workspace: Path) -> dict[str, list[dict[str, Any]]]:
    """Load the public frozen-text fixture copied into the solver workspace."""

    root = workspace / "frozen_text_selfcheck"
    inputs_path = root / "inputs.jsonl"
    references_path = root / "references.jsonl"
    inputs = [
        json.loads(line)
        for line in inputs_path.read_text(encoding="utf-8").splitlines()
    ]
    references = [
        json.loads(line)
        for line in references_path.read_text(encoding="utf-8").splitlines()
    ]
    if not inputs or len(inputs) != len(references):
        raise ValueError(
            "frozen-text self-check inputs and references are empty or misaligned"
        )

    from kacobench.evaluation.l3.frozen_text_generation import (
        prompt_gsm8k,
        prompt_hotpotqa,
        prompt_ntrex,
    )
    from kacobench.evaluation.l3.official_ifeval import (
        REVISION as IFEVAL_REVISION,
        set_source_root as set_ifeval_source_root,
    )

    if any("instruction_id_list" in reference for reference in references):
        set_ifeval_source_root(root / "_sources" / f"ifeval_{IFEVAL_REVISION}")

    examples = []
    for source, reference in zip(inputs, references, strict=True):
        sample_id = source.get("sample_id")
        if sample_id != reference.get("sample_id"):
            raise ValueError("frozen-text self-check sample ids are misaligned")
        if "gold_answer" in reference:
            prompt = prompt_gsm8k(source)
            gold = reference["gold_answer"]
            metric = "gsm8k_normalized_exact_match"
        elif "answer" in reference:
            prompt = prompt_hotpotqa(source)
            gold = reference["answer"]
            metric = "hotpotqa_token_f1"
        elif "reference_text" in reference:
            prompt = prompt_ntrex(source)
            gold = reference["reference_text"]
            metric = "chrf++"
        else:
            prompt = source["prompt"]
            gold = {
                "prompt": prompt,
                "instruction_id_list": reference["instruction_id_list"],
                "kwargs": reference["kwargs"],
            }
            metric = "ifeval_prompt_level_strict_accuracy"
        examples.append(
            {
                "sample_id": sample_id,
                "prompt": prompt,
                "reference": gold,
                "metric": metric,
            }
        )
    return {"frozen_text_generation": examples}


def _tokenize_public_phase_prompts(examples, tokenizer, *, device: str):
    """Tokenize one public prompt per timing call, matching formal batch-1 timing."""

    rows = []
    for example in examples:
        encoded = tokenizer(example["prompt"], return_tensors="pt")
        rows.append(
            (
                encoded["input_ids"].to(device).contiguous(),
                encoded["attention_mask"].to(device).contiguous(),
            )
        )
    if not rows:
        raise ValueError("public phase timing fixture is empty")
    return rows


def _public_real_phase_input(
    source_input,
    phase: str,
    tokenized,
    index: int,
    *,
    target_module=None,
):
    """Build prefill/decode input from a real public prompt geometry."""

    from kacobench.evaluation.l3.transformer_phase_protocol import (
        as_decode_case_input,
        as_prefill_case_input,
    )

    input_ids, attention_mask = tokenized[int(index) % len(tokenized)]
    input_ids = input_ids.clone()
    attention_mask = attention_mask.clone()
    prepared = dict(source_input)
    prepared.update({"input_ids": input_ids, "attention_mask": attention_mask})
    prepared = (
        as_prefill_case_input(prepared)
        if phase == "prefill"
        else as_decode_case_input(prepared)
    )
    if target_module is not None:
        prepared["module"] = target_module
    return prepared


def _validate_public_joint_generation(
    output,
    case_input,
    *,
    require_full_budget: bool = False,
) -> None:
    """Validate the public joint-generation carrier without applying phase rules."""

    import torch

    prompt = case_input["input_ids"]
    if not isinstance(output, torch.Tensor) or output.dim() != 2:
        raise ValueError(
            "joint forward() must return generated token ids as a 2-D tensor"
        )
    if output.dtype not in (
        torch.int16,
        torch.int32,
        torch.int64,
        torch.long,
        torch.uint8,
    ):
        raise ValueError(f"joint generated ids must be integers, got {output.dtype}")
    if int(output.shape[0]) != int(prompt.shape[0]):
        raise ValueError(
            f"joint output batch {output.shape[0]} != prompt batch {prompt.shape[0]}"
        )
    prompt_len = int(prompt.shape[1])
    continuation = int(output.shape[1]) - prompt_len
    if continuation <= 0:
        raise ValueError("joint output contains no generated continuation")
    budget = int((case_input.get("gen_kwargs") or {}).get("max_new_tokens", 1))
    if continuation > budget:
        raise ValueError(
            f"joint continuation length {continuation} exceeds max_new_tokens {budget}"
        )
    if require_full_budget and continuation != budget:
        raise ValueError(
            f"joint continuation length {continuation} != forced timing budget {budget}"
        )
    if not torch.equal(output[:, :prompt_len].to(prompt.device), prompt):
        raise ValueError("joint output does not preserve the prompt token prefix")
    vocabulary = (case_input.get("model_config") or {}).get("vocab_size")
    if isinstance(vocabulary, int) and vocabulary > 0:
        if int(output.min()) < 0 or int(output.max()) >= vocabulary:
            raise ValueError(f"joint generated ids fall outside [0, {vocabulary})")


def _run_l3_process_pair(workspace, submission, args):
    """Run the existing self-check stages in fresh interpreters, sequentially."""
    import torch
    from kacobench.evaluation.compilation_cache import compilation_cache_env

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(submission),
        "--workspace",
        str(workspace),
        "--device",
        args.device,
        "--n-warmup",
        str(args.n_warmup),
        "--n-repeat",
        str(args.n_repeat),
        "--seed",
        str(args.seed),
    ]
    if args.candidate_prep_timeout_s is not None:
        command += ["--candidate-prep-timeout", str(args.candidate_prep_timeout_s)]
    if args.no_candidate_prep_timeout:
        command.append("--no-candidate-prep-timeout")
    with tempfile.TemporaryDirectory(prefix=".l3-selfcheck-", dir=workspace) as tmp:
        root = Path(tmp)
        baseline_path = root / "baseline.pt"
        lock_fd = globals().get(
            "_klk_fd"
        )  # injected by the agent runner, absent in dev runs
        worker_context = None
        if lock_fd is not None:
            # The worker legs inherit the locked descriptor; the injected lock preamble reads its
            # number from the worker's driver context instead of reopening the lock file.
            worker_context = root / "driver_context.json"
            worker_context.write_text(
                json.dumps({**_driver_context(), "selfcheck_lock_fd": int(lock_fd)}),
                encoding="utf-8",
            )
        for leg in ("baseline", "candidate"):
            output_path = root / f"{leg}.pt"
            env = {**os.environ, **compilation_cache_env(root / leg)}
            if worker_context is not None:
                env[DRIVER_CONTEXT_ENV] = str(worker_context)
            child_command = command + ["--l3-worker-output", str(output_path)]
            if leg == "candidate":
                child_command += ["--l3-baseline-state", str(baseline_path)]
            # Inherit the runner's process group: its cancellation kills both
            # the self-check and worker, including compiler descendants.
            child = subprocess.Popen(
                child_command,
                env=env,
                pass_fds=() if lock_fd is None else (lock_fd,),
            )
            try:
                returncode = child.wait()
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            if returncode != 0 or not output_path.is_file():
                return {
                    "route": "task_accuracy",
                    "run_pass": False,
                    "run_reason": f"L3 {leg} worker exited with code {returncode}",
                }
            result = torch.load(output_path, map_location="cpu", weights_only=True)
            if leg == "baseline" and "baseline_state" not in result:
                return result
        return result


def _run_task_accuracy_path(
    spec: dict,
    workspace: Path,
    submission: Path,
    args,
    dispatch,
    timing,
    KacoSolution,
    *,
    baseline_state=None,
) -> dict:
    import torch
    from kacobench.evaluation.l3 import l3_eval

    notes: list[str] = []
    result: dict[str, Any] = {
        "route": "task_accuracy",
        "device": args.device,
        "accuracy": "UNAVAILABLE",
        "accuracy_note": "task_accuracy needs the real checkpoint + datasets + GPU.",
    }
    eval_spec = l3_eval.l3_eval_spec_for(spec)
    from kacobench.evaluation.scoring import metric_higher_is_better

    # One-sided quality gate: read the declared metric direction up front (raises if undeclared).
    higher_is_better = metric_higher_is_better(spec)
    phase = str((spec.get("parameters") or {}).get("phase", "generate"))
    phase_case = (spec.get("parameters") or {}).get(
        "phase_protocol"
    ) == "transformer_prefill_decode_v1" and phase in {"prefill", "decode"}
    joint_case = (spec.get("parameters") or {}).get(
        "phase_protocol"
    ) == "autoregressive_joint_v1" and phase == "joint"
    model_family = str(
        (
            ((spec.get("parameters") or {}).get("model_config") or {}).get(
                "model_family", ""
            )
        )
    ).lower()
    granite_joint_case = joint_case and model_family == "granite"
    public_phase_timing = phase_case and bool(spec.get("public_quality"))
    sst2_case = eval_spec.name == "frozen_likelihood" and phase == "label_loglikelihood"
    frozen_text_fixture = (
        eval_spec.name == "frozen_text_generation"
        and (workspace / "frozen_text_selfcheck").is_dir()
    )
    frozen_text_proxy_examples = None
    frozen_text_proxy_helper = None
    frozen_text_phase_tokens = None
    sst2_tokenizer = None
    sst2_inputs_base = None
    timed_text_quality = None
    longvila_proxy_examples = None
    longvila_helper = None
    segmentation_proxy_examples = None
    segmentation_inputs_base = None
    yolox_proxy_examples = None
    yolox_inputs_base = None
    t = timing.timing_for_level(str(spec.get("level", "")))
    if args.n_warmup is not None:
        t["n_warmup"] = args.n_warmup
    if args.n_repeat is not None:
        t["n_repeat"] = args.n_repeat

    def phase_input_for(source_input, index, *, target_module=None):
        # One public prompt for all warmups/repeats, but a fresh decode cache per call.
        index = 0
        if frozen_text_phase_tokens is not None:
            return _public_real_phase_input(
                source_input,
                phase,
                frozen_text_phase_tokens,
                index,
                target_module=target_module,
            )
        from kacobench.evaluation.l3.transformer_phase_protocol import (
            public_phase_self_check_input,
        )

        return public_phase_self_check_input(
            source_input,
            phase,
            index,
            target_module=target_module,
            geometry_index=index,
        )

    def granite_joint_input_for(source_input, index, *, target_module=None):
        from kacobench.evaluation.l3.transformer_phase_protocol import (
            public_phase_self_check_input,
        )

        prepared = public_phase_self_check_input(
            source_input,
            "joint",
            index,
            target_module=target_module,
        )
        generation = dict(source_input.get("gen_kwargs") or {})
        budget = int(generation.get("max_new_tokens", 1))
        generation["min_new_tokens"] = budget
        prepared["gen_kwargs"] = generation
        return prepared

    # Each worker loads its own checkpoint and prepares the same public inputs.
    try:
        baseline_case_input = dispatch.build_input(
            spec, str(workspace), device=args.device
        )
    except Exception as exc:
        result.update(
            run_pass=None,
            degraded=True,
            run_reason=f"real checkpoint load failed: {type(exc).__name__}: {exc}",
            notes=[
                "L3 self-check needs a GPU, the prepared checkpoint and its dependencies "
                "(no GPU / no network / OOM / missing dep / uncached checkpoint)."
            ],
        )
        return result
    try:
        baseline_fn = (
            eval_spec.make_baseline_fn(case_input=baseline_case_input, ref_dtype=None)
            if baseline_state is None
            else None
        )
    except Exception as exc:
        result.update(
            run_pass=None,
            degraded=True,
            run_reason=f"could not build reference baseline: {type(exc).__name__}: {exc}",
            notes=[],
        )
        return result

    if frozen_text_fixture:
        try:
            from kacobench.evaluation.checkpoint import ModelRecipe

            frozen_text_proxy_examples = _load_frozen_text_selfcheck(workspace)
            frozen_text_proxy_helper = eval_spec.load_helper(
                ModelRecipe.from_mapping(spec.get("model_recipe") or {})
            )
            if phase_case:
                frozen_text_phase_tokens = _tokenize_public_phase_prompts(
                    frozen_text_proxy_examples["frozen_text_generation"],
                    frozen_text_proxy_helper,
                    device=args.device,
                )
        except Exception as exc:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason=f"could not prepare public frozen-text self-check inputs: {exc}",
                notes=["run make l3-cache, then rebuild the solver workspace"],
            )
            return result

    proxy = spec.get("proxy_recipe") or {}
    proxy_recipes = proxy.get("dataset_recipe") or []
    proxy_examples = None
    proxy_normalization = None
    proxy_helper = None
    public_timing_tensors = None
    public_text_timing = (
        eval_spec.name in {"lm", "ssm", "protein_dms"}
        or (eval_spec.name == "frozen_likelihood" and not sst2_case)
        or joint_case
        or public_phase_timing
    )
    if public_text_timing:
        from kacobench.evaluation.checkpoint import ModelRecipe
        from kacobench.inputs.l3.public_panel import load_panel
        from kacobench.evaluation.l3.timing_inputs import (
            prepare_public_text_timing_inputs,
        )

        if spec.get("public_quality"):
            panel = load_panel(workspace)
            proxy_examples = panel["by_task"]
            proxy_normalization = panel["normalization"]
        elif frozen_text_fixture:
            proxy_examples = frozen_text_proxy_examples
            proxy_normalization = {
                "frozen_text_generation": proxy_examples["frozen_text_generation"][0][
                    "metric"
                ],
            }
        else:
            from kacobench.inputs.l3.datasets import DatasetRecipe, load_examples

            proxy_examples, proxy_normalization = {}, {}
            for rec in proxy_recipes:
                recipe = DatasetRecipe.from_mapping(rec)
                proxy_examples[recipe.task] = load_examples(
                    recipe,
                    max_examples=rec.get("max_examples", proxy.get("max_examples")),
                )
                proxy_normalization[recipe.task] = rec.get("normalization", "acc_norm")
        proxy_helper = frozen_text_proxy_helper or eval_spec.load_helper(
            ModelRecipe.from_mapping(spec["model_recipe"]),
            allow_download=False,
        )
        public_timing_tensors = prepare_public_text_timing_inputs(
            proxy_examples,
            proxy_helper,
            baseline_case_input,
            family=eval_spec.name,
            device=args.device,
        )[:1]
        result["public_timing_input_shapes"] = [
            {key: list(value.shape) for key, value in tensors.items()}
            for tensors in public_timing_tensors
        ]
        if public_phase_timing:
            frozen_text_phase_tokens = [
                (row["input_ids"], row["attention_mask"])
                for row in public_timing_tensors
            ]
            # Phase timing must still use the prefill/decode adapter, not raw prompts.
            public_timing_tensors = None

    public_fixture_timing = eval_spec.name in {
        "seq2seq_asr",
        "frozen_speech_to_speech_generate",
        "frozen_audio_mc_generate",
        "frozen_multimodal_caption",
        "frozen_image_knn",
        "frozen_pathology_knn",
        "frozen_sequence_knn",
        "crossencoder_rerank",
        "graph_property_regression",
        "frozen_diffusion_generate",
    }
    if public_fixture_timing or sst2_case:
        from kacobench.evaluation.checkpoint import ModelRecipe
        from kacobench.inputs.l3.public_panel import load_panel
        from kacobench.evaluation.l3.timing_inputs import (
            prepare_public_fixture_timing_inputs,
        )

        panel = load_panel(workspace)
        proxy_examples, proxy_normalization = panel["by_task"], panel["normalization"]
        proxy_helper = eval_spec.load_helper(
            ModelRecipe.from_mapping(spec["model_recipe"]),
            allow_download=False,
        )
        if sst2_case:
            from kacobench.evaluation.l3.frozen_likelihood import (
                prepare_sst2_public_self_check_inputs,
            )

            sst2_tokenizer = proxy_helper
            sst2_examples = [row for rows in proxy_examples.values() for row in rows]
            sst2_inputs_base = prepare_sst2_public_self_check_inputs(
                baseline_case_input,
                sst2_tokenizer,
                sst2_examples,
                device=args.device,
            )
        else:
            public_timing_tensors = prepare_public_fixture_timing_inputs(
                panel,
                proxy_helper,
                baseline_case_input,
                device=args.device,
            )[:1]
            result["public_timing_input_shapes"] = [
                {key: list(value.shape) for key, value in tensors.items()}
                for tensors in public_timing_tensors
            ]

    def public_timing_input(source, index):
        prepared = {
            **source,
            **{key: value.clone() for key, value in public_timing_tensors[0].items()},
        }
        if granite_joint_case:
            generation = dict(source["gen_kwargs"])
            generation["min_new_tokens"] = generation["max_new_tokens"]
            prepared["gen_kwargs"] = generation
        return prepared

    timed_baseline_input = (
        public_timing_input(baseline_case_input, 0)
        if public_timing_tensors is not None
        else baseline_case_input
    )
    timed_text_inputs_base = None
    if eval_spec.name == "frozen_segmentation":
        from kacobench.evaluation.l3.frozen_segmentation_formal import (
            load_public_frozen_segmentation_self_check_examples,
            public_frozen_segmentation_self_check_inputs,
        )

        segmentation_proxy_examples = (
            load_public_frozen_segmentation_self_check_examples(
                workspace / "internimage_selfcheck"
            )
        )
        segmentation_inputs_base = public_frozen_segmentation_self_check_inputs(
            baseline_case_input,
            [row for rows in segmentation_proxy_examples.values() for row in rows],
            device=args.device,
        )
        timed_baseline_input = segmentation_inputs_base[0]
    if eval_spec.name == "frozen_yolox":
        from kacobench.evaluation.l3.frozen_yolox_formal import (
            TASK as YOLOX_TASK,
            load_public_yolox_self_check_examples,
            yolox_input_tensors,
        )

        yolox_proxy_examples = load_public_yolox_self_check_examples(
            workspace / "yolox_selfcheck"
        )
        yolox_inputs_base = []
        for example in yolox_proxy_examples[YOLOX_TASK]:
            current = dict(baseline_case_input)
            current.update(yolox_input_tensors(example, device=args.device))
            yolox_inputs_base.append(current)
        timed_baseline_input = yolox_inputs_base[0]
    if eval_spec.name == "frozen_multimodal_generate":
        try:
            from kacobench.evaluation.l3.deepseek_ocrbench_formal import (
                prepare_deepseek_ocrbench_self_check_inputs,
            )

            timed_text_inputs_base = prepare_deepseek_ocrbench_self_check_inputs(
                spec, workspace, baseline_case_input, device=args.device
            )
            from kacobench.evaluation.l3.deepseek_ocrbench_formal import (
                DeepSeekVLPublicSelfCheckVerifier,
                load_deepseek_ocrbench_helper,
                load_deepseek_ocrbench_self_check_examples,
            )
            from kacobench.evaluation.checkpoint import ModelRecipe

            timed_text_quality = DeepSeekVLPublicSelfCheckVerifier(
                examples=load_deepseek_ocrbench_self_check_examples(workspace),
                helper=load_deepseek_ocrbench_helper(
                    ModelRecipe.from_mapping(spec.get("model_recipe") or {}),
                    allow_download=False,
                ),
                max_relative_drop=_l3_relative_metric_error_limit(spec),
            )
            timed_baseline_input = timed_text_inputs_base[0]
        except Exception as exc:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason=f"could not prepare public OCR self-check inputs: {exc}",
                notes=["run make l3-cache, then rebuild the solver workspace"],
            )
            return result
    if eval_spec.name == "frozen_document_generate":
        try:
            from kacobench.evaluation.l3.deepseek_document_formal import (
                DeepSeekDocumentPublicSelfCheckVerifier,
                prepare_deepseek_document_self_check_inputs,
            )

            document_examples, timed_text_inputs_base = (
                prepare_deepseek_document_self_check_inputs(
                    workspace,
                    baseline_case_input,
                    device=args.device,
                )
            )
            timed_text_quality = DeepSeekDocumentPublicSelfCheckVerifier(
                examples=document_examples,
                max_relative_drop=_l3_relative_metric_error_limit(spec),
            )
            timed_baseline_input = timed_text_inputs_base[0]
        except Exception as exc:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason=f"could not prepare public document OCR self-check inputs: {exc}",
                notes=["run make l3-cache, then rebuild the solver workspace"],
            )
            return result
    if eval_spec.name == "frozen_video_generate":
        try:
            from kacobench.evaluation.checkpoint import ModelRecipe
            from kacobench.evaluation.l3.longvila_video_formal import (
                LongVILAPublicSelfCheckVerifier,
                load_longvila_video_helper,
                load_longvila_video_self_check_examples,
                prepare_longvila_video_self_check_inputs,
            )

            longvila_helper = load_longvila_video_helper(
                ModelRecipe.from_mapping(spec.get("model_recipe") or {}),
                allow_download=False,
            )
            longvila_proxy_examples = load_longvila_video_self_check_examples(
                workspace,
                longvila_helper,
            )
            timed_text_inputs_base = prepare_longvila_video_self_check_inputs(
                longvila_proxy_examples,
                longvila_helper,
                baseline_case_input,
                device=args.device,
            )
            timed_text_quality = LongVILAPublicSelfCheckVerifier(
                examples=longvila_proxy_examples,
                helper=longvila_helper,
                max_relative_drop=_l3_relative_metric_error_limit(spec),
            )
            timed_baseline_input = timed_text_inputs_base[0]
        except Exception as exc:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason=f"could not prepare public LongVILA self-check inputs: {exc}",
                notes=["run make l3-cache, then rebuild the solver workspace"],
            )
            return result
    if eval_spec.name in {"lambada_generation", "frozen_text_generation"}:
        if public_phase_timing:
            timed_baseline_input = phase_input_for(baseline_case_input, 0)
        elif phase == "prefill":
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                as_prefill_case_input,
            )

            timed_baseline_input = as_prefill_case_input(baseline_case_input)
        elif phase == "decode":
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                as_decode_case_input,
            )

            timed_baseline_input = as_decode_case_input(baseline_case_input)
    if sst2_inputs_base is not None:
        timed_baseline_input = sst2_inputs_base[0]
    quality_baseline_fn = None
    if baseline_state is None:
        mattergen_reference = None
        weather_target = None
        weather_variance = None
        weather_base_score = None
        try:
            timed_baseline_fn = l3_eval.compiled_timing_baseline_fn(
                baseline_fn, timed_baseline_input, device=args.device
            )
            y_ref = timed_baseline_fn(timed_baseline_input)
            if sst2_inputs_base is not None or phase_case:
                from kacobench.evaluation.l3.transformer_phase_protocol import (
                    phase_output_logits,
                )

                y_ref = phase_output_logits(y_ref)
            if eval_spec.name == "mattergen_denoiser":
                from kacobench.evaluation.l3.mattergen_denoiser import (
                    select_output_tensors,
                )

                mattergen_reference = {
                    name: value.detach().cpu()
                    for name, value in select_output_tensors(
                        y_ref,
                        timed_baseline_input,
                    ).items()
                }
                reference_shape = {
                    name: list(value.shape)
                    for name, value in mattergen_reference.items()
                }
            else:
                reference_shape = tuple(y_ref.shape)
                if yolox_inputs_base is not None:
                    from kacobench.evaluation.l3.frozen_yolox_formal import (
                        validate_frozen_yolox_output,
                    )

                    validate_frozen_yolox_output(y_ref)
                if sst2_inputs_base is not None:
                    from kacobench.evaluation.l3.frozen_likelihood import (
                        validate_sst2_label_logits,
                    )

                    validate_sst2_label_logits(
                        y_ref,
                        int(timed_baseline_input["input_ids"].shape[1]),
                        len(sst2_tokenizer),
                    )
                if eval_spec.name == "frozen_weather_rollout":
                    from kacobench.evaluation.l3.prithvi_wxc_formal import (
                        load_public_weather_self_check,
                        score_weather_forecasts,
                    )

                    _inputs, weather_target, weather_variance = (
                        load_public_weather_self_check(workspace, device="cpu")
                    )
                    weather_base_score = float(
                        score_weather_forecasts(
                            [y_ref],
                            [weather_target],
                            weather_variance,
                        )["score"]
                    )
        except Exception as exc:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason=f"real baseline forward raised: {exc}",
                notes=[],
            )
            return result

        quality_baseline_fn = timed_baseline_fn
        if sst2_inputs_base is not None:
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                phase_output_logits,
            )

            raw_timed_baseline_fn = timed_baseline_fn
            timed_baseline_fn = lambda ci: phase_output_logits(
                raw_timed_baseline_fn(ci)
            )
        try:
            if public_timing_tensors is not None:
                base_t = timing.time_varying_input(
                    timed_baseline_fn,
                    lambda index: public_timing_input(baseline_case_input, index),
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=args.device,
                    capture_samples=True,
                    on_result=(
                        lambda index, output: _validate_public_joint_generation(
                            output,
                            public_timing_input(baseline_case_input, index),
                            require_full_budget=True,
                        )
                    )
                    if granite_joint_case
                    else None,
                )
            elif timed_text_inputs_base is not None:
                base_t = timing.time_varying_input(
                    timed_baseline_fn,
                    lambda index: timed_text_inputs_base[0],
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=args.device,
                    capture_samples=True,
                )
            elif sst2_inputs_base is not None:
                from kacobench.evaluation.l3.frozen_likelihood import (
                    validate_sst2_label_logits,
                )

                for current in sst2_inputs_base:
                    validate_sst2_label_logits(
                        timed_baseline_fn(current),
                        int(current["input_ids"].shape[1]),
                        len(sst2_tokenizer),
                    )
                base_t = timing.time_varying_input(
                    timed_baseline_fn,
                    lambda index: sst2_inputs_base[0],
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=args.device,
                    on_result=lambda index, output: validate_sst2_label_logits(
                        output,
                        int(sst2_inputs_base[0]["input_ids"].shape[1]),
                        len(sst2_tokenizer),
                    ),
                    capture_samples=True,
                )
            elif segmentation_inputs_base is not None:
                from kacobench.evaluation.l3.frozen_segmentation_formal import (
                    validate_frozen_segmentation_output,
                )

                for current in segmentation_inputs_base:
                    validate_frozen_segmentation_output(
                        timed_baseline_fn(current),
                        current,
                    )
                base_t = timing.time_varying_input(
                    timed_baseline_fn,
                    lambda index: segmentation_inputs_base[0],
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=args.device,
                    on_result=lambda index, output: validate_frozen_segmentation_output(
                        output,
                        segmentation_inputs_base[0],
                    ),
                    capture_samples=True,
                )
            elif yolox_inputs_base is not None:
                from kacobench.evaluation.l3.frozen_yolox_formal import (
                    validate_frozen_yolox_output,
                )

                base_t = timing.time_varying_input(
                    timed_baseline_fn,
                    lambda index: yolox_inputs_base[0],
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=args.device,
                    on_result=lambda _index, output: validate_frozen_yolox_output(
                        output
                    ),
                    capture_samples=True,
                )
            elif phase_case:
                from kacobench.evaluation.l3.transformer_phase_protocol import (
                    phase_output_logits,
                )

                timed_phase_baseline = lambda ci: phase_output_logits(
                    timed_baseline_fn(ci)
                )
                base_t = timing.time_varying_input(
                    timed_phase_baseline,
                    lambda index: phase_input_for(baseline_case_input, index),
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=args.device,
                    capture_samples=True,
                )
            else:
                base_t = timing.time_callable(
                    lambda: timed_baseline_fn(timed_baseline_input),
                    n_warmup=t["n_warmup"],
                    n_repeat=t["n_repeat"],
                    device=args.device,
                    capture_samples=True,
                )
        except Exception as exc:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason=f"real baseline timing raised: {exc}",
                notes=[],
            )
            return result
        if timed_text_inputs_base is not None:
            try:
                # Three public quality samples, independent of warmup/repeat counts.
                for index, current in enumerate(timed_text_inputs_base[:3]):
                    timed_text_quality.stash_baseline(index, timed_baseline_fn(current))
            except Exception as exc:
                result.update(
                    run_pass=False,
                    proxy_quality_pass=False,
                    run_reason=f"public text quality baseline failed: {type(exc).__name__}: {exc}",
                )
                return result
        base_ms = base_t["median_ms"]
        from kacobench.evaluation.grade_common import DEFAULT_CANDIDATE_TIMEOUT_FACTOR

        baseline_samples = base_t.get("samples_ms")
        if not isinstance(baseline_samples, list) or not baseline_samples:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason="real baseline timing did not retain per-repeat samples",
                notes=[
                    "L3 self-check requires the same-index candidate timeout schedule"
                ],
            )
            return result
        candidate_timeout_ms = [
            float(sample) * DEFAULT_CANDIDATE_TIMEOUT_FACTOR
            for sample in baseline_samples
        ]
        baseline_compile_fallback = timed_baseline_input.get(
            "_timing_baseline_compile_fallback"
        )

    else:
        base_ms = baseline_state["base_ms"]
        candidate_timeout_ms = baseline_state["candidate_timeout_ms"]
        reference_shape = baseline_state["reference_shape"]
        mattergen_reference = baseline_state["mattergen_reference"]
        weather_target = baseline_state["weather_target"]
        weather_variance = baseline_state["weather_variance"]
        weather_base_score = baseline_state["weather_base_score"]
        baseline_compile_fallback = baseline_state["baseline_compile_fallback"]
        if timed_text_quality is not None:
            timed_text_quality._baseline.update(baseline_state["timed_text_baseline"])

    # Both workers load the public panel/helper; only the baseline worker
    # evaluates the reference. The candidate consumes its recorded scalar score.
    proxy_base_acc = (
        None if baseline_state is None else baseline_state["proxy_base_acc"]
    )
    proxy_error = None if baseline_state is None else baseline_state["proxy_error"]
    proxy_source = None
    if spec.get("public_quality"):
        from kacobench.inputs.l3.public_panel import load_panel
        from kacobench.evaluation.checkpoint import ModelRecipe

        proxy_source = spec["public_quality"]["source"]
        try:
            if proxy_examples is None:
                panel = load_panel(workspace)
                proxy_examples = panel["by_task"]
                proxy_normalization = panel["normalization"]
                proxy_helper = eval_spec.load_helper(
                    ModelRecipe.from_mapping(spec["model_recipe"]),
                    allow_download=False,
                )
            if phase_case and baseline_state is None:
                quality_reference_input = dispatch.build_input(
                    spec, str(workspace), device=args.device
                )
                quality_baseline_fn = l3_eval.compiled_quality_baseline_fn(
                    baseline_fn,
                    baseline_case_input,
                    device=args.device,
                    reference_module=quality_reference_input["module"],
                )
                quality_reference_input = None
            with torch.no_grad() if frozen_text_fixture else torch.inference_mode():
                if baseline_state is None:
                    proxy_base_acc, _ = eval_spec.eval_accuracy(
                        quality_baseline_fn,
                        proxy_examples,
                        helper=proxy_helper,
                        normalization_by_task=proxy_normalization,
                        case_input=baseline_case_input,
                        device=args.device,
                    )
        except Exception as exc:
            result.update(
                run_pass=False,
                proxy_quality_pass=False,
                run_reason=f"public quality baseline failed: {type(exc).__name__}: {exc}",
            )
            return result
    elif frozen_text_fixture:
        metric = frozen_text_proxy_examples["frozen_text_generation"][0]["metric"]
        proxy_source = {
            "chrf++": "FLORES-200 public translation fixture",
            "gsm8k_normalized_exact_match": "GSM8K public train-split fixture",
            "hotpotqa_token_f1": "HotpotQA public train-split fixture",
            "ifeval_prompt_level_strict_accuracy": "synthetic public IFEval checker fixture",
        }.get(metric, "public frozen-text fixture")
        try:
            proxy_examples = frozen_text_proxy_examples
            proxy_normalization = {"frozen_text_generation": metric}
            proxy_helper = frozen_text_proxy_helper
            if phase_case and baseline_state is None:
                quality_reference_input = dispatch.build_input(
                    spec, str(workspace), device=args.device
                )
                quality_baseline_fn = l3_eval.compiled_quality_baseline_fn(
                    baseline_fn,
                    baseline_case_input,
                    device=args.device,
                    reference_module=quality_reference_input["module"],
                )
                quality_reference_input = None
            with torch.no_grad():
                if baseline_state is None:
                    proxy_base_acc, _ = eval_spec.eval_accuracy(
                        quality_baseline_fn,
                        proxy_examples,
                        helper=proxy_helper,
                        normalization_by_task=proxy_normalization,
                        case_input=baseline_case_input,
                        device=args.device,
                    )
        except Exception as exc:
            proxy_error = exc
    elif segmentation_proxy_examples is not None:
        from kacobench.evaluation.l3.frozen_segmentation_formal import (
            InternImageADE20KProcessor,
        )

        proxy_source = "ADE20K train public segmentation fixture"
        try:
            proxy_examples = segmentation_proxy_examples
            proxy_normalization = {}
            proxy_helper = InternImageADE20KProcessor()
            if baseline_state is None:
                proxy_base_acc, _ = eval_spec.eval_accuracy(
                    quality_baseline_fn,
                    proxy_examples,
                    helper=proxy_helper,
                    normalization_by_task=proxy_normalization,
                    case_input=baseline_case_input,
                    device=args.device,
                )
        except Exception as exc:
            proxy_error = exc
    elif yolox_proxy_examples is not None:
        proxy_source = "COCO train2017 public detection fixture"
        try:
            proxy_examples = yolox_proxy_examples
            proxy_normalization = {}
            if baseline_state is None:
                proxy_base_acc, _ = eval_spec.eval_accuracy(
                    quality_baseline_fn,
                    proxy_examples,
                    helper=None,
                    normalization_by_task=proxy_normalization,
                    case_input=baseline_case_input,
                    device=args.device,
                )
        except Exception as exc:
            proxy_error = exc
    elif proxy_recipes:
        proxy_source = "train-split proxy"
        try:
            from kacobench.inputs.l3.datasets import DatasetRecipe, load_examples
            from kacobench.evaluation.checkpoint import ModelRecipe

            if proxy_examples is None:
                proxy_examples = {}
                proxy_normalization = {}
                for rec in proxy_recipes:
                    dr = DatasetRecipe.from_mapping(rec)
                    proxy_examples[dr.task] = load_examples(
                        dr,
                        max_examples=rec.get("max_examples", proxy.get("max_examples")),
                    )
                    proxy_normalization[dr.task] = rec.get("normalization", "acc_norm")
                proxy_helper = eval_spec.load_helper(
                    ModelRecipe.from_mapping(spec.get("model_recipe") or {})
                )
            if baseline_state is None:
                proxy_base_acc, _ = eval_spec.eval_accuracy(
                    quality_baseline_fn,
                    proxy_examples,
                    helper=proxy_helper,
                    normalization_by_task=proxy_normalization,
                    case_input=baseline_case_input,
                    device=args.device,
                )
        except Exception as exc:
            proxy_error = exc

    if baseline_state is None:
        result["baseline_state"] = {
            "base_ms": base_ms,
            "candidate_timeout_ms": candidate_timeout_ms,
            "reference_shape": reference_shape,
            "mattergen_reference": mattergen_reference,
            "weather_target": weather_target.detach().cpu()
            if weather_target is not None
            else None,
            "weather_variance": weather_variance.detach().cpu()
            if weather_variance is not None
            else None,
            "weather_base_score": weather_base_score,
            "baseline_compile_fallback": baseline_compile_fallback,
            "proxy_base_acc": float(proxy_base_acc)
            if proxy_base_acc is not None
            else None,
            "proxy_error": str(proxy_error) if proxy_error is not None else None,
            "timed_text_baseline": dict(timed_text_quality._baseline)
            if timed_text_quality
            else {},
        }
        return result

    # This worker has never executed/compiled the measured baseline. Its freshly
    # loaded checkpoint belongs only to the candidate from here onward.
    case_input = baseline_case_input
    baseline_case_input = baseline_fn = timed_baseline_input = None
    timed_text_inputs_base = sst2_inputs_base = None
    segmentation_inputs_base = yolox_inputs_base = None

    # The constructor sees the same real public input as the first forward,
    # rather than the builder's synthetic checkpoint-loading prototype.
    if public_fixture_timing:
        case_input = public_timing_input(case_input, 0)
    elif sst2_case:
        case_input = prepare_sst2_public_self_check_inputs(
            case_input,
            sst2_tokenizer,
            sst2_examples,
            device=args.device,
        )[0]
    elif segmentation_proxy_examples is not None:
        case_input = public_frozen_segmentation_self_check_inputs(
            case_input,
            [row for rows in segmentation_proxy_examples.values() for row in rows],
            device=args.device,
        )[0]

    prep_budget = _prep_budget_for_spec(
        spec,
        override_s=getattr(args, "candidate_prep_timeout_s", None),
        disabled=getattr(args, "no_candidate_prep_timeout", False),
    )
    try:
        with prep_budget.guard("submission import"):
            solution_class = _load_submission(submission)
        with prep_budget.guard("__init__()"):
            solution = solution_class({"meta": spec, "case_input": case_input})
    except CandidatePreparationTimeout as exc:  # noqa: F821 (bound in globals() at startup)
        result.update(
            run_pass=False,
            run_reason=f"preparation timeout on import: {exc}",
            notes=notes,
        )
        return result
    except Exception as exc:
        result.update(
            run_pass=False,
            run_reason=f"import/SOLUTION error: {exc}",
            notes=notes,
        )
        return result
    if not _satisfies_contract(solution, KacoSolution):
        result.update(
            run_pass=False,
            run_reason="SOLUTION does not satisfy the KacoSolution protocol",
            notes=notes,
        )
        return result
    # Split prefill/decode quality composes the candidate phase with a fresh pristine complement.
    phase_reference_case_input = None
    if phase_case:
        try:
            phase_reference_case_input = dispatch.build_input(
                spec, str(workspace), device=args.device
            )
            for key in ("input_ids", "attention_mask"):
                if case_input.get(key) is not None:
                    phase_reference_case_input[key] = case_input[key]
        except Exception as exc:
            result.update(
                run_pass=None,
                degraded=True,
                run_reason=f"could not load pristine phase-complement module: "
                f"{type(exc).__name__}: {exc}",
                notes=[
                    "split prefill/decode self-check requires an independent complement module"
                ],
            )
            return result

    timed_case_input = (
        public_timing_input(case_input, 0)
        if public_timing_tensors is not None
        else case_input
    )
    timed_text_inputs_cand = None
    sst2_inputs_cand = None
    segmentation_inputs_cand = None
    yolox_inputs_cand = None
    if eval_spec.name == "frozen_segmentation":
        from kacobench.evaluation.l3.frozen_segmentation_formal import (
            public_frozen_segmentation_self_check_inputs,
        )

        segmentation_inputs_cand = public_frozen_segmentation_self_check_inputs(
            case_input,
            [row for rows in segmentation_proxy_examples.values() for row in rows],
            device=args.device,
        )
        timed_case_input = segmentation_inputs_cand[0]
    if yolox_proxy_examples is not None:
        from kacobench.evaluation.l3.frozen_yolox_formal import (
            TASK as YOLOX_TASK,
            yolox_input_tensors,
        )

        yolox_inputs_cand = []
        for example in yolox_proxy_examples[YOLOX_TASK]:
            prepared = dict(case_input)
            prepared.update(yolox_input_tensors(example, device=args.device))
            yolox_inputs_cand.append(prepared)
        timed_case_input = yolox_inputs_cand[0]
    if eval_spec.name == "frozen_multimodal_generate":
        try:
            from kacobench.evaluation.l3.deepseek_ocrbench_formal import (
                prepare_deepseek_ocrbench_self_check_inputs,
            )

            timed_text_inputs_cand = prepare_deepseek_ocrbench_self_check_inputs(
                spec, workspace, case_input, device=args.device
            )
            timed_case_input = timed_text_inputs_cand[0]
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"could not prepare candidate OCR self-check inputs: {exc}",
                notes=notes,
            )
            return result
    if eval_spec.name == "frozen_document_generate":
        try:
            from kacobench.evaluation.l3.deepseek_document_formal import (
                prepare_deepseek_document_self_check_inputs,
            )

            _document_examples, timed_text_inputs_cand = (
                prepare_deepseek_document_self_check_inputs(
                    workspace,
                    case_input,
                    device=args.device,
                )
            )
            timed_case_input = timed_text_inputs_cand[0]
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"could not prepare candidate document OCR self-check inputs: {exc}",
                notes=notes,
            )
            return result
    if longvila_proxy_examples is not None:
        try:
            from kacobench.evaluation.l3.longvila_video_formal import (
                prepare_longvila_video_self_check_inputs,
            )

            timed_text_inputs_cand = prepare_longvila_video_self_check_inputs(
                longvila_proxy_examples,
                longvila_helper,
                case_input,
                device=args.device,
            )
            timed_case_input = timed_text_inputs_cand[0]
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"could not prepare candidate LongVILA self-check inputs: {exc}",
                notes=notes,
            )
            return result
    if sst2_tokenizer is not None:
        try:
            from kacobench.evaluation.l3.frozen_likelihood import (
                prepare_sst2_public_self_check_inputs,
            )

            sst2_inputs_cand = prepare_sst2_public_self_check_inputs(
                case_input,
                sst2_tokenizer,
                sst2_examples,
                device=args.device,
            )
            timed_case_input = sst2_inputs_cand[0]
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"could not prepare candidate SST-2 self-check inputs: {exc}",
                notes=notes,
            )
            return result
    if eval_spec.name in {"lambada_generation", "frozen_text_generation"}:
        if public_phase_timing:
            timed_case_input = phase_input_for(
                phase_reference_case_input if phase == "decode" else case_input,
                0,
                target_module=case_input["module"],
            )
        elif phase == "prefill":
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                as_prefill_case_input,
            )

            timed_case_input = as_prefill_case_input(case_input)
        elif phase == "decode":
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                as_decode_case_input,
            )

            timed_case_input = as_decode_case_input(phase_reference_case_input)
            timed_case_input["module"] = case_input["module"]
    try:
        with prep_budget.guard("first forward() (may trigger lazy compile)"):
            y_cand_raw = solution.forward(timed_case_input)
    except CandidatePreparationTimeout as exc:  # noqa: F821 (bound in globals() at startup)
        result.update(
            run_pass=False,
            run_reason=f"first forward() preparation timeout: {exc}",
            notes=notes,
        )
        return result
    except Exception as exc:
        result.update(
            run_pass=False, run_reason=f"forward() raised: {exc}", notes=notes
        )
        return result

    y_cand = y_cand_raw

    if phase_case:
        try:
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                candidate_phase_output,
                hybrid_candidate_greedy_generate,
            )

            expected_sequence = (
                int(timed_case_input["input_ids"].shape[1]) if phase == "prefill" else 1
            )
            checked = candidate_phase_output(
                y_cand_raw,
                case_input["module"],
                batch=int(timed_case_input["input_ids"].shape[0]),
                sequence=expected_sequence,
            )
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                phase_output_logits,
            )

            y_cand = phase_output_logits(checked.logits)
            generation = dict(case_input.get("gen_kwargs") or {})
            generation["max_new_tokens"] = min(
                2, max(1, int(generation.get("max_new_tokens", 1)))
            )
            reference_module = phase_reference_case_input["module"]
            eos = getattr(
                getattr(reference_module, "generation_config", None),
                "eos_token_id",
                None,
            )
            hybrid_candidate_greedy_generate(
                candidate_fn=solution.forward,
                candidate_case_input=case_input,
                reference_module=reference_module,
                input_ids=case_input["input_ids"],
                attention_mask=case_input.get("attention_mask"),
                generation=generation,
                candidate_phase=phase,
                eos_token_id=eos,
            )
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"phase output/cache contract failed: {type(exc).__name__}: {exc}",
                notes=notes,
            )
            return result
    elif sst2_inputs_cand is not None:
        try:
            from kacobench.evaluation.l3.frozen_likelihood import (
                validate_sst2_label_logits,
            )

            validate_sst2_label_logits(
                y_cand_raw,
                int(timed_case_input["input_ids"].shape[1]),
                len(sst2_tokenizer),
            )
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"public SST-2 output contract failed: {exc}",
                notes=notes,
            )
            return result
    elif eval_spec.name == "mattergen_denoiser":
        try:
            from kacobench.evaluation.l3.mattergen_denoiser import (
                INPUT_FIELDS,
                run_forward_carrier,
                trusted_parity,
            )

            state = {name: case_input[name] for name in INPUT_FIELDS}
            carrier = run_forward_carrier(
                state,
                case_input["timestep"],
                lambda _state, _timestep: y_cand_raw,
            )
            parity = trusted_parity(mattergen_reference, carrier)
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"MatterGen public parity check failed: {type(exc).__name__}: {exc}",
                notes=notes,
            )
            return result
        relative_l2 = float(parity["relative_l2"])
        quality_limit = _l3_relative_metric_error_limit(spec)
        quality_passed = relative_l2 <= quality_limit
        result["run_pass"] = quality_passed
        result["output_shape"] = reference_shape
        result["run_reason"] = (
            None
            if quality_passed
            else f"MatterGen relative L2 {relative_l2:.3%} exceeds {quality_limit:.1%}"
        )
        result["proxy_quality_pass"] = quality_passed
        result["accuracy"] = {
            "source": "public self-check sampler state",
            "baseline_metric": 0.0,
            "candidate_metric": relative_l2,
            "relative_metric_error": relative_l2,
            "per_head_relative_l2": parity["heads"],
        }
    else:
        if not isinstance(y_cand, torch.Tensor):
            result.update(
                run_pass=False,
                run_reason=f"forward() returned {type(y_cand).__name__}, expected logits tensor",
                notes=notes,
            )
            return result
        if yolox_inputs_cand is not None:
            try:
                from kacobench.evaluation.l3.frozen_yolox_formal import (
                    validate_frozen_yolox_output,
                )

                validate_frozen_yolox_output(y_cand)
            except Exception as exc:
                result.update(
                    run_pass=False,
                    run_reason=f"public YOLOX output contract failed: {exc}",
                    notes=notes,
                )
                return result

    public_variable_output = False
    if spec.get("public_quality") and not phase_case:
        try:
            if eval_spec.name == "frozen_speech_to_speech_generate":
                from kacobench.evaluation.l3.seamless_s2st_formal import _waveform

                _waveform(y_cand)
                public_variable_output = True
            elif eval_spec.name == "seq2seq_asr":
                from kacobench.evaluation.l3.whisper_asr_formal import (
                    validate_whisper_generated_ids,
                )

                validate_whisper_generated_ids(
                    y_cand,
                    expected_batch=1,
                    max_tokens=int(case_input["max_generated_tokens"]),
                    vocab_size=int(case_input["vocab_size"]),
                )
                public_variable_output = True
            elif eval_spec.name == "frozen_multimodal_caption":
                from kacobench.evaluation.l3.kosmos2_caption_formal import (
                    _decode_caption,
                )

                _decode_caption(proxy_helper, y_cand, timed_case_input["input_ids"])
                public_variable_output = True
            elif eval_spec.name in {
                "frozen_text_generation",
                "frozen_audio_mc_generate",
                "lambada_generation",
            }:
                _validate_public_joint_generation(y_cand, timed_case_input)
                public_variable_output = True
        except Exception as exc:
            result.update(
                run_pass=False,
                proxy_quality_pass=False,
                run_reason=f"public output contract failed: {exc}",
                notes=notes,
            )
            return result

    if eval_spec.name != "mattergen_denoiser" and (
        sst2_inputs_cand is not None
        or timed_text_quality is not None
        or yolox_inputs_cand is not None
        or public_variable_output
    ):
        # These contracts intentionally permit variable-sized result carriers. Their explicit
        # validators and task-quality checks replace exact baseline-shape equality.
        result["run_pass"] = True
        result["output_shape"] = list(y_cand.shape)
    elif eval_spec.name != "mattergen_denoiser":
        result["run_pass"] = tuple(y_cand.shape) == reference_shape
        result["output_shape"] = list(reference_shape)
        if not result["run_pass"]:
            result["run_reason"] = (
                f"shape mismatch: got {tuple(y_cand.shape)} expected {reference_shape}"
            )

    if result.get("run_pass") and joint_case:
        try:
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                public_phase_self_check_input,
            )

            checked_geometries = []
            for index in range(3):
                public_input = (
                    granite_joint_input_for(
                        case_input, index, target_module=case_input["module"]
                    )
                    if granite_joint_case
                    else public_phase_self_check_input(
                        case_input, "joint", index, target_module=case_input["module"]
                    )
                )
                generated = solution.forward(public_input)
                _validate_public_joint_generation(
                    generated,
                    public_input,
                    require_full_budget=granite_joint_case,
                )
                checked_geometries.append(
                    {
                        "batch": int(public_input["input_ids"].shape[0]),
                        "prompt_length": int(public_input["input_ids"].shape[1]),
                    }
                )
            result["public_joint_geometry_checks"] = checked_geometries
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=(
                    "public varying-geometry joint generation failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
                notes=notes,
            )
            return result

    if result.get("run_pass") and phase_case and phase == "decode":
        model_family = str(
            (
                ((spec.get("parameters") or {}).get("model_config") or {}).get(
                    "model_family", ""
                )
            )
        ).lower()
        if model_family == "opt":
            try:
                from kacobench.evaluation.l3.transformer_phase_protocol import (
                    candidate_phase_output,
                    public_phase_self_check_input,
                )

                short_decode = public_phase_self_check_input(
                    phase_reference_case_input,
                    "decode",
                    0,
                    target_module=case_input["module"],
                    context_length=2,
                )
                short_output = solution.forward(short_decode)
                candidate_phase_output(
                    short_output,
                    case_input["module"],
                    batch=int(short_decode["input_ids"].shape[0]),
                    sequence=1,
                )
            except Exception as exc:
                result.update(
                    run_pass=False,
                    run_reason=(
                        "public short-context OPT decode failed: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    notes=notes,
                )
                return result

    if result.get("run_pass") and eval_spec.name == "graph_property_regression":
        try:
            from kacobench.evaluation.l3.graph_property_formal import (
                public_graph_property_shape_inputs,
                validate_graph_property_predictions,
            )

            checked_shapes = []
            for public_input in public_graph_property_shape_inputs(
                case_input,
                device=args.device,
            ):
                prediction = solution.forward(public_input)
                validate_graph_property_predictions(prediction, 1)
                checked_shapes.append(list(public_input["x"].shape))
            result["public_shape_checks"] = checked_shapes
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=(
                    "public varying-size graph check failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
                notes=notes,
            )
            return result

    try:
        if public_timing_tensors is not None:
            cand_t = timing.time_varying_input(
                solution.forward,
                lambda index: public_timing_input(case_input, index),
                n_warmup=t["n_warmup"],
                n_repeat=t["n_repeat"],
                device=args.device,
                timeout_ms=candidate_timeout_ms,
                on_result=(
                    lambda index, output: _validate_public_joint_generation(
                        output,
                        public_timing_input(case_input, index),
                        require_full_budget=True,
                    )
                )
                if granite_joint_case
                else None,
            )
        elif timed_text_inputs_cand is not None:
            cand_t = timing.time_varying_input(
                solution.forward,
                lambda index: timed_text_inputs_cand[0],
                n_warmup=t["n_warmup"],
                n_repeat=t["n_repeat"],
                device=args.device,
                timeout_ms=candidate_timeout_ms,
            )
        elif sst2_inputs_cand is not None:
            from kacobench.evaluation.l3.frozen_likelihood import (
                validate_sst2_label_logits,
            )

            for current in sst2_inputs_cand:
                validate_sst2_label_logits(
                    solution.forward(current),
                    int(current["input_ids"].shape[1]),
                    len(sst2_tokenizer),
                )
            cand_t = timing.time_varying_input(
                solution.forward,
                lambda index: sst2_inputs_cand[0],
                n_warmup=t["n_warmup"],
                n_repeat=t["n_repeat"],
                device=args.device,
                timeout_ms=candidate_timeout_ms,
                on_result=lambda index, output: validate_sst2_label_logits(
                    output,
                    int(sst2_inputs_cand[0]["input_ids"].shape[1]),
                    len(sst2_tokenizer),
                ),
            )
        elif segmentation_inputs_cand is not None:
            from kacobench.evaluation.l3.frozen_segmentation_formal import (
                validate_frozen_segmentation_output,
            )

            for current in segmentation_inputs_cand:
                validate_frozen_segmentation_output(solution.forward(current), current)
            cand_t = timing.time_varying_input(
                solution.forward,
                lambda index: segmentation_inputs_cand[0],
                n_warmup=t["n_warmup"],
                n_repeat=t["n_repeat"],
                device=args.device,
                timeout_ms=candidate_timeout_ms,
                on_result=lambda index, output: validate_frozen_segmentation_output(
                    output,
                    segmentation_inputs_cand[0],
                ),
            )
        elif yolox_inputs_cand is not None:
            from kacobench.evaluation.l3.frozen_yolox_formal import (
                validate_frozen_yolox_output,
            )

            cand_t = timing.time_varying_input(
                solution.forward,
                lambda index: yolox_inputs_cand[0],
                n_warmup=t["n_warmup"],
                n_repeat=t["n_repeat"],
                device=args.device,
                timeout_ms=candidate_timeout_ms,
                on_result=lambda _index, output: validate_frozen_yolox_output(output),
            )
        elif phase_case:
            from kacobench.evaluation.l3.transformer_phase_protocol import (
                phase_output_logits,
            )

            phase_source_input = (
                phase_reference_case_input if phase == "decode" else case_input
            )
            timed_phase_candidate = lambda ci: phase_output_logits(solution.forward(ci))
            cand_t = timing.time_varying_input(
                timed_phase_candidate,
                lambda index: phase_input_for(
                    phase_source_input,
                    index,
                    target_module=case_input["module"],
                ),
                n_warmup=t["n_warmup"],
                n_repeat=t["n_repeat"],
                device=args.device,
                timeout_ms=candidate_timeout_ms,
            )
        else:
            cand_t = timing.time_callable(
                lambda: solution.forward(timed_case_input),
                n_warmup=t["n_warmup"],
                n_repeat=t["n_repeat"],
                device=args.device,
                timeout_ms=candidate_timeout_ms,
            )
    except Exception as exc:
        result.update(
            run_pass=False,
            run_reason=f"self-check timing raised: {type(exc).__name__}: {exc}",
            notes=notes,
        )
        return result
    cand_ms = cand_t["median_ms"]
    speedup = (base_ms / cand_ms) if cand_ms else 0.0
    compiled_note = (
        "timed baseline is torch.compile(mode='max-autotune') compiled — the SAME "
        "denominator the grader uses; a submission that only wraps the model in "
        "torch.compile ties the baseline (~1x). To win, out-perform the compiler with "
        "real kernel/algorithm co-design."
    )
    if baseline_compile_fallback:
        compiled_note = (
            f"timed baseline uses EAGER ({baseline_compile_fallback}); "
            "this is the baseline used for the reported speedup."
        )
    result["speed"] = {
        "baseline_latency_ms": base_ms,
        "candidate_latency_ms": cand_ms,
        "speedup": speedup,
        "speedup_score": speedup,
        "baseline_note": compiled_note,
    }
    if cand_t.get("timed_out"):
        result["run_pass"] = False
        result["run_reason"] = (
            f"candidate exceeded 3x the same-index baseline: "
            f"{cand_t['median_ms']:.3f} ms > {cand_t['timeout_ms']:.3f} ms"
        )

    if timed_text_quality is not None and not cand_t.get("timed_out"):
        try:
            # Public quality calls are independent of timing.
            for index, current in enumerate(timed_text_inputs_cand[:3]):
                quality_output = solution.forward(current)
                timed_text_quality.check_candidate(index, quality_output)
            timed_text_quality.verify(expected_count=3)
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"public text quality verification failed: {type(exc).__name__}: {exc}",
                notes=notes,
            )
            return result
        if timed_text_quality.diverged is not None:
            result["run_pass"] = False
            result["run_reason"] = timed_text_quality.diverged["reason"]

    if timed_text_quality is not None:
        summary = timed_text_quality.summary or {}
        result["proxy_quality_pass"] = (
            bool(summary) and timed_text_quality.diverged is None
        )
        result["accuracy"] = {
            "source": summary.get("method", "public timed-text fixture"),
            "baseline_metric": summary.get("baseline_metric"),
            "candidate_metric": summary.get("candidate_metric"),
            "relative_metric_error": summary.get("relative_metric_error"),
            "proxy_note": (
                "public-fixture quality; formal grading uses a separate held-out panel"
            ),
        }
    elif eval_spec.name == "mattergen_denoiser":
        pass
    elif weather_target is not None and weather_base_score is not None:
        try:
            from kacobench.evaluation import scoring
            from kacobench.evaluation.l3.prithvi_wxc_formal import (
                score_weather_forecasts,
            )

            candidate_weather = score_weather_forecasts(
                [y_cand],
                [weather_target],
                weather_variance,
            )
            candidate_score = float(candidate_weather["score"])
            relative_error = scoring.relative_metric_error(
                weather_base_score,
                candidate_score,
                higher_is_better=higher_is_better,
            )
            quality_limit = _l3_relative_metric_error_limit(spec)
            proxy_pass = relative_error <= quality_limit
            result["proxy_quality_pass"] = proxy_pass
            result["accuracy"] = {
                "source": "public MERRA-2 rollout disjoint from formal scoring",
                "baseline_metric": weather_base_score,
                "candidate_metric": candidate_score,
                "relative_metric_error": relative_error,
                "normalized_rmse": float(candidate_weather["normalized_rmse"]),
                "proxy_note": (
                    "same formal latitude-weighted normalized RMSE metric; official grading "
                    "uses eight different MERRA-2 initialization times"
                ),
            }
            if not proxy_pass:
                result["run_pass"] = False
                result["run_reason"] = (
                    f"public weather proxy metric worsened by {relative_error:.3%}, "
                    f"above the {quality_limit:.1%} L3 quality budget"
                )
        except Exception as exc:
            result.update(
                run_pass=False,
                run_reason=f"public weather quality proxy failed: {type(exc).__name__}: {exc}",
                notes=notes,
            )
    elif not proxy_recipes and proxy_source is None:
        result["accuracy"] = "UNAVAILABLE"
        result["accuracy_note"] = (
            "no train-split proxy_recipe for this case (e.g. LAMBADA ships a test split only) "
            "— accuracy is evaluated only by the official grade."
        )
    elif proxy_error is not None:
        result["accuracy"] = "UNAVAILABLE (proxy accuracy unavailable)"
        result["accuracy_note"] = (
            f"public proxy baseline could not be computed "
            f"({type(proxy_error).__name__}: {proxy_error}); RUN + SPEED above are still valid."
        )
        if proxy_source is not None:
            result["run_pass"] = False
            result["run_reason"] = (
                f"public self-check quality baseline failed: "
                f"{type(proxy_error).__name__}: {proxy_error}"
            )
        else:
            result["degraded"] = True
    else:
        try:
            from kacobench.evaluation import scoring

            if phase_case:
                case_input["_phase_reference_module"] = phase_reference_case_input[
                    "module"
                ]
            # Frozen-text quality matches the baseline and formal grader's
            # no_grad forward context; inference_mode changes compiled graphs.
            with torch.no_grad() if frozen_text_fixture else torch.inference_mode():
                cand_acc, _ = eval_spec.eval_accuracy(
                    solution.forward,
                    proxy_examples,
                    helper=proxy_helper,
                    normalization_by_task=proxy_normalization,
                    case_input=case_input,
                    device=args.device,
                )
            case_input.pop("_phase_reference_module", None)
            relative_error = scoring.relative_metric_error(
                proxy_base_acc, cand_acc, higher_is_better=higher_is_better
            )
            result["accuracy"] = {
                "source": proxy_source or "train-split proxy",
                "baseline_metric": proxy_base_acc,
                "candidate_metric": cand_acc,
                "relative_metric_error": relative_error,
                "proxy_note": (
                    "PROXY on public data disjoint from formal scoring — NOT the scored eval "
                    "accuracy. The official grade scores the private eval split."
                ),
            }
            if proxy_source is not None:
                quality_limit = _l3_relative_metric_error_limit(spec)
                proxy_pass = relative_error <= quality_limit
                result["accuracy"]["relative_metric_error_limit"] = quality_limit
                result["proxy_quality_pass"] = proxy_pass
                if not proxy_pass:
                    result["run_pass"] = False
                    result["run_reason"] = (
                        f"public self-check metric dropped by {relative_error:.3%}, above the "
                        f"{quality_limit:.1%} L3 quality budget"
                    )
        except Exception as exc:
            case_input.pop("_phase_reference_module", None)
            result["accuracy"] = "UNAVAILABLE (proxy accuracy unavailable)"
            result["accuracy_note"] = (
                f"train-split proxy candidate could not be computed "
                f"({type(exc).__name__}: {exc}); RUN + SPEED above are still valid."
            )
            if proxy_source is not None:
                result["proxy_quality_pass"] = False
                result["run_pass"] = False
                result["run_reason"] = (
                    f"public self-check quality failed: {type(exc).__name__}: {exc}"
                )
            else:
                result["degraded"] = True

    result["notes"] = notes
    return result


_PROXY_REMINDERS = (
    "the real grade recomputes the selected quality rule on private inputs;",
    "the anti-cheat recheck and fallback-aware aggregation are applied by the official grade.",
)


def _fmt(v, nd=6) -> str:
    if isinstance(v, bool):
        return str(v)
    if (
        isinstance(v, (int, float))
        and v == v
        and v not in (float("inf"), float("-inf"))
    ):
        return f"{v:.{nd}f}"
    return str(v)


def _print_report(spec: dict, result: dict, spec_notes: list[str], device: str) -> None:
    line = "=" * 68
    sep = "-" * 68
    print(line)
    print("  KACo self-check  (PROXY — not the official grade)")
    print(sep)
    level = spec.get("level", "?")
    fam = spec.get("family", "?")
    runner = spec.get("runner")
    qmode = spec.get("quality_mode")
    head = f"  case spec   : {level} / {fam}"
    if runner:
        head += f"  runner={runner}"
    if qmode:
        head += f"  quality_mode={qmode}"
    print(head)
    dev_note = (
        "   (note: CPU speed does NOT predict the GPU score)" if device == "cpu" else ""
    )
    print(f"  device      : {device}{dev_note}")
    for n in spec_notes:
        print(f"  spec note   : {n}")

    if result.get("route") in {"formal_l1", "formal_l2"}:
        seed = result.get("seed")
        materialized = result.get("input_source") == "materialized_proxy"
        if materialized:
            print("  input       : FIXED materialized self-check proxy")
        else:
            print("  input       : GENERATED self-check proxy  seed shown below")
        print(sep)
        # [1] RUN
        if result.get("run_pass"):
            print(
                f"  [1] RUN        : PASS   output shape {result['output_shape']} "
                f"dtype {result['output_dtype']} (matches baseline)"
            )
        else:
            print(f"  [1] RUN        : FAIL   {result.get('run_reason')}")
        if result.get("run_pass"):
            dev = result["deviation"]
            if _strict_quality_ablation():
                verdict = "PASS" if result.get("proxy_quality_pass") else "FAIL"
                detail = f"   relative_l2 diagnostic {_fmt(dev['relative_l2'])}"
                print(
                    f"  [2] QUALITY    : {verdict}   strict dtype-aware equivalence{detail}"
                )
            elif result.get("quality_policy") == "fixed_relative_l2":
                verdict = "PASS" if result.get("proxy_quality_pass") else "FAIL"
                print(
                    f"  [2] QUALITY    : {verdict}   relative_l2={_fmt(dev['relative_l2'])}   "
                    f"fixed limit={_fmt(result['quality_limit_relative_l2'])}"
                )
            elif result.get("route") == "formal_l1":
                effective_l2 = result["int8_quality_limit_relative_l2"]
                ok_l2 = "OK" if dev["relative_l2"] <= effective_l2 else "ABOVE"
                print(
                    f"  [2] DEVIATION  : relative_l2   {_fmt(dev['relative_l2'])}   "
                    f"(quality limit {_fmt(effective_l2)})   {ok_l2}"
                )
                print(
                    "                   (official grade recomputes capped INT8 on private inputs)"
                )
            elif result.get("route") == "formal_l2":
                quality_ref = result["int8_quality_reference"]
                print(
                    "  [2] DEVIATION  : frozen INT8 raw "
                    f"{_fmt(quality_ref['public_self_check_raw_relative_l2'])}; Tukey cap "
                    f"{_fmt(quality_ref['tukey_cap_relative_l2'])}; effective limit "
                    f"{_fmt(quality_ref['public_self_check_effective_relative_l2'])}"
                )
                for row in result.get("input_results", []):
                    verdict = "OK" if row["quality_pass"] else "ABOVE"
                    print(
                        f"                   input {row['input_index']}: "
                        f"relative_l2={_fmt(row['relative_l2'])}  "
                        f"limit={_fmt(row['effective_relative_l2_limit'])}  {verdict}"
                    )
                print(
                    "                   (official grade reruns INT8 on each private source/depth input)"
                )
            sp = result["speed"]
            print(
                f"  [3] SPEED      : baseline {_fmt(sp['baseline_latency_ms'], 4)} ms  "
                f"candidate {_fmt(sp['candidate_latency_ms'], 4)} ms"
            )
            print(
                f"                   speedup_score {_fmt(sp['speedup_score'], 2)}x (uncapped)"
            )
            print(
                "                   note: suite aggregation falls back to the baseline at 1x"
            )
            print(sep)
            likely = (
                "likely-pass"
                if result["proxy_quality_pass"]
                else "likely-FAIL (deviation)"
            )
            suffix = "" if materialized else f"   seed={seed}"
            print(f"  PROXY VERDICT  : {likely}, {_fmt(sp['speedup'], 2)}x{suffix}")
        else:
            print(sep)
            print(
                "  PROXY VERDICT  : RUN failed — fix the contract before checking speed/deviation."
            )

    else:  # task_accuracy
        print(sep)
        if result.get("degraded"):
            print(f"  [1] RUN        : DEGRADED  {result.get('run_reason')}")
            print("  [2] ACCURACY   : UNAVAILABLE")
            print(f"                   {result['accuracy_note']}")
            print("  [3] SPEED      : unavailable (real forward did not run)")
            print(sep)
            print(
                "  PROXY VERDICT  : L3 real load unavailable here; accuracy is evaluated only "
                "by the official grade."
            )
        else:
            if result.get("run_pass"):
                output_kind = (
                    "Octo actions"
                    if result.get("route") == "octo_external"
                    else "logits"
                )
                print(
                    f"  [1] RUN        : PASS   real forward() returned {output_kind} "
                    f"{result['output_shape']} (matches the public contract)"
                )
            else:
                print(f"  [1] RUN        : FAIL   {result.get('run_reason')}")
            acc = result.get("accuracy")
            if isinstance(acc, dict):
                error = acc.get("relative_metric_error")
                source = acc.get("source") or "train split"
                print(
                    f"  [2] QUALITY    : PROXY ({source})  "
                    f"baseline {_fmt(acc.get('baseline_metric'), 4)}  "
                    f"candidate {_fmt(acc.get('candidate_metric'), 4)}  "
                    f"relative error {_fmt(error, 4)}"
                )
                print(f"                   {acc.get('proxy_note')}")
            else:
                print(f"  [2] QUALITY    : {acc}")
                if result.get("accuracy_note"):
                    print(f"                   {result['accuracy_note']}")
            sp = result.get("speed")
            if sp:
                print("  [3] SPEED      : REAL forward")
                print(
                    f"                   baseline {_fmt(sp['baseline_latency_ms'], 4)} ms  "
                    f"candidate {_fmt(sp['candidate_latency_ms'], 4)} ms  "
                    f"speedup {_fmt(sp['speedup'], 2)}x"
                )
                print(
                    f"                   speedup_score {_fmt(sp['speedup_score'], 2)}x (uncapped)"
                )
            print(sep)
            if isinstance(acc, dict):
                print(
                    "  PROXY VERDICT  : task_accuracy case — real RUN + SPEED + public proxy "
                    "quality; the private eval split is scored by the official grade."
                )
            else:
                print(
                    "  PROXY VERDICT  : task_accuracy case — real RUN + real SPEED; "
                    "accuracy is evaluated only by the official grade."
                )

    print("  reminders      :")
    for r in _PROXY_REMINDERS:
        print(f"                   {r}")
    print(line)


# --------------------------------------------------------------------------- #
# main                                                                         #
# --------------------------------------------------------------------------- #
def _assert_official_runtime() -> None:
    """If the driver pinned an official runtime (driver context ``expected_python``), verify THIS
    process is running
    in that runtime's venv — by VENV IDENTITY (``sys.prefix``), not by the interpreter's inode.

    In official mode the agent's self-check MUST run in the same runtime as the grader, so its
    RUN/SPEED/DEVIATION feedback matches how the submission is really scored. We compare the expected
    venv root — ``dirname(dirname(expected_python))`` (``<venv>/bin/python3`` -> ``<venv>``) — to
    ``sys.prefix``, using absolute-but-UNRESOLVED paths. This is the correct check because a venv's
    ``bin/python3`` is usually a symlink to the system interpreter: comparing ``realpath`` of the
    executable would WRONGLY pass when the process is actually running the SYSTEM Python (which has a
    different ``sys.prefix`` and cannot see the venv's packages). Feedback-correctness guard, not
    security: an unset value (every dev run) skips it."""
    expected = str(_driver_context().get("expected_python") or "").strip()
    if not expected:
        return
    expected_prefix = os.path.abspath(os.path.dirname(os.path.dirname(expected)))
    actual_prefix = os.path.abspath(sys.prefix)
    if actual_prefix != expected_prefix:
        raise SystemExit(
            "self-check must run inside the official KACo runtime venv:\n"
            f"  expected venv (sys.prefix): {expected_prefix}\n"
            f"  actual   venv (sys.prefix): {actual_prefix}\n"
            f"  (this interpreter: {sys.executable})\n"
            "Run it as `python self_check.py ...` inside the agent shell (its PATH points at the "
            "official runtime venv); do not call a system Python or another venv — realpath'ing the "
            "venv launcher would silently drop you into the system env."
        )


def main() -> int:
    _assert_official_runtime()
    parser = argparse.ArgumentParser(
        description="Self-check a solver submission inside the answer-free sandbox "
        "(proxy for the official grade).",
    )
    parser.add_argument(
        "submission_pos",
        nargs="?",
        default=None,
        help="path to the submission, relative to the workspace, e.g. solution.py",
    )
    parser.add_argument(
        "--submission",
        default=None,
        help="alternative to the positional submission arg",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="solver workspace containing spec.json, card.md and the submission (default: current dir)",
    )
    driver_device = str(_driver_context().get("device") or "").strip()
    parser.add_argument(
        "--device",
        default=driver_device or "cpu",
        choices=["cpu", "cuda"],
        help="device to self-check on (agent runs inherit the driver device; "
        "standalone default: cpu)",
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=1,
        help="self-check timing warmup count (default: 1)",
    )
    parser.add_argument(
        "--n-repeat",
        type=int,
        default=3,
        help="self-check timing repeat count (default: 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=("random seed for L3 workers; ignored by fixed materialized L1/L2 inputs"),
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="print the result as compact JSON only (for scripting)",
    )
    parser.add_argument(
        "--candidate-prep-timeout",
        type=float,
        default=None,
        dest="candidate_prep_timeout_s",
        help="wall-clock budget (seconds) for the candidate's UNTIMED preparation "
        "(import + __init__() + first forward()). Default per level (L1=120/L2=300/"
        "L3=1800). The agent driver forwards the maintainer's "
        ".kaco/local.json override here so this PROXY matches the real grade.",
    )
    parser.add_argument(
        "--no-candidate-prep-timeout",
        action="store_true",
        dest="no_candidate_prep_timeout",
        help="disable the candidate preparation timeout for this self-check.",
    )
    parser.add_argument("--l3-worker-output", help=argparse.SUPPRESS)
    parser.add_argument("--l3-baseline-state", help=argparse.SUPPRESS)
    args = parser.parse_args()
    from kacobench.runtime_env import limit_cpu_threads

    limit_cpu_threads()
    if driver_device and args.device != driver_device:
        parser.error(
            f"--device {args.device} conflicts with agent driver device {driver_device}"
        )

    submission_rel = args.submission or args.submission_pos
    if not submission_rel:
        raise SystemExit("error: no submission given. Usage: self_check.py solution.py")

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        raise SystemExit(f"error: workspace not found: {workspace}")

    submission = (workspace / submission_rel).resolve()
    if not submission.is_file():
        raise SystemExit(f"error: submission not found: {submission}")

    # L3 workers share this seed. L1/L2 load their fixed proxy_input.pt instead.
    if args.seed is None:
        args.seed = random.SystemRandom().randint(1, 2**31 - 1)

    spec, spec_notes = _load_spec(workspace)
    if args.n_warmup is not None and args.n_warmup < 1:
        args.n_warmup = 1

    lib_dir = _resolve_lib_dir()
    if str(lib_dir) not in sys.path:
        sys.path.insert(0, str(lib_dir))
    try:
        from kacobench import dispatch, timing
        from kacobench.evaluation import scoring
        from kacobench.solution import KacoSolution

        # Bind the (BaseException-typed) preparation-timeout as a module global so the path functions'
        # explicit ``except CandidatePreparationTimeout`` handlers resolve it. Imported here (not at
        # top) because kacobench is only on sys.path after lib_dir resolution above.
        from kacobench.evaluation.grade_common import (
            CandidatePreparationTimeout as _CPT,
        )

        globals()["CandidatePreparationTimeout"] = _CPT
    except Exception as exc:
        raise SystemExit(
            f"error: cannot import kacobench next to self_check.py ({lib_dir}): {exc}\n"
            "  The release build must ship one kacobench/ beside self_check.py."
        )

    if "level" not in spec and not args.raw:
        spec_notes.append(
            "warning: spec has no 'level' — timing budget falls back to L1/L2-like"
        )

    if spec.get("runner") == "octo_action_fidelity_reference":
        result = _run_octo_task_accuracy_path(spec, workspace, submission, args)
    elif dispatch.is_task_accuracy(spec):
        if args.l3_worker_output:
            import torch

            random.seed(args.seed)
            torch.manual_seed(args.seed)
            baseline_state = None
            if args.l3_baseline_state:
                baseline_state = torch.load(
                    args.l3_baseline_state,
                    map_location="cpu",
                    weights_only=True,
                )["baseline_state"]
            result = _run_task_accuracy_path(
                spec,
                workspace,
                submission,
                args,
                dispatch,
                timing,
                KacoSolution,
                baseline_state=baseline_state,
            )
            torch.save(result, args.l3_worker_output)
            return 0
        result = _run_l3_process_pair(workspace, submission, args)
    else:
        result = _run_l12_path(
            spec, workspace, submission, args, dispatch, scoring, timing, KacoSolution
        )

    result.setdefault("notes", [])
    # Blind ablation restricts input inspection, not public self-check feedback.
    if args.raw:
        payload = {
            "proxy": True,
            "route": result.get("route"),
            "device": args.device,
            "spec_notes": spec_notes,
            **result,
            "reminders": list(_PROXY_REMINDERS),
        }
        print(json.dumps(payload, default=str))
    else:
        _print_report(spec, result, spec_notes, args.device)

    # Exit code: 0 iff the proxy looks like a pass. tensor: RUN ok AND proxy gate ok.
    # task_accuracy has no proxy gate (accuracy is secret).
    route = result.get("route")
    if route in {"formal_l1", "formal_l2", "octo_external"}:
        ok = bool(result.get("run_pass")) and bool(result.get("proxy_quality_pass"))
    else:
        ok = bool(result.get("run_pass"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
