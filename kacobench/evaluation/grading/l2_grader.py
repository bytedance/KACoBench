# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Grade L2 submissions against their declared source/depth input panels."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from kacobench.case_spec import submission_meta
from kacobench.dispatch import torch_ref as dispatch_torch_ref
from kacobench.input_ownership import clone_case_input
from kacobench.evaluation.grade_common import (
    BrokenBaseline,
    CandidatePrepBudget,
    _load_submission,
)
from kacobench.evaluation.scoring import (
    INT8_RELATIVE_L2_CAP,
    effective_int8_relative_l2_limit,
    relative_l2_error,
    score_case_input,
    strict_output_equivalence,
)
from kacobench.inputs.l2.formal_input_panel import (
    load_formal_input_panel_depth,
    load_formal_input_panel_manifest,
    phase_precision_context,
    source_meta_for_precision,
)
from kacobench.inputs.l2.materialized_l2 import grader_panel_root, l2_int8_baseline
from kacobench.sandbox import candidate_proxy as CP
from kacobench.timing import time_callable, timing_for_level

# Seeds for the synthetic activations: warmup and cache probe use different ones, so the probe input
# is never shown to the candidate before the probe call.
_WARMUP_SEED = 0x4B41434F
_PROBE_SEED = 0x4B41434F + 1

_FORMAL_PANEL_CASE_SCHEMA = "kaco_l2_formal_input_panel_case_declaration_v1"
_FORMAL_PANEL_AGGREGATION = "EQUAL_WEIGHT_DEPTH_THEN_EQUAL_WEIGHT_SOURCE"


def _formal_panel_root(case_root: Path) -> Path:
    """Grader packages for this case: ``assets/materialized_l2`` above the case folder.

    In a checkout that is ``<repo>/assets``; contained grading projects the case's packages into
    ``<scoring dir>/assets`` next to the projected case folder.
    """
    return grader_panel_root(case_root)


def _strict_geometric_mean(values: list[float]) -> float:
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError(
            "formal panel aggregation requires positive finite contributions"
        )
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _formal_l2_int8_quality_reference(
    *,
    source_meta: dict[str, Any],
    case_input: dict[str, Any],
    reference,
    precision: dict[str, Any],
    device: str,
    solution_path: Path,
) -> dict[str, float]:
    """Run the trusted frozen INT8 implementation on one private formal-L2 input."""
    import torch

    int8_input = clone_case_input(case_input)
    try:
        solution_class = _load_submission(solution_path)
        solution = solution_class(
            {
                "meta": submission_meta(source_meta),
                "case_input": int8_input,
            }
        )
        with torch.inference_mode(), phase_precision_context(precision, device):
            int8_output = solution.forward(int8_input)
        raw = relative_l2_error(reference, int8_output)
        if not bool(torch.isfinite(int8_output).all().item()):
            raise ValueError("INT8 output contains NaN or Inf")
    except Exception as exc:
        raise BrokenBaseline(
            f"frozen L2 INT8 baseline failed ({solution_path}): {exc!r}"
        ) from exc
    return {
        "raw_relative_l2": raw,
        "tukey_cap_relative_l2": INT8_RELATIVE_L2_CAP,
        "effective_relative_l2": effective_int8_relative_l2_limit(raw),
    }


def _run_case_formal_panel(
    case,
    submission_path: str,
    *,
    device: str,
    n_warmup: int | None,
    n_repeat: int | None,
    tensor_thresholds: dict[str, float],
    tensor_gate_overridden: bool,
    prep_budget: CandidatePrepBudget,
    ablation_quality: str = "default",
) -> dict[str, Any]:
    """Score a formal L2 panel; the candidate runs in an isolated worker, like L1."""
    from kacobench.evaluation.grading.l2_worker import l2_worker_session

    with l2_worker_session(submission_path, case.meta, device=device) as session:
        row = _score_formal_panel(
            case,
            device=device,
            n_warmup=n_warmup,
            n_repeat=n_repeat,
            tensor_thresholds=tensor_thresholds,
            tensor_gate_overridden=tensor_gate_overridden,
            prep_budget=prep_budget,
            ablation_quality=ablation_quality,
            session=session,
        )
    row["candidate_process_boundary"] = True
    row["containment_attestable"] = session.context.cfg.attestable
    return row


def _score_formal_panel(
    case,
    *,
    device: str,
    n_warmup: int | None,
    n_repeat: int | None,
    tensor_thresholds: dict[str, float],
    tensor_gate_overridden: bool,
    prep_budget: CandidatePrepBudget,
    ablation_quality: str,
    session,
) -> dict[str, Any]:
    """Score every declared source/depth input in one formal L2 panel.

    Every declared depth is scored, and a Case earns a speedup only when every input passes.
    Passing Cases take geometric means depth-first and source-second, then apply the 1x floor.
    """
    import torch

    def randomized_runtime_input(case_input, manifest, seed):
        """Keep fixed tensors and the input ABI, but replace captured activations."""
        randomized = clone_case_input(case_input)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        changed = False
        for name, source in manifest["input_binding"].items():
            value = randomized.get(name)
            if (
                isinstance(source, str)
                and source.startswith("activations.")
                and isinstance(value, torch.Tensor)
                and (value.is_floating_point() or value.is_complex())
            ):
                randomized[name] = torch.randn(
                    value.shape,
                    dtype=value.dtype,
                    device="cpu",
                    generator=generator,
                ).to(value.device)
                changed = True
        return randomized if changed else None

    panel = case.meta.get("formal_input_panel")
    if not isinstance(panel, dict) or panel.get("schema") != _FORMAL_PANEL_CASE_SCHEMA:
        raise ValueError("unsupported formal-input panel case declaration")
    if panel.get("aggregation_policy") != _FORMAL_PANEL_AGGREGATION:
        raise ValueError("unsupported formal-input panel aggregation policy")
    declarations = panel.get("source_packages")
    if not isinstance(declarations, list) or not declarations:
        raise ValueError("formal-input panel declares no source packages")
    if panel.get("source_package_count") != len(declarations):
        raise ValueError("formal-input panel source-package count differs")

    timing = timing_for_level("l2")
    if n_warmup is not None:
        timing["n_warmup"] = n_warmup
    if n_repeat is not None:
        timing["n_repeat"] = n_repeat

    member_rows: list[dict[str, Any]] = []
    source_scores: list[dict[str, Any]] = []
    panel_root = _formal_panel_root(case.root)
    public_int8_record, int8_solution_path = (
        (None, None) if tensor_gate_overridden else l2_int8_baseline(case.root)
    )
    expected_member_count = 0

    for declaration in declarations:
        if not isinstance(declaration, dict):
            raise ValueError("formal-input panel source declaration must be an object")
        package_id = declaration.get("asset_package") or declaration.get("package_id")
        if not isinstance(package_id, str) or not package_id:
            raise ValueError(
                "formal-input panel source declaration lacks an asset package"
            )
        package = panel_root / package_id
        try:
            manifest = load_formal_input_panel_manifest(package)
        except Exception as exc:
            raise BrokenBaseline(
                f"cannot load formal L2 package {package_id}: {exc}"
            ) from exc
        # Package manifests are frozen L2 asset ABIs: their internal
        # case_id/input_id pair maps to the public problem_id/case_id pair.
        if (
            manifest["family"],
            manifest["case_id"],
            manifest["input_id"],
            manifest["source_id"],
        ) != (
            case.meta.get("family"),
            case.meta.get("problem_id"),
            case.meta.get("case_id"),
            declaration.get("source_id"),
        ):
            raise BrokenBaseline(
                f"formal L2 package identity differs from case declaration: {package_id}"
            )
        roles = declaration.get("available_depth_roles")
        if roles != manifest["available_depth_roles"]:
            raise BrokenBaseline(
                f"formal L2 package depth roles differ from case declaration: {package_id}"
            )
        expected_member_count += len(roles)
        depth_contributions: list[float] = []

        for depth_role in roles:
            try:
                case_input = load_formal_input_panel_depth(
                    package,
                    depth_role=depth_role,
                    device=device,
                )
                precision = manifest["depths"][depth_role]["precision_context"]
                source_meta = source_meta_for_precision(case.meta, precision)
                warmup_input = randomized_runtime_input(
                    case_input, manifest, _WARMUP_SEED
                )
                if warmup_input is None:
                    warmup_input = clone_case_input(case_input)
                # The cache probe uses activations the candidate has never seen, so it cannot
                # have been precomputed or modified during construction or warmup.
                probe_input = randomized_runtime_input(
                    case_input, manifest, _PROBE_SEED
                )
                with torch.inference_mode(), phase_precision_context(precision, device):
                    y_ref = dispatch_torch_ref(source_meta, case_input)
                int8_quality = (
                    None
                    if tensor_gate_overridden
                    else _formal_l2_int8_quality_reference(
                        source_meta=source_meta,
                        case_input=case_input,
                        reference=y_ref,
                        precision=precision,
                        device=device,
                        solution_path=int8_solution_path,
                    )
                )
            except Exception as exc:
                raise BrokenBaseline(
                    f"formal L2 FP/INT8 reference failed for {package_id}/{depth_role}: {exc!r}"
                ) from exc

            contract_pass = True
            metrics: dict[str, Any]
            label = f"({package_id}/{depth_role})"
            baseline_latency = candidate_latency = None
            cache_probe_failed = False
            proxy = None
            try:
                try:
                    # One isolated worker per input: a failure here cannot affect other inputs.
                    proxy = session.launch()
                    proxy.build_l2(
                        public_meta=submission_meta(source_meta),
                        # Public construction view: fixed tensors plus a placeholder activation;
                        # the real captured activation is not exposed before timing.
                        build_input=warmup_input,
                        precision=precision,
                        prep_timeout_s=prep_budget.total_s,
                        label=label,
                    )
                    # The warmup output is not scored; its shape may legitimately differ
                    # (data-dependent output length), so only its size is bounded.
                    proxy.run_l2(
                        warmup_input,
                        expected_output=y_ref,
                        exact_shape=False,
                        label=f"warmup forward() {label}",
                    )
                    # The worker keeps this input object: official timing repeats it.
                    y_cand = proxy.run_l2(
                        case_input,
                        expected_output=y_ref,
                        label=f"first real forward() {label}",
                        retain=True,
                    ).to(y_ref.device)
                    metrics = {"relative_l2": relative_l2_error(y_ref, y_cand)}
                    if ablation_quality == "strict":
                        strict_pass, strict_reason = strict_output_equivalence(
                            y_ref, y_cand
                        )
                        metrics["strict_output_equivalence"] = (
                            0.0 if strict_pass else 1.0
                        )
                        if not strict_pass:
                            metrics["error"] = strict_reason
                except CP.CandidateWorkerFailed as exc:
                    contract_pass = False
                    metrics = {"relative_l2": float("inf"), "error": str(exc)}

                if contract_pass:

                    def _baseline_call():
                        with (
                            torch.inference_mode(),
                            phase_precision_context(precision, device),
                        ):
                            return dispatch_torch_ref(source_meta, case_input)

                    base_timing = time_callable(
                        _baseline_call,
                        n_warmup=timing["n_warmup"],
                        n_repeat=timing["n_repeat"],
                        device=device,
                    )
                    try:
                        # Timed inside the worker on the retained input, with the same timing
                        # function; nothing crosses the process boundary inside the timed region.
                        cand_timing, y_timed = proxy.time_l2(
                            n_warmup=timing["n_warmup"],
                            n_repeat=timing["n_repeat"],
                            expected_output=y_ref,
                        )
                        baseline_latency = base_timing["median_ms"]
                        candidate_latency = cand_timing["median_ms"]
                        # The timed calls must still produce the right output.
                        y_timed = y_timed.to(y_ref.device)
                        metrics["relative_l2"] = max(
                            float(metrics["relative_l2"]),
                            relative_l2_error(y_ref, y_timed),
                        )
                        if ablation_quality == "strict":
                            timed_pass, timed_reason = strict_output_equivalence(
                                y_ref, y_timed
                            )
                            if not timed_pass:
                                metrics["strict_output_equivalence"] = 1.0
                                metrics.setdefault(
                                    "error", f"timed output: {timed_reason}"
                                )
                        # Panels with no runtime activation have nothing meaningful to probe;
                        # all of their inputs are build-time data.
                        if probe_input is not None:
                            with (
                                torch.inference_mode(),
                                phase_precision_context(precision, device),
                            ):
                                probe_ref = dispatch_torch_ref(source_meta, probe_input)
                            probe_cand = proxy.run_l2(
                                probe_input,
                                expected_output=probe_ref,
                                exact_shape=False,
                                label="cache probe",
                            )
                            # Stale only if the new input yields exactly the earlier output.
                            cache_probe_failed = (
                                not torch.equal(probe_ref, y_ref)
                                and isinstance(probe_cand, torch.Tensor)
                                and probe_cand.shape == y_cand.shape
                                and torch.equal(probe_cand.to(y_cand.device), y_cand)
                            )
                    except CP.CandidateWorkerFailed as exc:
                        contract_pass = False
                        baseline_latency = candidate_latency = None
                        metrics = {"relative_l2": float("inf"), "error": str(exc)}
            finally:
                session.close(proxy)

            depth_thresholds = (
                {"strict_output_equivalence": 0.0}
                if ablation_quality == "strict"
                else (
                    dict(tensor_thresholds)
                    if tensor_gate_overridden
                    else {"relative_l2": int8_quality["effective_relative_l2"]}
                )
            )
            outcome = score_case_input(
                metrics=metrics,
                thresholds=depth_thresholds,
                baseline_latency_ms=baseline_latency,
                candidate_latency_ms=candidate_latency,
                contract_pass=contract_pass,
                heldout_pass=False if cache_probe_failed else None,
            )
            if outcome["status"] == "passed":
                depth_contributions.append(float(outcome["speedup_score"]))
            member_rows.append(
                {
                    "source_id": manifest["source_id"],
                    "package_id": package_id,
                    "depth_role": depth_role,
                    "status": outcome["status"],
                    "metrics": {
                        key: metrics.get(key)
                        for key in ("relative_l2", "strict_output_equivalence")
                        if key in metrics
                    },
                    "contract_reason": None if contract_pass else metrics.get("error"),
                    "tensor_gate": depth_thresholds,
                    "int8_quality_reference": int8_quality,
                    **outcome,
                }
            )

        source_passed = len(depth_contributions) == len(roles)
        source_scores.append(
            {
                "source_id": manifest["source_id"],
                "package_id": package_id,
                "depth_score": _strict_geometric_mean(depth_contributions)
                if source_passed
                else 1.0,
            }
        )

    if expected_member_count != panel.get("internal_depth_scoring_input_count"):
        raise BrokenBaseline(
            "formal-input panel depth-input count differs from its declaration"
        )

    passed_count = sum(row["status"] == "passed" for row in member_rows)
    all_passed = passed_count == len(member_rows)
    if all_passed:
        raw_panel_score = _strict_geometric_mean(
            [row["depth_score"] for row in source_scores]
        )
        panel_score = max(raw_panel_score, 1.0)
    else:
        raw_panel_score = 0.0
        panel_score = 1.0
    baseline_values = [
        row["baseline_latency_ms"]
        for row in member_rows
        if row["baseline_latency_ms"] is not None
    ]
    candidate_values = [
        row["candidate_latency_ms"]
        for row in member_rows
        if row["candidate_latency_ms"] is not None
    ]
    worst_metrics = {
        "relative_l2": max(float(row["metrics"]["relative_l2"]) for row in member_rows),
    }
    if ablation_quality == "strict":
        worst_metrics["strict_output_equivalence"] = max(
            float(row["metrics"].get("strict_output_equivalence", 1.0))
            for row in member_rows
        )
    failed_quality_metrics = sorted(
        {
            metric
            for row in member_rows
            for metric in row.get("failed_quality_metrics", [])
        }
    )
    return {
        "schema_version": 1,
        "row_kind": "formal_case",
        "problem_id": case.problem_id,
        "case_id": case.case_id,
        "level": "l2",
        "family": case.meta.get("family", ""),
        "input_kind": case.input_kind,
        "device": device,
        "status": "passed" if all_passed else "failed",
        "quality_pass": all_passed,
        "failed_quality_metrics": failed_quality_metrics,
        "metrics": worst_metrics,
        "tensor_gate": (
            {"strict_output_equivalence": 0.0}
            if ablation_quality == "strict"
            else tensor_thresholds
            if tensor_gate_overridden
            else {"relative_l2": INT8_RELATIVE_L2_CAP}
        ),
        "tensor_gate_status": (
            "ablation_strict"
            if ablation_quality == "strict"
            else "overridden"
            if tensor_gate_overridden
            else "private_int8_capped_per_input"
        ),
        "int8_quality_policy": None
        if ablation_quality == "strict" or tensor_gate_overridden
        else {
            "baseline": "frozen_per_tensor_symmetric_int8",
            "metric": "relative_l2",
            "tukey_cap_relative_l2": INT8_RELATIVE_L2_CAP,
            "public_self_check_raw_relative_l2": public_int8_record[
                "public_self_check_raw_relative_l2"
            ],
            "public_self_check_effective_relative_l2": public_int8_record[
                "public_self_check_effective_relative_l2"
            ],
            "private_rule": "min(private_int8_relative_l2, tukey_cap)",
        },
        "baseline_latency_ms": (
            sum(float(value) for value in baseline_values) / len(baseline_values)
            if baseline_values
            else None
        ),
        "candidate_latency_ms": (
            sum(float(value) for value in candidate_values) / len(candidate_values)
            if candidate_values
            else None
        ),
        "raw_score": raw_panel_score,
        "speedup_score": panel_score,
        "aggregation_policy": _FORMAL_PANEL_AGGREGATION,
        "fallback_applied": not all_passed,
        "num_scoring_inputs": len(member_rows),
        "num_passed_inputs": passed_count,
        "source_scores": source_scores,
        "input_results": member_rows,
        "ablation_quality": ablation_quality,
    }
