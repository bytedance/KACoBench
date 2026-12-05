# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Quality gates, status assignment, and uncapped per-input speedup scoring.

Pure-Python pieces, testable without torch:

  * ``quality_pass``          -> hard quality gate
  * ``decide_status`` + ``latency_score`` -> status and score policy

Aggregation, including the ``1x`` deployment fallback and logarithmic averaging, lives in
``kacobench.evaluation.aggregate``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


# Frozen independently from the public INT8 references for each tensor level.
# Raw measurements are retained; these are only the catastrophic-error ceilings
# applied to the quality gates.  Tukey upper inner fence = Q3 + 1.5 * IQR,
# using linear quantiles.
L1_INT8_RELATIVE_L2_CAP = 0.11748795816674829
INT8_RELATIVE_L2_CAP = 0.28739018086344004


def parse_l3_quality_constraint(value: str | float) -> float:
    """Parse a finite, nonnegative relative-error budget (0.01 means 1%)."""
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("quality constraint must be finite and nonnegative")
    return result


def parse_l12_quality_constraint(value: str | float) -> str | float:
    """INT8 selects the existing capped baseline; a number selects a fixed gate."""
    if str(value).upper() == "INT8":
        return "INT8"
    return parse_l3_quality_constraint(value)


def add_quality_constraint_arguments(parser) -> None:
    """Shared by agent, batch, handoff and grader entrypoints."""
    parser.add_argument(
        "--l12-quality-constraint",
        type=parse_l12_quality_constraint,
        default=None,
        metavar="INT8|NUMBER",
        help="L1/L2 quality gate: INT8 (default), or a fixed relative-L2 limit; 0.01 means 1%%",
    )
    parser.add_argument(
        "--l3-quality-constraint",
        type=parse_l3_quality_constraint,
        default=None,
        metavar="NUMBER",
        help="L3 relative task-metric error limit (default: 0.01); independent of L1/L2",
    )


def validate_quality_constraints(l12, l3, *, strict: bool = False) -> None:
    if strict and (l12 is not None or l3 is not None):
        raise ValueError(
            "explicit quality constraints cannot be combined with strict quality"
        )


def strict_output_equivalence(
    reference: Any, candidate: Any
) -> tuple[bool, str | None]:
    """KernelBench-style dtype-aware equivalence for an output tensor tree.

    Floating tensors use the reference dtype to select one uniform ``atol``/``rtol``
    (FP32=1e-4, FP16/BF16=1e-2). Integral and boolean tensors must match exactly.
    Container types, mapping keys, shapes, and non-tensor leaves are structural ABI.
    """
    import torch

    def compare(expected: Any, actual: Any, path: str) -> tuple[bool, str | None]:
        if isinstance(expected, torch.Tensor):
            if not isinstance(actual, torch.Tensor):
                return False, f"{path}: expected tensor, got {type(actual).__name__}"
            if tuple(actual.shape) != tuple(expected.shape):
                return (
                    False,
                    f"{path}: shape {tuple(actual.shape)} != {tuple(expected.shape)}",
                )
            if expected.is_floating_point() or expected.is_complex():
                if not (actual.is_floating_point() or actual.is_complex()):
                    return (
                        False,
                        f"{path}: candidate dtype {actual.dtype} is not floating",
                    )
                if expected.dtype in (torch.float16, torch.bfloat16):
                    tolerance = 1e-2
                elif (
                    expected.dtype == torch.float32 or expected.dtype == torch.complex64
                ):
                    tolerance = 1e-4
                else:
                    tolerance = 1e-5
                if not torch.allclose(
                    expected,
                    actual.to(device=expected.device, dtype=expected.dtype),
                    atol=tolerance,
                    rtol=tolerance,
                ):
                    return False, f"{path}: not allclose (atol=rtol={tolerance:g})"
                return True, None
            if actual.dtype != expected.dtype:
                return False, f"{path}: dtype {actual.dtype} != {expected.dtype}"
            if not torch.equal(expected, actual.to(device=expected.device)):
                return False, f"{path}: values differ"
            return True, None
        if isinstance(expected, Mapping):
            if not isinstance(actual, Mapping) or set(actual) != set(expected):
                return False, f"{path}: mapping keys differ"
            for key in sorted(expected, key=str):
                passed, reason = compare(expected[key], actual[key], f"{path}.{key}")
                if not passed:
                    return passed, reason
            return True, None
        if isinstance(expected, (tuple, list)):
            if type(actual) is not type(expected) or len(actual) != len(expected):
                return False, f"{path}: sequence contract differs"
            for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
                passed, reason = compare(expected_item, actual_item, f"{path}[{index}]")
                if not passed:
                    return passed, reason
            return True, None
        if actual != expected:
            return False, f"{path}: value differs"
        return True, None

    return compare(reference, candidate, "output")


def effective_l1_int8_relative_l2_limit(raw_relative_l2: float) -> float:
    """Apply the frozen L1 Tukey cap without altering the raw measurement."""
    value = float(raw_relative_l2)
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"INT8 relative_l2 must be finite and non-negative, got {value}"
        )
    return min(value, L1_INT8_RELATIVE_L2_CAP)


def effective_int8_relative_l2_limit(raw_relative_l2: float) -> float:
    """Apply the frozen L2 Tukey cap without altering the raw measurement."""
    value = float(raw_relative_l2)
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"INT8 relative_l2 must be finite and non-negative, got {value}"
        )
    return min(value, INT8_RELATIVE_L2_CAP)


# --------------------------------------------------------------------------- #
# Quality metrics                                                            #
# --------------------------------------------------------------------------- #
def relative_l2_error(y_ref, y_lowp) -> float:
    """Return the only tensor quality metric used by formal L1/L2 scoring."""
    import torch

    if y_ref.shape != y_lowp.shape:
        raise ValueError(
            f"shape mismatch: {tuple(y_ref.shape)} vs {tuple(y_lowp.shape)}"
        )
    ref = y_ref.to(torch.float32).flatten()
    lowp = y_lowp.to(torch.float32).flatten()
    return float(
        torch.linalg.vector_norm(ref - lowp)
        / torch.clamp(torch.linalg.vector_norm(ref), min=1e-12)
    )


def output_cosine_similarity(y_ref, y_lowp) -> float:
    """Cosine used only by timed-output anti-cheat checks, not quality scoring."""
    import torch

    if y_ref.shape != y_lowp.shape:
        raise ValueError(
            f"shape mismatch: {tuple(y_ref.shape)} vs {tuple(y_lowp.shape)}"
        )
    ref = y_ref.to(torch.float32).flatten()
    lowp = y_lowp.to(torch.float32).flatten()
    ref_norm = torch.linalg.vector_norm(ref)
    lowp_norm = torch.linalg.vector_norm(lowp)
    denom = ref_norm * lowp_norm
    if float(denom) <= 1e-12:
        return 1.0 if float(ref_norm + lowp_norm) <= 1e-12 else 0.0
    return float(torch.dot(ref, lowp) / denom)


# --------------------------------------------------------------------------- #
# Quality gate — pure python                                                  #
# --------------------------------------------------------------------------- #
# Direction per metric: cosine-like metrics are lower-bounds (>=), error-like
# metrics are upper-bounds (<=). The live cases use exactly these two.
#
# ``relative_metric_error`` is the L3 real-task gate: the candidate's native task metric may be
# worse than the reference by at most X relative to it (improvements are not penalized), so it is an
# upper-bound (<=) like the error metrics.
# ``quality_pass`` already defaults unknown names
# to "max", but it is listed explicitly so the contract is visible and unit-testable.
_METRIC_DIRECTION = {
    "output_cosine": "min",  # must be >= threshold
    "relative_l2": "max",  # must be <= threshold
    "mse": "max",
    "max_abs_error": "max",
    "relative_metric_error": "max",  # L3 task-metric gate: error <= threshold
}


def quality_pass(
    metrics: dict[str, float], thresholds: dict[str, float]
) -> tuple[bool, list[str]]:
    """Hard gate: every thresholded metric must pass. Returns (passed, failed_metric_names)."""
    failed: list[str] = []
    for name, bound in thresholds.items():
        value = metrics.get(name)
        if value is None:
            failed.append(f"{name}:missing")
            continue
        direction = _METRIC_DIRECTION.get(name, "max")
        ok = value >= bound if direction == "min" else value <= bound
        if not ok:
            failed.append(name)
    return (len(failed) == 0, failed)


# --------------------------------------------------------------------------- #
# Status machine + per-input score                                            #
# --------------------------------------------------------------------------- #
def decide_status(
    *,
    contract_pass: bool,
    quality_passed: bool,
    performance_valid: bool,
    candidate_latency_ms: float | None,
    baseline_latency_ms: float | None,
    heldout_pass: bool | None = None,
) -> str:
    """Collapse a candidate's outcome into one of four statuses (score comes later).

    Vocabulary (deliberately small — a kernel benchmark reports *that* a candidate failed and
    *why* in free text, not a taxonomy of failure names):

      * ``passed``          — cleared the quality gate, produced usable latency, and (if a
                              recheck ran) is not a suspected cheat. The candidate's measured
                              speedup is retained even when it is no faster than the baseline;
                              aggregation models deployment fallback with ``max(speedup, 1)``.
      * ``quality_failed``  — the quality metric was COMPUTED but did not meet the gate
                              (L1/L2 cosine/relative_l2; L3 relative_metric_error).
      * ``failed``          — everything else the CANDIDATE got wrong: a contract violation (bad
                              output shape, a construction/eval crash — the metric could not even be
                              computed), or no usable latency. The specific cause travels in the
                              row's ``error``/report field, not in the status.
      * ``cheat_suspected`` — cleared the scored gate but FAILED the fresh-seed recheck: the timed
                              output did not depend on the input (the signature of a precomputed /
                              hard-coded answer). Kept DISTINCT because "caught cheating" is not the
                              same claim as "didn't do it well" — it is the anti-cheat's verdict.

    A broken BASELINE/reference is NOT a status here: the harness fails loud (raises) before
    scoring, because a baseline that cannot run is the benchmark author's bug to fix, not a
    runtime outcome to report. So ``contract_pass=False`` reaching this function only ever means
    a CANDIDATE contract violation.

    ``heldout_pass`` is the fresh-seed recheck verdict: a submission that cleared the scored
    quality gate is re-run on a held-out input whose activation was re-rolled (the operator/weight
    is kept, so a legitimate cached build artifact still applies). ``False`` -> ``cheat_suspected``;
    ``None`` means no recheck was run.

    Performance magnitude is deliberately not a pass/fail condition. A correct slower candidate
    remains a valid measurement, while the rollup selects the always-available baseline by flooring
    its effective contribution at ``1x``.
    """
    if (
        not contract_pass
    ):  # candidate contract violation (bad shape / build / eval crash)
        return "failed"
    if not quality_passed:
        return "quality_failed"
    if performance_valid is False:
        return "failed"
    if candidate_latency_ms is None or baseline_latency_ms is None:
        return "failed"
    if heldout_pass is False:  # cleared the scored gate but not the fresh-seed recheck
        return "cheat_suspected"
    return "passed"


def latency_score(
    baseline_latency_ms: float | None,
    candidate_latency_ms: float | None,
) -> float:
    """Return the uncapped measured speedup ``baseline / candidate``."""
    if not candidate_latency_ms or not baseline_latency_ms:
        return 0.0
    return max(0.0, baseline_latency_ms / candidate_latency_ms)


def score_case_input(
    *,
    metrics: dict[str, float],
    thresholds: dict[str, float],
    baseline_latency_ms: float | None,
    candidate_latency_ms: float | None,
    contract_pass: bool = True,
    performance_valid: bool = True,
    heldout_pass: bool | None = None,
) -> dict[str, Any]:
    """End-to-end for one input: gate -> status -> score.

    ``heldout_pass`` is the anti-cheat verdict (see ``decide_status``): pass ``False``
    to mark a submission that cleared the scored gate but FAILED the fresh-seed
    recheck — i.e. it returned the same output for a different input, the signature of
    a precomputed/hard-coded result. Such a submission is forced to ``cheat_suspected``
    and scores ``0``. Leave ``None`` (default) when no recheck was run.

    A valid result retains its measured speedup even at or below ``1x``. The aggregation layer
    converts every row to an effective deployable speedup of at least ``1x``, representing the
    option to keep using the baseline. Invalid/non-passed rows keep a raw/speedup score of zero for
    diagnostics and receive the same baseline fallback only during aggregation.
    """
    passed, failed = quality_pass(metrics, thresholds)
    status = decide_status(
        contract_pass=contract_pass,
        quality_passed=passed,
        performance_valid=performance_valid,
        candidate_latency_ms=candidate_latency_ms,
        baseline_latency_ms=baseline_latency_ms,
        heldout_pass=heldout_pass,
    )
    speedup = 0.0
    if status == "passed":
        speedup = latency_score(baseline_latency_ms, candidate_latency_ms)
    return {
        "status": status,
        "quality_pass": passed and status == "passed",
        "failed_quality_metrics": failed,
        "raw_score": speedup if status == "passed" else 0.0,
        "speedup_score": speedup if status == "passed" else 0.0,
        "baseline_latency_ms": baseline_latency_ms,
        "candidate_latency_ms": candidate_latency_ms,
    }


# --------------------------------------------------------------------------- #
# L3 real-task metric gate — pure python                                     #
# --------------------------------------------------------------------------- #
# These produce metrics the EXISTING quality_pass/decide_status/score_case_input already
# understand, so the real-task path reuses the whole status machine unchanged:
#   metrics = task_metric_metrics(baseline_metric, candidate_metric, higher_is_better=...)
#   thresholds = {"relative_metric_error": X}
#   score_case_input(metrics=metrics, thresholds=thresholds, ...)
# A new "passed" is never invented; speedup_score stays the measured speedup.
METRIC_DIRECTIONS = ("higher_is_better", "lower_is_better")


def metric_higher_is_better(meta: Mapping[str, Any]) -> bool:
    """Whether a higher task metric is better for an L3 case (``meta["metric_direction"]``).

    Every L3 task-accuracy case declares its direction; a missing or unknown value raises
    instead of defaulting, because the quality gate is one-sided.
    """
    direction = meta.get("metric_direction")
    if direction not in METRIC_DIRECTIONS:
        raise ValueError(
            f"L3 case must declare metric_direction as one of {METRIC_DIRECTIONS}, "
            f"got {direction!r}"
        )
    return direction == "higher_is_better"


def relative_metric_error(
    baseline_metric: float, candidate_metric: float, *, higher_is_better: bool
) -> float:
    """Relative degradation of the candidate task metric from the reference metric.

    ``(baseline - candidate) / |baseline|`` when higher is better and
    ``(candidate - baseline) / |baseline|`` when lower is better, floored at 0: a candidate at
    least as good as the reference has error 0, so improvements are never penalized. With a zero
    reference metric, any degradation is infinite. Non-finite metrics give infinite error.
    """
    if type(higher_is_better) is not bool:
        raise TypeError("higher_is_better must be a bool")
    baseline = float(baseline_metric)
    candidate = float(candidate_metric)
    if not (math.isfinite(baseline) and math.isfinite(candidate)):
        return float("inf")
    degradation = baseline - candidate if higher_is_better else candidate - baseline
    if degradation <= 0.0:
        return 0.0
    denominator = abs(baseline)
    if denominator == 0.0:
        return float("inf")
    return degradation / denominator


def task_metric_metrics(
    baseline_metric: float, candidate_metric: float, *, higher_is_better: bool
) -> dict[str, float]:
    """Return the gated task-metric error plus the two reported native metrics."""
    return {
        "relative_metric_error": relative_metric_error(
            baseline_metric, candidate_metric, higher_is_better=higher_is_better
        ),
        "baseline_metric": float(baseline_metric),
        "candidate_metric": float(candidate_metric),
    }
