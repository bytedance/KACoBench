# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""run_suite.py — score a batch and report final score plus diagnostic rates.

This is the batch entry point that sits on top of ``kacobench/evaluation/grading/run_case.py`` (one
submission vs one case) and ``kacobench/evaluation/aggregate.py`` (the rollup math). It
discovers Cases, scores each, and aggregates Case → Problem → Family → Level → final.

WHAT IT SCORES
--------------
Each Case folder may carry one agent submission at ``solution.py``. For every Case
this runner:

  * finds the root ``solution.py``,
  * scores it against the Case baseline (via run_case),
  * records one atomic Case result;
  * if no solution exists, emits a ``missing`` row. Aggregation keeps it
    in the denominator with the always-available baseline fallback of 1.0x.

Then ``aggregate`` rolls the Case rows up. Failed/missing rows store speedup zero but
contribute the baseline fallback 1.0 (see
``kacobench/evaluation/aggregate.py``).

IDENTITY MODE (--identity)
--------------------------
An installation and wiring check that grades nothing. It discovers the selected cases,
reads their metadata and runs the aggregation: formal L1/L2 cases are recorded as passed
with speedup 1.0 and L3 cases as failed, so the expected final score is 1.0. No reference,
baseline or candidate is executed.

Usage:
    python -m kacobench.evaluation.grading.run_suite --identity                      # wire-check, all cases
    python -m kacobench.evaluation.grading.run_suite --identity --level l2 --json
    python -m kacobench.evaluation.grading.run_suite                                 # score agent solutions
    python -m kacobench.evaluation.grading.run_suite --case cases/l2/positionwise_channel_transform/swiglu_feed_forward/fused_biased
    python -m kacobench.evaluation.grading.run_suite --level l2 --family pairwise_interaction --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from kacobench.evaluation.grading import repository_root


from kacobench.evaluation.aggregate import aggregate
from kacobench.caseio import load_case
from kacobench.dispatch import is_task_accuracy
from kacobench.evaluation.grading.scoring_seeds import default_grader_master_seed
from kacobench.asset_paths import configure_repo_asset_paths


_REPO_ROOT = repository_root()
_CASES_ROOT = _REPO_ROOT / "cases"


def _l1_grader_master_seed() -> int:
    """Resolve the fixed default or an explicit calibration override for one suite run."""

    raw_seed = os.environ.get("KACO_L1_MASTER_SEED", "").strip()
    if not raw_seed:
        return default_grader_master_seed()
    try:
        return int(raw_seed)
    except ValueError as exc:
        raise ValueError("KACO_L1_MASTER_SEED must be an integer") from exc


# --------------------------------------------------------------------------- #
# Case discovery                                                              #
# --------------------------------------------------------------------------- #
def _discover_variants(
    *,
    level: str | None,
    family: str | None,
    problem_id: str | None,
    case_id: str | None,
    single: str | None,
) -> list[Path]:
    if single:
        folder = Path(single).resolve()
        return [folder] if (folder / "meta.json").is_file() else []
    out: list[Path] = []
    for meta_path in sorted(_CASES_ROOT.rglob("meta.json")):
        folder = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        case_family = (
            folder.parent.parent.name
            if meta.get("artifact_kind") == "kaco_l1_case"
            else str(meta.get("family", ""))
        )
        if level and str(meta.get("level", "")).lower() != level.lower():
            continue
        if family and case_family != family:
            continue
        if problem_id and str(meta.get("problem_id", "")) != problem_id:
            continue
        if case_id and str(meta.get("case_id", "")) != case_id:
            continue
        out.append(folder)
    return out


def _find_solution(folder: Path) -> Path | None:
    """Return the one canonical workspace-root submission, if present."""
    submission = folder / "solution.py"
    if submission.is_file() and not submission.is_symlink():
        return submission
    return None


# --------------------------------------------------------------------------- #
# per-variant scoring                                                          #
# --------------------------------------------------------------------------- #
def _meta_keys(folder: Path) -> dict[str, Any]:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    keys = {
        "level": meta.get("level", ""),
        "family": meta.get("family", ""),
        "problem_id": meta.get("problem_id", ""),
        "case_id": meta.get("case_id", ""),
        "slot": meta.get("slot", ""),
        "execution_phase": (meta.get("parameters") or {}).get("phase"),
        "score_weight": meta.get("score_weight", 1.0),
    }
    if (
        meta.get("artifact_kind") == "kaco_l1_case"
        or meta.get("formal_input_panel") is not None
    ):
        keys["row_kind"] = "formal_case"
    return keys


def _identity_row(folder: Path, *, device: str) -> dict[str, Any]:
    """Identity row for a non-formal Case (formal L1/L2 Cases are handled by the caller).

    L3 real-task (``task_accuracy``) cases are *not* part of this wire-check: their contribution
    is a real downstream-accuracy gate, not a tensor comparison. They return ``failed`` with stored
    speedup 0.0 and aggregate fallback 1.0, without forcing a checkpoint download.
    """
    case = load_case(folder)
    if is_task_accuracy(case.meta):
        return {"submission": "identity", "status": "failed", "speedup_score": 0.0}
    raise ValueError("identity mode supports formal L1/L2 Cases and L3 task cases only")


def _score_variant(
    folder: Path,
    *,
    identity: bool,
    device: str,
    candidate_prep_timeout_s: float | None = None,
    l1_master_seed: int | None = None,
    ctx=None,
) -> dict[str, Any]:
    """Produce one aggregation row for this Case (root submission, or missing).

    ``ctx``: when a :class:`ContainmentContext` is given, the candidate is graded INSIDE the
    low-privilege subprocess via ``ctx.grade`` (the SAME contained path ``kaco grade --contained``
    uses) instead of the in-process ``run_case`` call; the row carries a ``containment`` field. When
    ``ctx`` is None the run is ``--no-contained`` (in-process, no isolation).
    """
    keys = _meta_keys(folder)
    formal_case = keys.get("row_kind") == "formal_case"
    formal_l1 = formal_case and keys.get("level") == "l1"
    # Formal L1 and L2 grade with their own candidate-only worker boundary.
    own_worker = formal_case and keys.get("level") in {"l1", "l2"}
    rel = (
        folder.relative_to(_REPO_ROOT) if folder.is_relative_to(_REPO_ROOT) else folder
    )

    if identity:
        if formal_case:
            # Identity mode is a catalog/aggregation wire check, not a timing
            # measurement.  Formal L1 Cases are already one aggregation row.
            return {
                **keys,
                "status": "passed",
                "speedup_score": 1.0,
                "submission": "identity",
                "path": str(rel),
            }
        try:
            r = _identity_row(folder, device=device)
            return {
                **keys,
                "status": r["status"],
                "speedup_score": r["speedup_score"],
                "submission": "identity",
                "path": str(rel),
            }
        except Exception as exc:  # noqa: BLE001  — a broken baseline/case (author bug), not a candidate status
            return {
                **keys,
                "status": "error",
                "speedup_score": 0.0,
                "submission": "identity",
                "error": str(exc),
                "path": str(rel),
            }

    from kacobench.evaluation.grading.run_case import run_case

    submission = _find_solution(folder)
    if submission is None:
        # No submission for this input -> zero, kept in the denominator.
        return {
            **keys,
            "status": "missing",
            "speedup_score": 0.0,
            "submission": "",
            "path": str(rel),
        }

    try:
        if own_worker:
            # Formal L1/L2 own a narrower candidate-only process boundary inside their graders.
            # Do not route them through the generic whole-evaluator contained grader.
            if formal_l1 and l1_master_seed is None:
                raise RuntimeError(
                    "run_suite did not provide the evaluator-private L1 master seed"
                )
            row = run_case(
                str(folder),
                str(submission),
                device=device,
                l1_master_seed=l1_master_seed,
                candidate_prep_timeout_s=candidate_prep_timeout_s,
            )
        elif ctx is not None:
            # Contained grade (nsjail + grading UID when attestable; run-as-self in dev). Reuses
            # the ONE startup preflight. The overrides are translated to inner-CLI argv so the
            # jailed run_case honors them exactly as the in-process call would.
            from kacobench.evaluation.grading.containment.grade_context import (
                ContainmentContext,
            )
            from kacobench.evaluation.grading.containment import grade_contained as _GC

            extra = ContainmentContext.overrides_to_argv()
            try:
                row = ctx.grade(
                    str(folder),
                    str(submission),
                    device=device,
                    extra_run_case_args=extra,
                    candidate_prep_timeout_s=candidate_prep_timeout_s,
                )
            except _GC.BrokenBaselineInSubprocess as exc:
                raise RuntimeError(f"BrokenBaseline (contained): {exc}") from exc
            except _GC.InfraError as exc:
                # A broken RUN (containment/environment), NOT a candidate verdict — fail the suite
                # loud (marked ``error`` below), never scored as a candidate.
                raise RuntimeError(f"contained-grade infra error: {exc}") from exc
        else:
            row = run_case(
                str(folder),
                str(submission),
                device=device,
                candidate_prep_timeout_s=candidate_prep_timeout_s,
            )
        candidate = {
            "status": row["status"],
            "speedup_score": row.get("speedup_score", 0.0),
            "submission": "solution.py",
        }
        if formal_case:
            for key in (
                "row_kind",
                "problem_id",
                "fallback_applied",
                "num_scoring_seeds",
                "num_passed_seeds",
                "seed_results",
                "num_scoring_inputs",
                "num_passed_inputs",
                "input_results",
                "source_scores",
                "aggregation_policy",
                "candidate_process_boundary",
                "containment_attestable",
            ):
                if key in row:
                    candidate[key] = row[key]
            candidate["containment"] = (
                "attested" if row.get("containment_attestable") else "dev-degraded"
            )
        for key in ("baseline_latency_ms", "candidate_latency_ms"):
            if key in row:
                candidate[key] = row[key]
        if "containment" in row:
            candidate["containment"] = row["containment"]
    except Exception as exc:  # noqa: BLE001
        # run_case handles every CANDIDATE failure internally (-> a ``failed`` row). An exception
        # escaping it means the CASE ITSELF is broken (e.g. BrokenBaseline: the reference could
        # not run) or a containment INFRA failure — an author/infra bug, marked ``error`` so it
        # fails the suite loud below, NOT a candidate status folded into the leaderboard.
        candidate = {
            "status": "error",
            "speedup_score": 0.0,
            "submission": "solution.py",
            "error": str(exc),
        }
    return {**keys, **candidate, "path": str(rel)}


def _isolation_status(
    rows: list[dict[str, Any]], *, contained: bool, attestable: bool
) -> str:
    """Roll the per-row ``containment`` fields up into a single run-level status. Report-only — it does
    NOT change ``final_score`` (isolation is an eligibility/attestation signal, not a score input).

    ``none``         — --no-contained: graded in-process, no isolation.
    ``all_attested`` — every SCORED row graded under nsjail + a real grading UID.
    ``dev_degraded`` — contained but run-as-self (no attestation) — not official.
    ``mixed``        — a blend of containment values across scored rows (should not happen in one run).
    Rows without a candidate grade (``missing`` / ``error`` / identity, which carry no ``containment``)
    are ignored for the rollup."""
    if not contained:
        return "none"
    seen = {r.get("containment") for r in rows if "containment" in r}
    if not seen:
        # Contained requested but no row carried a containment stamp (e.g. all missing/error) — report
        # the configured mode so a fully-broken run still surfaces its intended attestation.
        return "all_attested" if attestable else "dev_degraded"
    if seen == {"attested"}:
        return "all_attested"
    if seen == {"dev-degraded"}:
        return "dev_degraded"
    return "mixed"


# --------------------------------------------------------------------------- #
# reporting                                                                    #
# --------------------------------------------------------------------------- #
def _print_report(rows: list[dict[str, Any]], result: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print(f"  scored {len(rows)} scoring row(s)")
    print("=" * 72)
    print("  per level:")
    for level, score in sorted(result["level_scores"].items()):
        print(f"    {level:4s} {score:.4f}")
    print("  per family:")
    for fr in result["family_scores"]:
        print(
            f"    {fr['level']:4s} {fr['family']:28s} {fr['family_score']:>8s}"
            f"   ({fr['num_problems'] - fr['num_baseline_problems']}/"
            f"{fr['num_problems']} above-baseline problems)"
        )
    print("=" * 72)
    passed = sum(row.get("status") == "passed" for row in rows)
    speedup_count = round(result["speedup_rate"] * len(rows))
    speedup_rate_p = result["speedup_rate_p"]
    print(f"  FINAL SCORE       : {result['final_score']:.6g}")
    print(
        f"  QUALITY PASS RATE : {passed}/{len(rows)} "
        f"({result['quality_pass_rate']:.2%})"
    )
    print(
        f"  SPEEDUP RATE @ {speedup_rate_p:g}x : {speedup_count}/{len(rows)} "
        f"({result['speedup_rate']:.2%})"
    )
    print("=" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Score a batch and report final score plus diagnostic rates."
    )
    ap.add_argument("--case", help="score a single Case folder")
    ap.add_argument("--level", help="filter: l1 | l2 | l3")
    ap.add_argument("--family", help="filter: family name")
    ap.add_argument("--problem-id", help="filter by problem_id")
    ap.add_argument("--case-id", dest="case_id", help="filter by leaf case_id")
    ap.add_argument(
        "--identity",
        action="store_true",
        help="installation check: read the cases and run the aggregation without grading anything (final score 1.0)",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--candidate-prep-timeout",
        type=float,
        default=None,
        dest="candidate_prep_timeout_s",
        help="override the candidate preparation-timeout budget (seconds) for every case "
        "in this run: bounds the untimed import + solution construction + first call (0 disables "
        "it). Default per "
        "level (L1=120/L2=300/L3=1800).",
    )
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    ap.add_argument(
        "--no-contained",
        action="store_true",
        dest="no_contained",
        help="DISABLE containment: grade every case IN-PROCESS (no nsjail / no low-priv "
        "subprocess). Official runs are contained by DEFAULT; without containment the "
        "results are not official (isolation: none).",
    )
    args = ap.parse_args()

    configure_repo_asset_paths(_REPO_ROOT)

    contained = not args.no_contained

    # Build the parent-side containment context ONCE (mode / caches / answer-roots / preflight); every
    # case reuses it. Dev-degrade (run-as-self, non-Linux or no containment env) is NOT attestable and yields
    # dev-degraded rows.
    ctx = None
    if contained and not args.identity:
        from kacobench.evaluation.grading.containment.grade_context import (
            ContainmentContext,
        )

        ctx = ContainmentContext.from_env(repo=str(_REPO_ROOT))
        if not ctx.attestable:
            print(
                "  [suite] contained grading is DEV-DEGRADED / run-as-self (not attestable): no "
                "grading UID + nsjail (or non-Linux). Its results are not official. Provision "
                "the host (KACO_GRADING_USER + KACO_RUNTIME_DIR + KACO_NSJAIL_BIN) for attested grading.",
                file=sys.stderr,
            )
        elif not (ctx.preflight_result and ctx.preflight_result.ok):
            probs = (
                "; ".join(ctx.preflight_result.problems)
                if ctx.preflight_result
                else "no preflight"
            )
            ap.error(
                f"contained grading preflight FAILED (answer isolation not verified): {probs}"
            )

    variants = _discover_variants(
        level=args.level,
        family=args.family,
        problem_id=args.problem_id,
        case_id=args.case_id,
        single=args.case,
    )
    if not variants:
        print("no case folders matched — check the case path and filters.")
        return 1
    includes_formal_l1 = any(
        _meta_keys(folder).get("row_kind") == "formal_case" for folder in variants
    )
    l1_master_seed = None
    if includes_formal_l1 and not args.identity:
        try:
            l1_master_seed = _l1_grader_master_seed()
        except ValueError as exc:
            ap.error(str(exc))

    rows: list[dict[str, Any]] = []
    for folder in variants:
        row = _score_variant(
            folder,
            identity=args.identity,
            device=args.device,
            candidate_prep_timeout_s=args.candidate_prep_timeout_s,
            l1_master_seed=l1_master_seed,
            ctx=ctx,
        )
        rows.append(row)

    result = aggregate(rows)

    # Run-level isolation status, rolled up from the per-row ``containment`` field:
    #   all_attested — every scored row graded under nsjail + a real grading UID (official);
    #   dev_degraded — contained but run-as-self (no attestation), not official;
    #   none         — --no-contained: graded in-process, no isolation;
    #   mixed        — a blend (should not happen in one run; surfaced loud if it does).
    isolation = _isolation_status(
        rows, contained=contained, attestable=bool(ctx and ctx.attestable)
    )

    # A row is BROKEN (not merely baseline-fallback) if the CASE ITSELF could not be evaluated: an
    # exception escaped run_case (e.g. BrokenBaseline — the reference could not run) and was marked
    # ``status="error"`` with an ``"error"`` message. A candidate that merely failed returns a normal
    # ``failed`` row (its cause in ``contract_reason``, no top-level ``"error"``), and a ``missing``
    # row (no submission) or a fallback-scoring ``failed`` identity row is expected — none fail
    # the suite. Broken rows fail the suite in EVERY mode: a wire-check that hits a broken case is
    # still a failure (author bug to fix before release).
    broken = [r for r in rows if "error" in r]

    if args.json:
        print(
            json.dumps(
                {
                    "rows": rows,
                    "broken": broken,
                    "isolation": isolation,
                    **result,
                },
                indent=2,
            )
        )
    else:
        _print_report(rows, result)
        print(
            f"\nisolation: {isolation}",
            file=sys.stderr,
        )

    # Keep the machine-readable report separate from human-readable diagnostics.
    diagnostics = sys.stderr if args.json else sys.stdout
    if broken:
        print("\n" + "!" * 72, file=diagnostics)
        print(
            f"  SUITE FAILED: {len(broken)} broken row(s) (case could not be evaluated):",
            file=diagnostics,
        )
        for r in broken:
            print(
                f"    {r.get('status', '?'):18s} {r.get('path', '')}"
                + (f"  -> {r['error']}" if r.get("error") else ""),
                file=diagnostics,
            )
        print("!" * 72, file=diagnostics)
        return 1

    if args.identity:
        print("\n" + "=" * 72, file=diagnostics)
        print("  WIRE CHECK OK — score 1 expected", file=diagnostics)
        print(
            f"  (identity mode grades nothing; final_score="
            f"{result['final_score']:.6g} is the success signal, not a leaderboard score)",
            file=diagnostics,
        )
        print("=" * 72, file=diagnostics)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
