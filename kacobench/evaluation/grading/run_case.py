# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Score one submission, routing to the L1, L2 or L3 formal grader.

Usage: python -m kacobench.evaluation.grading.run_case --case CASE --submission SOLUTION
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from kacobench.evaluation.grading import repository_root


from kacobench.caseio import load_case
from kacobench.dispatch import (
    is_task_accuracy,
)
from kacobench.asset_paths import configure_repo_asset_paths
from kacobench.evaluation.scoring import (
    add_quality_constraint_arguments,
    parse_l12_quality_constraint,
    parse_l3_quality_constraint,
    validate_quality_constraints,
)

from kacobench.evaluation.grade_common import (
    BrokenBaseline,
    CandidatePrepBudget,
)
from kacobench.evaluation.grading.l3_grader import _run_case_octo_external
from kacobench.evaluation.grading.scoring_seeds import default_grader_master_seed
from kacobench.evaluation.grading.l1_grader import (
    L1RunnerError,
    is_l1_case_dir,
    run_l1_case,
)

from kacobench.evaluation.grading.l2_grader import _run_case_formal_panel


_REPO_ROOT = repository_root()


# Dedicated exit code the contained-grade CLI uses to signal a BrokenBaseline to its parent wrapper
# (a broken CASE, distinct from a candidate verdict). Chosen outside the normal {0 passed, 1 not-
# passed} range so the wrapper classifies it structurally, never by grepping stderr.
EXIT_BROKEN_BASELINE = 3


def run_case(
    case_dir: str,
    submission_path: str,
    *,
    device: str = "cpu",
    n_warmup: int | None = None,
    n_repeat: int | None = None,
    candidate_prep_timeout_s: float | None = None,
    offline: bool = False,
    l1_master_seed: int | None = None,
    ablation_quality: str = "default",
    l12_quality_constraint: str | float | None = None,
    l3_quality_constraint: float | None = None,
) -> dict[str, Any]:
    validate_quality_constraints(
        l12_quality_constraint,
        l3_quality_constraint,
        strict=ablation_quality == "strict",
    )
    if l12_quality_constraint is not None:
        l12_quality_constraint = parse_l12_quality_constraint(l12_quality_constraint)
    metric_error_threshold: float | None = None
    if l3_quality_constraint is not None:
        metric_error_threshold = parse_l3_quality_constraint(l3_quality_constraint)
    if ablation_quality not in {"default", "strict"}:
        raise ValueError(f"unsupported ablation quality mode {ablation_quality!r}")
    # Formal L1 leaves intentionally bypass the generic caseio/catalog/operator
    # bindings.  The dedicated trusted entrypoint materializes and scores the
    # schema-v3 Case directly; source profiles remain provenance only.
    if is_l1_case_dir(case_dir):
        if l1_master_seed is None:
            raw_seed = os.environ.get("KACO_L1_MASTER_SEED", "").strip()
            if raw_seed:
                try:
                    l1_master_seed = int(raw_seed)
                except ValueError as exc:
                    raise L1RunnerError(
                        "KACO_L1_MASTER_SEED must be an integer"
                    ) from exc
            else:
                # The built-in default seed makes L1 results reproducible.  An evaluator can set
                # KACO_L1_MASTER_SEED to keep the scoring inputs unpredictable to others; the
                # seed stays in the evaluator process, out of the candidate's reach.
                l1_master_seed = default_grader_master_seed()
        from kacobench.evaluation.grade_common import resolve_prep_timeout_s

        l1_prep_s = resolve_prep_timeout_s(
            "l1",
            cli_override_s=(
                candidate_prep_timeout_s
                if (candidate_prep_timeout_s or 0) > 0
                else None
            ),
            disabled=(
                candidate_prep_timeout_s is not None and candidate_prep_timeout_s <= 0
            ),
        )
        return run_l1_case(
            case_dir,
            submission_path,
            master_seed=l1_master_seed,
            device=device,
            prep_timeout_s=l1_prep_s,
            n_warmup=n_warmup,
            n_repeat=n_repeat,
            ablation_quality=ablation_quality,
            l12_quality_constraint=l12_quality_constraint,
        )

    case = load_case(case_dir)

    if ablation_quality == "strict":
        metric_error_threshold = 0.0

    level = str(case.meta.get("level", "")).lower()

    # Relative slow-candidate early-stop (candidate timeout) is L3-only. L1/L2 correct-but-slow
    # implementations complete timing and receive the normal baseline fallback.

    # Candidate PREPARATION budget (submission import + construction + first warm-up call). Resolution via
    # the SINGLE shared resolver (grade_common.resolve_prep_timeout_s): explicit arg (CLI
    # --candidate-prep-timeout, 0 = disabled, or a contained parent that
    # already resolved it) > the per-level default.
    # A single budget object is threaded into whichever sub-grader handles this case, so every family
    # shares one supervisor. The contained path pre-resolves in the parent and passes a concrete value
    # so both sides land on the same budget and the verdict is consistent.
    from kacobench.evaluation.grade_common import resolve_prep_timeout_s

    prep_s = resolve_prep_timeout_s(
        level,
        cli_override_s=(
            candidate_prep_timeout_s if (candidate_prep_timeout_s or 0) > 0 else None
        ),
        disabled=(
            candidate_prep_timeout_s is not None and candidate_prep_timeout_s <= 0
        ),
    )
    prep_budget = CandidatePrepBudget(prep_s)

    if case.meta.get("runner") == "octo_action_fidelity_reference":
        if n_warmup is not None or n_repeat is not None:
            print(
                "note: the Octo case times its fixed evaluation panel; "
                "--n-warmup/--n-repeat are ignored",
                file=sys.stderr,
            )
        return _run_case_octo_external(
            case,
            submission_path,
            device=device,
            prep_timeout_s=prep_s,
            metric_error_threshold=metric_error_threshold,
        )

    # Outside a staging boundary, a multi-file submission is still represented by its directory.
    # All ordinary in-process graders load the fixed root entry directly while sibling files remain
    # beside it for imports and __file__-relative source lookup.
    # Graders that stage the submission into a worker (formal L2) take the original path, so a
    # multi-file bundle is staged whole.
    staged_submission_source = submission_path
    submission = Path(submission_path)
    if submission.is_dir():
        submission_path = str(submission / "solution.py")

    # L1/L2 quality uses the capped INT8 gate; only a numeric --l12-quality-constraint replaces it
    # with a fixed relative-L2 limit for this run.
    tensor_gate_overridden = False
    tensor_thresholds: dict[str, float] = {}
    if level in {"l1", "l2"} and isinstance(l12_quality_constraint, float):
        tensor_gate_overridden = True
        tensor_thresholds = {"relative_l2": l12_quality_constraint}
    if tensor_gate_overridden:
        print(
            f"  · {level} tensor gate overridden -> {tensor_thresholds} "
            "(policy gate ignored for this run)",
            file=sys.stderr,
        )

    # --- L3 real-task path: real checkpoint judged by downstream accuracy --------
    # Routed by meta (input_kind=="real_checkpoint" AND quality_mode=="task_accuracy").
    if is_task_accuracy(case.meta):
        # The per-family strategy comes from the family registry (kacobench/evaluation/l3/families.py),
        # selected by model_config.task.
        from kacobench.evaluation.grading.containment.grade_l3_isolated import (
            grade_task_accuracy_isolated,
        )
        from kacobench.sandbox.staging import ContainmentConfig

        options = dict(
            device=device,
            n_warmup=n_warmup,
            n_repeat=n_repeat,
            metric_error_threshold=metric_error_threshold,
            offline=offline,
            prep_budget=prep_budget,
        )
        row = grade_task_accuracy_isolated(
            ContainmentConfig(grading_user="", python=sys.executable),
            case,
            str(submission),
            repo=str(_REPO_ROOT),
            checkpoint_cache_dir=os.environ.get("KACO_CHECKPOINT_CACHE"),
            parent_dir=str(submission.resolve().parent),
            **options,
        )
        row["ablation_quality"] = ablation_quality
        return row

    # --- formal L2 panel: every declared source x depth is a scoring input ------
    # A single materialized L2 instance covers only one package/observation, so it is
    # not a legal formal score; cases declare complete source/depth panels.
    if case.meta.get("formal_input_panel") is not None:
        return _run_case_formal_panel(
            case,
            staged_submission_source,
            device=device,
            n_warmup=n_warmup,
            n_repeat=n_repeat,
            tensor_thresholds=tensor_thresholds,
            tensor_gate_overridden=tensor_gate_overridden,
            prep_budget=prep_budget,
            ablation_quality=ablation_quality,
        )

    raise ValueError(f"unsupported grading route for case {case.case_id!r}")


def _grades_with_own_worker(case_dir: str) -> bool:
    if is_l1_case_dir(case_dir):
        return True
    try:
        meta = json.loads((Path(case_dir) / "meta.json").read_text())
    except (OSError, ValueError):
        return False
    return meta.get("formal_input_panel") is not None


def _print_row(row: dict[str, Any]) -> None:
    if row.get("quality_mode") == "task_accuracy":
        _print_task_row(row)
    else:
        _print_formal_row(row)


def _fmt(value: Any, spec: str = ".4f") -> str:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return format(value, spec)
    return "n/a" if value is None else str(value)


def _print_formal_row(row: dict[str, Any]) -> None:
    """Human-readable summary of a formal L1/L2 row (the --json row holds every field)."""
    level = row.get("level", "")
    print("\n" + "=" * 64)
    print(
        f"  case        : {level}/{row.get('family')}/{row.get('problem_id')}/{row.get('case_id')}"
    )
    if row.get("device"):
        print(f"  device      : {row['device']}")
    if level == "l1":
        passed, total = row.get("num_passed_seeds"), row.get("num_scoring_seeds")
        print(f"  inputs      : {passed}/{total} private scoring seeds passed")
        for seed in row.get("seed_results") or []:
            print(
                f"    seed {seed.get('seed_ordinal')}: {seed.get('status')}"
                f"  speedup {_fmt(seed.get('raw_speedup'))}"
            )
    else:
        passed, total = row.get("num_passed_inputs"), row.get("num_scoring_inputs")
        print(f"  inputs      : {passed}/{total} source/depth inputs passed")
        for item in row.get("input_results") or []:
            limit = (item.get("int8_quality_reference") or {}).get(
                "effective_relative_l2"
            )
            print(
                f"    {item.get('source_id')} [{item.get('depth_role')}]: {item.get('status')}"
                f"  relative_l2 {_fmt((item.get('metrics') or {}).get('relative_l2'), '.6f')}"
                f" (limit {_fmt(limit, '.6f')})  speedup {_fmt(item.get('raw_score'))}"
            )
    print(f"  status      : {row.get('status')}")
    print(f"  speedup_score: {_fmt(row.get('speedup_score'))}")
    print("=" * 64)


def _print_task_row(row: dict[str, Any]) -> None:
    m = row["metrics"]
    print("\n" + "=" * 64)
    print(
        f"  case        : {row['level']}/{row['family']}/{row['problem_id']}/{row['case_id']}  (task_accuracy)"
    )
    print(f"  device      : {row['device']}")
    print(f"  tasks       : {', '.join(row.get('tasks', []))}")
    print(
        f"  baseline_metric: {m.get('baseline_metric'):.4f}"
        if m.get("baseline_metric") is not None
        else "  baseline_metric: n/a"
    )
    print(
        f"  candidate_metric: {m.get('candidate_metric'):.4f}"
        if m.get("candidate_metric") is not None
        else "  candidate_metric: n/a"
    )
    error = m.get("relative_metric_error")
    error_s = (
        f"{error:.4f}"
        if isinstance(error, (int, float)) and error == error and error != float("inf")
        else str(error)
    )
    thr = row.get("threshold")
    thr_s = f"{thr:.4f}" if isinstance(thr, (int, float)) else str(thr)
    print(f"  relative_error: {error_s}   (gate <= {thr_s})")
    ts = row.get("threshold_status")
    if ts == "overridden":
        print(
            f"  threshold   : {thr_s} (OVERRIDDEN for this run by a quality constraint; committed case unchanged)"
        )
    else:
        print(f"  threshold   : {thr_s} ({ts})")
    bl, cl = row["baseline_latency_ms"], row["candidate_latency_ms"]
    print(f"  baseline    : {bl:.4f} ms" if bl is not None else "  baseline    : n/a")
    print(f"  candidate   : {cl:.4f} ms" if cl is not None else "  candidate   : n/a")
    print(f"  status      : {row['status']}")
    if row.get("heldout_pass") is False:
        print(
            "  anti-cheat  : FAILED -> the candidate worker failed its integrity check; see contract_reason"
        )
    elif row.get("heldout_pass") is True:
        print("  anti-cheat  : passed")
    print(f"  raw_score   : {row['raw_score']:.4f}")
    print(f"  speedup_score: {row['speedup_score']:.4f}")
    print("=" * 64)


def _dispatch_contained(args) -> int:
    """Grade this one case inside a low-privilege subprocess, then print the row like the
    in-process path. Reconstructs the passthrough run_case flags so the inner (in-process) run_case
    honors them; the wrapper builds the inner command with no --contained, so it never
    re-dispatches. Classifies the three outcomes distinctly — a candidate verdict row is
    printed and its exit code mirrors the in-process convention; a BROKEN CASE re-raises loud; an
    INFRA failure exits
    with a distinct code and never fabricates a candidate ``failed`` row."""
    from kacobench.evaluation.grading.containment import grade_contained as _GC
    from kacobench.evaluation.grading.containment.grade_context import (
        ContainmentContext,
    )

    # Parent-side containment wiring (mode / caches / answer-roots / preflight) is built ONCE by the
    # shared context — the SAME helper run_suite uses, so the two paths never drift. (Single-case: one
    # context per invocation.)
    ctx = ContainmentContext.from_env(repo=str(_REPO_ROOT))
    if not ctx.attestable:
        print(
            "  [contained] dev-degraded / run-as-self (not attestable): no grading UID + nsjail "
            "configured (or non-Linux). Set KACO_GRADING_USER + KACO_RUNTIME_DIR + KACO_NSJAIL_BIN "
            "on a provisioned Linux host for official attestable grading.",
            file=sys.stderr,
        )

    # Passthrough flags the inner run_case must honor (mirrors the run_case() kwargs below).
    extra = ContainmentContext.overrides_to_argv(
        n_warmup=args.n_warmup,
        n_repeat=args.n_repeat,
    )
    if args.ablation_quality != "default":
        extra += ["--ablation-quality", args.ablation_quality]
    if args.l12_quality_constraint is not None:
        extra += ["--l12-quality-constraint", str(args.l12_quality_constraint)]
    if args.l3_quality_constraint is not None:
        extra += ["--l3-quality-constraint", str(args.l3_quality_constraint)]

    try:
        row = ctx.grade(
            args.case,
            args.submission,
            device=args.device,
            extra_run_case_args=extra,
            candidate_prep_timeout_s=args.candidate_prep_timeout_s,
        )
    except _GC.BrokenBaselineInSubprocess as exc:
        # A BROKEN CASE (author bug), not a candidate failure — fail loud, same class as the in-process
        # BrokenBaseline escaping run_case (run_suite marks a broken row).
        raise BrokenBaseline(str(exc)) from exc
    except _GC.InfraError as exc:
        # Broken RUN (containment/environment) — never scored as a candidate. Distinct exit code 2.
        print(f"[contained-grade INFRA ERROR] {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(_json_safe_row(row), indent=2, allow_nan=False))
    else:
        _print_row(row)
    return 0 if row.get("status") == "passed" else 1


def _json_safe_row(row: dict) -> dict:
    """Serialize a row to standard JSON (nan/inf -> string sentinels), matching main()'s --json path."""

    def _safe(v):
        if isinstance(v, float):
            if v != v:
                return "nan"
            if v == float("inf"):
                return "inf"
            if v == float("-inf"):
                return "-inf"
            return v
        if isinstance(v, dict):
            return {k: _safe(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_safe(x) for x in v]
        return v

    return _safe(row)


def _reexec_in_case_interpreter(case_dir: str) -> None:
    """Re-run this command under the case's own interpreter when it differs from the current one.

    Some L3 cases need the Transformers 4.46 environment (kacobench.runtime_env.case_python).
    Contained grading selects it inside the jail; this does the same for in-process grading, so
    ``kaco grade`` works for those cases in development mode too.
    """
    from kacobench import runtime_env

    if os.environ.get("KACO_CASE_INTERPRETER") == "1":
        return
    try:
        meta = json.loads((Path(case_dir) / "meta.json").read_text())
    except (OSError, ValueError):
        return  # the normal path reports an unreadable case
    target = runtime_env.case_python(meta, runtime_env.install_root())
    if (
        not target.is_file()
        or target.parent.parent.resolve() == Path(sys.prefix).resolve()
    ):
        return
    os.environ["KACO_CASE_INTERPRETER"] = "1"
    argv = [
        os.fspath(target),
        "-m",
        "kacobench.evaluation.grading.run_case",
        *sys.argv[1:],
    ]
    os.execv(argv[0], argv)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score one submission against one case folder."
    )
    parser.add_argument("--case", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--json", action="store_true", help="print the result row as JSON"
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=None,
        help="override the per-level warmup count (default: from LEVEL_TIMING)",
    )
    parser.add_argument(
        "--n-repeat",
        type=int,
        default=None,
        help="override the per-level repeat count (default: from LEVEL_TIMING)",
    )
    parser.add_argument(
        "--candidate-prep-timeout",
        type=float,
        default=None,
        dest="candidate_prep_timeout_s",
        help="wall-clock budget (seconds) for the candidate's UNTIMED preparation — "
        "submission import + SOLUTION(case_context) construction + the first warm-up call (which may trigger "
        "a lazy torch.compile). Exceeding it becomes ``failed`` (stored speedup 0; "
        "aggregate fallback 1), NOT an infra "
        "error. 0 disables it. Default per level (L1=120, L2=300, L3=1800). This bounds "
        "an unbounded solution constructor (e.g. an architecture search) that the relative "
        "candidate timeout — which only sees steady-state repeats — cannot.",
    )
    parser.add_argument(
        "--ablation-quality",
        choices=("default", "strict"),
        default="default",
        help=(
            "quality ablation: strict uses dtype-aware output equivalence for "
            "L1/L2 and allows no loss in the L3 task metric"
        ),
    )
    parser.add_argument(
        "--contained",
        action="store_true",
        help="grade INSIDE a low-privilege subprocess (nsjail + grading UID when the "
        "host is provisioned; run-as-self in dev): the full baseline+candidate "
        "scoring runs in ONE isolated process that cannot read the repo / other "
        "cases / .git.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="forbid all Hugging Face network fetches: the checkpoint/model, the "
        "tokenizer/image-processor helper, AND the eval dataset must ALL come "
        "from the local (gitignored) caches — a missing cache fails loud, never "
        "a silent download. Set automatically by the contained-grade wrapper "
        "(the grading UID has no network / no repo cache).",
    )
    # Internal: the contained-grade wrapper and the agent driver pass a dedicated result file.
    parser.add_argument("--result-file", default=None, help=argparse.SUPPRESS)
    add_quality_constraint_arguments(parser)
    args = parser.parse_args()
    if not args.contained:
        _reexec_in_case_interpreter(args.case)
    try:
        validate_quality_constraints(
            args.l12_quality_constraint,
            args.l3_quality_constraint,
            strict=args.ablation_quality == "strict",
        )
    except ValueError as exc:
        parser.error(str(exc))

    configure_repo_asset_paths(_REPO_ROOT)

    # Containment dispatch. --contained grades this one
    # case inside a low-privilege subprocess via the contained-grade wrapper. The wrapper builds the
    # INNER command without --contained, so the inner process never re-dispatches — there is no
    # recursion to guard against here.
    # Formal L1 and L2 run the candidate in their own isolated worker (official mode: grading
    # user inside nsjail) while the evaluator stays here; every other case is graded by the
    # whole-evaluator contained wrapper.
    if args.contained and not _grades_with_own_worker(args.case):
        return _dispatch_contained(args)

    # When invoked by the contained-grade wrapper, --result-file points at a dedicated result file:
    # the row (or a structured broken-baseline marker) is written THERE, and BrokenBaseline is
    # signaled by a dedicated EXIT CODE — so the wrapper never has to parse candidate-polluted stdout
    # nor grep stderr. stdout/stderr then carry only logs.
    _result_path = args.result_file

    try:
        row = run_case(
            args.case,
            args.submission,
            device=args.device,
            n_warmup=args.n_warmup,
            n_repeat=args.n_repeat,
            candidate_prep_timeout_s=args.candidate_prep_timeout_s,
            offline=args.offline,
            ablation_quality=args.ablation_quality,
            l12_quality_constraint=args.l12_quality_constraint,
            l3_quality_constraint=args.l3_quality_constraint,
        )
    except BrokenBaseline as exc:
        # A BROKEN CASE (author bug), not a candidate verdict. Under the wrapper, record it structured
        # and exit with the dedicated code EXIT_BROKEN_BASELINE so the parent classifies it without a
        # stderr string search; otherwise re-raise (the in-process/run_suite path treats it as broken).
        if _result_path:
            with open(_result_path, "w") as _rf:
                json.dump({"broken_baseline": True, "error": str(exc)[:4000]}, _rf)
            print(f"BrokenBaseline: {exc}", file=sys.stderr)
            return EXIT_BROKEN_BASELINE
        raise
    if _result_path:
        with open(_result_path, "w") as _rf:
            json.dump(_json_safe_row(row), _rf, allow_nan=False)
    if args.json:
        print(json.dumps(_json_safe_row(row), indent=2, allow_nan=False))
    else:
        _print_row(row)
    return 0 if row["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
