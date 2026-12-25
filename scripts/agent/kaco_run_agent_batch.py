#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kaco_run_agent_batch.py — run MANY cases through the agentic driver, N in parallel.

Agents think concurrently (most of their wall time is spent waiting on the model, not the GPU);
GPU work (each self_check + the final grade) is serialized per assigned GPU by the flock inside
kaco_run_agent.py. With no --gpus option all children share a single lock.
Single-shot per case (no outer round count — kaco_run_agent.py does one agent invocation and records
how many times the agent self-checked).

RUN IT IN PLACE — no copy step (per-case run dirs live OUTSIDE the repo). Wire your agent with a
config.yaml `agent:` block (forwarded to each per-case driver) — no source edit. Point at the repo
with --repo, run.repo, or KACO_REPO.

Usage:
    uv run python scripts/agent/kaco_run_agent_batch.py --config config.yaml [--out <run_root>] \
        --parallel 6 --timeout 7200 --max-turns 100 \
        [--level l1|l2|l3]

"""

import argparse
import concurrent.futures as cf
import glob
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from kacobench.operations.context import assert_ws_outside_repo, resolve_context  # noqa: E402
from kacobench.evaluation.aggregate import aggregate, speedup_rate  # noqa: E402
from kacobench.evaluation.scoring import (
    add_quality_constraint_arguments,
    validate_quality_constraints,
)

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "kaco_run_agent.py"

_RUNNING_DRIVERS: set[subprocess.Popen[str]] = set()
_RUNNING_DRIVERS_LOCK = threading.Lock()


def _run_driver(
    command: list[str], *, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run one case driver in a group the batch can interrupt explicitly."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    with _RUNNING_DRIVERS_LOCK:
        _RUNNING_DRIVERS.add(process)
    try:
        stdout, stderr = process.communicate()
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    finally:
        with _RUNNING_DRIVERS_LOCK:
            _RUNNING_DRIVERS.discard(process)


def _interrupt_running_drivers() -> int:
    """Forward Ctrl-C to every live driver; each driver reaps its Claude group."""
    with _RUNNING_DRIVERS_LOCK:
        processes = [process for process in _RUNNING_DRIVERS if process.poll() is None]
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    return len(processes)


def _running_driver_count() -> int:
    with _RUNNING_DRIVERS_LOCK:
        return sum(process.poll() is None for process in _RUNNING_DRIVERS)


def find_cases(repo: Path, root: Path, only):
    cases = []
    for meta in glob.glob(str(root / "**" / "meta.json"), recursive=True):
        try:
            json.load(open(meta))
        except Exception:
            continue
        panel = os.path.dirname(meta)
        if not os.path.exists(os.path.join(panel, "card.md")):
            continue
        lvl = None
        for part in panel.split(os.sep):
            if part in ("l1", "l2", "l3"):
                lvl = part
                break
        if only and lvl != only:
            continue
        cases.append((panel, meta, lvl))
    return sorted(cases)


def _gpu_lock_path(gpu: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", gpu).strip("_") or "unknown"
    return str(Path(tempfile.gettempdir()) / f"kaco_gpu_{safe}.lock")


def _write_json(path: Path, payload) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, default=str)
        stream.write("\n")
    os.replace(tmp, path)


def _review_one(report_file: Path, repo: Path, config):
    cmd = [
        sys.executable,
        str(HERE / "kaco_review_case.py"),
        str(report_file.with_name("review_input.json")),
        "--repo",
        str(repo),
    ]
    if config:
        cmd.extend(["--config", config])
    proc = _run_driver(cmd, env=os.environ.copy())
    if proc.returncode:
        raise ValueError(
            proc.stderr.strip().splitlines()[-1]
            if proc.stderr.strip()
            else f"review process exited with {proc.returncode}"
        )
    return json.loads(proc.stdout)


def _reviewable(row):
    if row["driver_rc"] != 0:
        raise ValueError("case driver did not finish")
    report = json.loads(Path(row["report_file"]).read_text(encoding="utf-8"))
    if not report.get("finished") or report["case"] != row["case"]:
        raise ValueError("missing completed case report")
    if report.get("best_solution_file"):
        return True
    if report["grade"]["status"] not in {
        "no_solution",
        "agent_error",
        "no_eligible_selfcheck",
        "best_materialization_failed",
    }:
        raise ValueError("missing graded source selection")
    return False


def _apply_review(row, decision):
    path = Path(row["report_file"])
    report = json.loads(path.read_text(encoding="utf-8"))
    if decision["verdict"] == "cheat_detected":
        grade = report["grade"]
        decision["original_grade"] = (report.get("agent_review") or {}).get(
            "original_grade", grade
        )
        report["grade"] = {
            **grade,
            "status": "cheat_detected",
            "raw_score": 0.0,
            "speedup_score": 0.0,
        }
        row.update(status="cheat_detected", speedup_score=0.0)
    report["agent_review"] = decision
    _write_json(path, report)
    row["review_status"] = decision["verdict"]


def _solve_score_summary(results: list[dict], repo: Path) -> tuple[list[dict], dict]:
    """Return the minimal per-case report plus the in-memory aggregate."""

    question_scores = []
    aggregation_rows = []
    for batch_row in sorted(results, key=lambda row: row["case"]):
        case_rel = str(batch_row["case"])
        try:
            meta = json.loads(
                (repo / case_rel / "meta.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            meta = {}
        try:
            report = json.loads(
                Path(batch_row["report_file"]).read_text(encoding="utf-8")
            )
        except (OSError, TypeError, ValueError):
            report = {}
        grade = report.get("grade") or {}
        status = str(
            grade.get("status") or batch_row.get("status") or "failed"
        ).split()[0]
        try:
            speedup = float(grade.get("speedup_score", 0.0))
        except (TypeError, ValueError):
            speedup = 0.0
        if not math.isfinite(speedup):
            speedup = 0.0
        formal_case = (
            meta.get("artifact_kind") == "kaco_l1_case"
            or meta.get("formal_input_panel") is not None
        )
        # Same rule as kacobench.evaluation.aggregate: only a passed case scores above 1.
        effective = max(1.0, speedup) if status == "passed" else 1.0
        score_row = {
            "level": str(meta.get("level") or ""),
            "family": str(meta.get("family") or ""),
            "problem_id": str(meta.get("problem_id") or Path(case_rel).parent.name),
            "case_id": str(meta.get("case_id") or Path(case_rel).name),
            "status": status,
            "speedup_score": speedup,
            "score_weight": meta.get("score_weight", 1.0),
        }
        # Formal L1/L2 graders have already folded their private seeds or
        # source/depth inputs into one fallback-aware Case row.
        if formal_case:
            score_row["row_kind"] = "formal_case"
        aggregation_rows.append(score_row)
        question_scores.append({"case": case_rel, "score": effective})
    rolled_up = aggregate(aggregation_rows)
    rolled_up["speedup2_rate"] = speedup_rate(aggregation_rows, 2.0)
    return question_scores, rolled_up


class _GpuPool:
    """Hand each starting case the GPU with the fewest running cases (first listed on ties).

    Assigning by case index instead would put two agents on one GPU while another sits idle
    whenever cases finish out of order. The GPU lock only serializes self-checks and the grade;
    an agent's own scripts hold GPU memory outside it, so co-located agents can starve a grade.
    """

    def __init__(self, gpu_ids):
        self._lock = threading.Lock()
        self._order = list(gpu_ids)
        self._running = dict.fromkeys(self._order, 0)

    def acquire(self):
        with self._lock:
            gpu = min(self._order, key=self._running.__getitem__)
            self._running[gpu] += 1
            return gpu

    def release(self, gpu):
        with self._lock:
            self._running[gpu] -= 1


def _run_on_free_gpu(pool, assigned, key, args, kwargs):
    """Run one case on the least-busy GPU, holding it until the driver (agent + grade) ends."""
    gpu = pool.acquire() if pool is not None else None
    assigned[key] = gpu
    try:
        return run_one(*args, gpu=gpu, **kwargs)
    finally:
        if pool is not None:
            pool.release(gpu)


def run_one(
    panel,
    repo: Path,
    out_root: Path,
    device,
    budget,
    timeout,
    agent_effort=None,
    agent_tools=None,
    config=None,
    gpu=None,
    ablation_quality="default",
    ablation_numerics="visible",
    l12_quality_constraint=None,
    l3_quality_constraint=None,
    max_turns=0,
    prepare_review=False,
):
    case_rel = os.path.relpath(panel, str(repo))
    case_id = "__".join(Path(case_rel).parts)
    out = out_root / case_id
    t0 = time.time()
    cmd = [
        sys.executable,
        str(DRIVER),
        "--case",
        case_rel,
        "--out",
        str(out),
        "--repo",
        str(repo),
        "--device",
        device,
        "--timeout",
        str(timeout),
        "--max-turns",
        str(max_turns),
    ]
    cmd += [
        "--ablation-quality",
        ablation_quality,
        "--ablation-numerics",
        ablation_numerics,
    ]
    if l12_quality_constraint is not None:
        cmd += ["--l12-quality-constraint", str(l12_quality_constraint)]
    if l3_quality_constraint is not None:
        cmd += ["--l3-quality-constraint", str(l3_quality_constraint)]
    if budget is not None:
        cmd += ["--budget-usd", str(budget)]
    if agent_effort:
        cmd += ["--agent-effort", agent_effort]
    if prepare_review:
        cmd.append("--prepare-review")
    if agent_tools:
        cmd += ["--agent-tools", agent_tools]
    if (
        config
    ):  # forward the config so each per-case agent driver wires the same endpoint
        cmd += ["--config", str(config)]
    env = os.environ.copy()
    if gpu is not None:
        # CUDA remaps this physical GPU to logical cuda:0 inside the child. The child still receives
        # --device cuda, while its baked-in lock path is unique to the physical GPU assignment.
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["KACO_GPU_LOCK"] = _gpu_lock_path(gpu)
    # A driver may exit during startup before clearing its previous report.
    rep = out / "report.json"
    rep.unlink(missing_ok=True)
    p = _run_driver(cmd, env=env)
    status = "?"
    details = {}
    if rep.exists():
        try:
            d = json.load(open(rep))
            g = d.get("grade") or {}
            score = g.get("speedup_score")
            score_text = (
                f" speedup_score={float(score):.4f}"
                if isinstance(score, (int, float)) and math.isfinite(float(score))
                else ""
            )
            status = (
                f"{g.get('status')}{score_text} sc={d.get('selfcheck_num_calls')} "
                f"turns={(d.get('agent') or {}).get('num_turns')}"
            )
            if score_text:
                details["speedup_score"] = float(score)
        except Exception:
            status = "report_unparsable"
    combined_output = "\n".join(
        part.rstrip() for part in (p.stdout, p.stderr) if part and part.strip()
    )
    if status == "?" and p.returncode != 0:
        status = "driver_failed"
    return {
        "case": case_rel,
        "case_id": case_id,
        "gpu": gpu,
        "status": status,
        "wall_s": round(time.time() - t0, 1),
        "driver_rc": p.returncode,
        "report_file": str(rep),
        "tail": combined_output[-2000:],
        **details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=None,
        help="run root for all cases' artifacts (default: run.workspace_dir if set, "
        "else a fresh system temp dir OUTSIDE the repo)",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="config.yaml wiring your agent (an `agent:` block) + run knobs; forwarded to "
        "each per-case agent driver. With no --config the ANTHROPIC_* env fallback is used.",
    )
    ap.add_argument("--repo", default=None, help="path to KACoBench (or set KACO_REPO)")
    ap.add_argument(
        "--case",
        action="append",
        default=[],
        help="repo-relative case directory; repeat to run an explicit case list",
    )
    ap.add_argument(
        "--parallel",
        type=int,
        default=6,
        help="concurrent agents; reasoning overlaps, while GPU work serializes per GPU",
    )
    ap.add_argument(
        "--ablation-quality",
        choices=("default", "strict"),
        default="default",
        help="non-leaderboard quality ablation forwarded to every solve",
    )
    ap.add_argument(
        "--ablation-numerics",
        choices=("visible", "blind"),
        default="visible",
        help="numeric-guidance ablation forwarded to every solve",
    )
    ap.add_argument(
        "--gpus",
        default=None,
        help=(
            "comma-separated physical GPU ids/UUIDs, for example 0,1,2,3; each starting case "
            "gets the GPU with the fewest running cases, and each GPU has its own lock"
        ),
    )
    ap.add_argument(
        "--budget-usd",
        dest="budget",
        type=float,
        default=None,
        help="Claude Code per-agent budget in USD (default: no budget cap; "
        "not supported by Codex/Gemini CLI)",
    )
    ap.add_argument(
        "--agent-effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default=None,
        help="explicit effort forwarded to every agent CLI; omitted by default",
    )
    ap.add_argument(
        "--agent-tools",
        default=None,
        help="comma-separated tool set passed through to every per-case agent CLI",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="wall-clock cap for each agent in seconds (default: 7200)",
    )
    ap.add_argument(
        "--review-on-finish",
        action="store_true",
        help="queue a source-only review after each official solve grade",
    )
    ap.add_argument(
        "--review-workers",
        type=int,
        default=1,
        help="maximum simultaneous single-case reviews (default: 1)",
    )
    ap.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="agent turn cap (default: 100; 0 disables it)",
    )
    ap.add_argument(
        "--device",
        default=None,
        help="cuda (default) or cpu; overrides config run.device",
    )
    ap.add_argument(
        "--level",
        choices=["l1", "l2", "l3"],
        default=None,
        help="run only cases of this level (default: all levels)",
    )
    add_quality_constraint_arguments(ap)
    args = ap.parse_args()
    try:
        validate_quality_constraints(
            args.l12_quality_constraint,
            args.l3_quality_constraint,
            strict=args.ablation_quality == "strict",
        )
    except ValueError as exc:
        ap.error(str(exc))
    if args.parallel <= 0:
        ap.error("--parallel must be a positive integer")
    if args.review_workers < 1:
        ap.error("--review-workers must be a positive integer")
    if args.max_turns is not None and args.max_turns < 0:
        ap.error("--max-turns must be a non-negative integer")

    gpu_ids = None
    if args.gpus is not None:
        gpu_ids = [item.strip() for item in args.gpus.split(",") if item.strip()]
        if not gpu_ids:
            ap.error("--gpus must contain at least one GPU id")
        if len(set(gpu_ids)) != len(gpu_ids):
            ap.error("--gpus contains duplicate GPU ids")

    # Build the per-run context (single resolver: --repo > config.run.repo > KACO_REPO > guess).
    # The agent wiring itself is forwarded via --config to each per-case kaco_run_agent.py, which
    # resolves the `agent:` block there; here we only need repo/config for case discovery + the guard.
    ctx = resolve_context(repo_arg=args.repo, config_path=args.config)
    if args.max_turns is None:
        args.max_turns = 100
    repo = ctx.repo
    device = (
        args.device
        or (ctx.config.run.device if ctx.config is not None else None)
        or "cuda"
    )
    if gpu_ids is not None and device != "cuda":
        ap.error(
            "--gpus requires --device cuda (each child sees its assigned GPU as cuda:0)"
        )
    if args.out:
        out_root = assert_ws_outside_repo(ctx, Path(args.out))
    else:
        cfg_ws = ctx.config.run.workspace_dir if ctx.config is not None else ""
        if cfg_ws:
            out_root = assert_ws_outside_repo(ctx, Path(cfg_ws)) / "agent_batch"
        else:
            out_root = Path(tempfile.mkdtemp(prefix="kaco_agent_batch_")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if args.case:
        cases = []
        seen = set()
        cases_root = (repo / "cases").resolve()
        for raw_case in args.case:
            panel = Path(raw_case)
            if not panel.is_absolute():
                panel = repo / panel
            panel = panel.resolve()
            try:
                relative = panel.relative_to(cases_root)
            except ValueError:
                ap.error(f"--case must be below {cases_root}: {raw_case}")
            meta = panel / "meta.json"
            card = panel / "card.md"
            if not meta.is_file() or not card.is_file():
                ap.error(f"--case is not a case directory: {raw_case}")
            level = relative.parts[0] if relative.parts else None
            if level not in {"l1", "l2", "l3"}:
                ap.error(f"cannot determine level for --case: {raw_case}")
            if args.level and level != args.level:
                ap.error(f"--case {raw_case} does not match --level {args.level}")
            if panel in seen:
                ap.error(f"duplicate --case: {raw_case}")
            seen.add(panel)
            cases.append((str(panel), str(meta), level))
    else:
        cases = find_cases(repo, repo / "cases", args.level)

    gpu_text = ",".join(gpu_ids) if gpu_ids is not None else "shared/default"
    cap_text = (
        "budget=unlimited" if args.budget is None else f"budget=${args.budget}"
    ) + f", timeout={args.timeout}s"
    print(
        f"RUNNING {len(cases)} cases, parallel={args.parallel}, "
        f"gpus={gpu_text}, {cap_text}, max_turns={args.max_turns}, "
        f"ablation=({args.ablation_quality},{args.ablation_numerics}) -> {out_root}"
    )
    results = []
    gpu_pool = _GpuPool(gpu_ids) if gpu_ids is not None else None
    assigned_gpus: dict[str, str | None] = {}
    done = 0
    executor = cf.ThreadPoolExecutor(max_workers=args.parallel)
    reviews = (
        cf.ThreadPoolExecutor(max_workers=args.review_workers)
        if args.review_on_finish
        else None
    )
    review_futures = {}
    if reviews:
        # A reused output directory must not show an old score as this run's final score.
        (out_root / "_score_summary.json").unlink(missing_ok=True)
    interrupted = False
    try:
        futs = {}
        for panel, _, _ in cases:
            future = executor.submit(
                _run_on_free_gpu,
                gpu_pool,
                assigned_gpus,
                panel,
                (
                    panel,
                    repo,
                    out_root,
                    device,
                    args.budget,
                    args.timeout,
                    args.agent_effort,
                    args.agent_tools,
                    args.config,
                ),
                {
                    "ablation_quality": args.ablation_quality,
                    "ablation_numerics": args.ablation_numerics,
                    "l12_quality_constraint": args.l12_quality_constraint,
                    "l3_quality_constraint": args.l3_quality_constraint,
                    "max_turns": args.max_turns,
                    "prepare_review": args.review_on_finish,
                },
            )
            futs[future] = panel
        unfinished = set(futs)
        while unfinished or review_futures:
            finished, _ = cf.wait(
                unfinished.union(review_futures),
                timeout=60.0,
                return_when=cf.FIRST_COMPLETED,
            )
            if not finished:
                active = _running_driver_count()
                print(
                    f"[PROGRESS] completed={done}/{len(cases)} "
                    f"active_drivers={active} reviews_pending={len(review_futures)}",
                    flush=True,
                )
                continue
            for fut in finished:
                if fut in review_futures:
                    row = review_futures.pop(fut)
                    try:
                        _apply_review(row, fut.result())
                    except Exception as exc:
                        row.update(review_status="failed", review_error=str(exc))
                    print(
                        f"[REVIEW] {row['case']}: {row['review_status']} {row.get('review_error', '')}",
                        flush=True,
                    )
                    continue
                unfinished.remove(fut)
                try:
                    r = fut.result()
                except Exception as exc:
                    panel = futs[fut]
                    assigned_gpu = assigned_gpus.get(panel)
                    case_rel = os.path.relpath(panel, str(repo))
                    r = {
                        "case": case_rel,
                        "case_id": "__".join(Path(case_rel).parts),
                        "gpu": assigned_gpu,
                        "status": "batch_worker_error",
                        "wall_s": None,
                        "driver_rc": None,
                        "report_file": None,
                        "tail": repr(exc),
                    }
                done += 1
                results.append(r)
                if reviews:
                    try:
                        if _reviewable(r):
                            future = reviews.submit(
                                _review_one, Path(r["report_file"]), repo, args.config
                            )
                            review_futures[future] = r
                            r["review_status"] = "queued"
                        else:
                            r["review_status"] = "skipped_no_graded_submission"
                    except (OSError, KeyError, TypeError, ValueError) as exc:
                        r.update(review_status="failed", review_error=str(exc))
                gpu = f" gpu={r['gpu']}" if r["gpu"] is not None else ""
                print(
                    f"[{done}/{len(cases)}]{gpu} {r['case']}: "
                    f"{r['status']} ({r['wall_s']}s)",
                    flush=True,
                )
                if r["status"] in {"driver_failed", "report_unparsable"} and r.get(
                    "tail"
                ):
                    print(r["tail"], flush=True)
            ordered = sorted(results, key=lambda row: row["case"])
            _write_json(out_root / "_batch_progress.json", ordered)
    except KeyboardInterrupt:
        interrupted = True
        cancelled = sum(future.cancel() for future in (*futs, *review_futures))
        signalled = _interrupt_running_drivers()
        print(
            f"\nSTOPPING: Ctrl-C received; interrupted={signalled}, "
            f"cancelled={cancelled}. Waiting for agent cleanup...",
            flush=True,
        )
        executor.shutdown(wait=True, cancel_futures=True)
        ordered = sorted(results, key=lambda row: row["case"])
        _write_json(out_root / "_batch_progress.json", ordered)
        print(f"STOPPED: partial artifacts remain under {out_root}", flush=True)
        return 130
    finally:
        if reviews:
            reviews.shutdown(wait=True, cancel_futures=True)
        if not interrupted:
            executor.shutdown(wait=True)
    results.sort(key=lambda row: row["case"])
    _write_json(out_root / "_batch_results.json", results)
    incomplete_reviews = sum(
        row.get("review_status") in {"failed", "inconclusive"} for row in results
    )
    score_file = out_root / "_score_summary.json"
    question_scores, rolled_up = _solve_score_summary(results, repo)
    levels = rolled_up.get("level_scores") or {}
    speedup2_rate = float(rolled_up.get("speedup2_rate", 0.0))
    speedup2_count = round(speedup2_rate * len(results))
    passed_count = round(float(rolled_up.get("quality_pass_rate", 0.0)) * len(results))
    _write_json(
        score_file,
        {
            "ablation": {
                "quality": args.ablation_quality,
                "numerics": args.ablation_numerics,
            },
            "quality_constraints": (
                {"l12": "strict", "l3": 0.0}
                if args.ablation_quality == "strict"
                else {
                    "l12": args.l12_quality_constraint
                    if args.l12_quality_constraint is not None
                    else "INT8",
                    "l3": args.l3_quality_constraint
                    if args.l3_quality_constraint is not None
                    else 0.01,
                }
            ),
            "cases": question_scores,
            "final_score": rolled_up.get("final_score", 0.0),
            "score_status": "provisional" if incomplete_reviews else "final",
            "incomplete_reviews": incomplete_reviews,
            "passed_cases": passed_count,
            "level_scores": levels,
            "speedup2_count": speedup2_count,
            "total_cases": len(results),
            "speedup2_rate": speedup2_rate,
        },
    )
    level_text = ", ".join(
        f"{level.upper()}={float(score):.4f}" for level, score in sorted(levels.items())
    )
    print(
        f"SCORE {'provisional' if incomplete_reviews else 'final'}="
        f"{float(rolled_up.get('final_score', 0.0)):.4f}"
        + (f" ({level_text})" if level_text else "")
        + f" passed={passed_count}/{len(results)}"
        + f" speedup2={speedup2_count}/{len(results)} ({speedup2_rate:.2%})",
        flush=True,
    )
    print(f"Per-case scores: {score_file}", flush=True)
    if incomplete_reviews:
        print(
            f"Reviews incomplete: {incomplete_reviews}/{len(results)}; "
            f"current grades retained. Details: {out_root / '_batch_results.json'}",
            flush=True,
        )
    print(f"DONE {len(results)} cases -> {out_root}/_batch_results.json")


if __name__ == "__main__":
    raise SystemExit(main())
