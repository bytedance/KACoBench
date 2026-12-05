#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kaco_agent_report.py — aggregate agentic run dirs into a summary.

Reads every report.json under the given run dirs and reports, per level and overall:
  - status breakdown (passed / failed / cheat_suspected / quality_failed / no_solution / ...)
  - pass rate
  - self_check call stats (mean/median calls per case) — the iteration measure
  - agent turns + cost stats + exit-reason breakdown
  - per-case one-liners (--table)

Usage:
    python kaco_agent_report.py <run_root> [more dirs...] [--md OUT.md] [--table] [--repo PATH]
"""

import argparse
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path


def _fmt_score(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def load_reports(dirs):
    reps = []
    for d in dirs:
        for r in glob.glob(os.path.join(d, "**", "report.json"), recursive=True):
            try:
                reps.append(json.load(open(r)))
            except Exception:
                pass
    return reps


def level_of(case):
    for p in str(case).split("/"):
        if p in ("l1", "l2", "l3"):
            return p
    head = str(case).split("__")[0].split("/")[-1]
    return head if head in ("l1", "l2", "l3") else "?"


def exit_reason(report):
    """Prefer harness-enforced stops, while retaining Claude's subtype on natural exits."""
    stop = report.get("stop_reason")
    agent = report.get("agent") or {}
    if stop and stop != "agent_exit":
        return stop
    return (
        agent.get("subtype")
        or (agent.get("parse_error") and "killed_no_json")
        or stop
        or "?"
    )


def summarize(reps):
    by_lvl = {}
    for r in reps:
        by_lvl.setdefault(level_of(r.get("case", "")), []).append(r)
    lines = []
    all_status = {}
    for lvl in sorted(by_lvl):
        rs = by_lvl[lvl]
        status, sc_calls, turns, costs, exits = {}, [], [], [], {}
        for r in rs:
            g = r.get("grade") or {}
            s = g.get("status", "no_grade")
            status[s] = status.get(s, 0) + 1
            all_status[s] = all_status.get(s, 0) + 1
            if r.get("selfcheck_num_calls") is not None:
                sc_calls.append(r["selfcheck_num_calls"])
            ag = r.get("agent") or {}
            if isinstance(ag.get("num_turns"), int):
                turns.append(ag["num_turns"])
            if isinstance(ag.get("total_cost_usd"), (int, float)):
                costs.append(ag["total_cost_usd"])
            ex = exit_reason(r)
            exits[ex] = exits.get(ex, 0) + 1
        n = len(rs)
        passed = status.get("passed", 0)
        lines.append(f"\n## {lvl.upper()}  ({n} cases)")
        lines.append(f"- **pass rate: {passed}/{n} = {100 * passed / n:.0f}%**")
        lines.append(f"- status: {json.dumps(status)}")
        if sc_calls:
            lines.append(
                f"- self_check calls/case: mean {st.mean(sc_calls):.1f}, "
                f"median {int(st.median(sc_calls))}, max {max(sc_calls)}"
            )
        if turns:
            lines.append(
                f"- agent turns/case: mean {st.mean(turns):.0f}, "
                f"median {int(st.median(turns))}, max {max(turns)}"
            )
        if costs:
            lines.append(
                f"- cost/case: mean ${st.mean(costs):.2f}, total ${sum(costs):.2f}"
            )
        lines.append(f"- exit reasons: {json.dumps(exits)}")
    total = len(reps)
    tp = all_status.get("passed", 0)
    speedup2_count = sum(
        (r.get("grade") or {}).get("status") == "passed"
        and isinstance((r.get("grade") or {}).get("speedup_score"), (int, float))
        and (r.get("grade") or {}).get("speedup_score") >= 2.0
        for r in reps
    )
    header = [
        f"# Agentic run summary — {total} cases",
        f"**overall passed: {tp}/{total} = {100 * tp / total:.0f}%**"
        if total
        else "no cases",
        (
            f"**speedup2: {speedup2_count}/{total} = {100 * speedup2_count / total:.2f}%**"
            if total
            else "speedup2: 0/0 = 0.00%"
        ),
        f"overall status: {json.dumps(all_status)}",
    ]
    return "\n".join(header + lines)


def per_case_table(reps, repo_prefix):
    rows = [
        "",
        "## Per-case",
        "| case | grade | score | sc | turns | cost | exit |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(reps, key=lambda x: str(x.get("case"))):
        g = r.get("grade") or {}
        ag = r.get("agent") or {}
        case = str(r.get("case", "?"))
        if repo_prefix and case.startswith(repo_prefix):
            case = case[len(repo_prefix) :]
        case = case.replace("cases/", "", 1)
        row_exit_reason = exit_reason(r)
        rows.append(
            f"| {case} | {g.get('status')} | {_fmt_score(g.get('speedup_score'))} | "
            f"{r.get('selfcheck_num_calls')} | {ag.get('num_turns')} | "
            f"{ag.get('total_cost_usd')} | "
            f"{row_exit_reason} |"
        )
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--md", default=None, help="also write the report to this file")
    ap.add_argument(
        "--table", action="store_true", help="append a per-case table to the summary"
    )
    ap.add_argument(
        "--repo",
        default=os.environ.get("KACO_REPO", ""),
        help="repo path to strip from case labels (or set KACO_REPO)",
    )
    args = ap.parse_args()
    reps = load_reports(args.dirs)
    # normalize the repo prefix (so per-case labels are repo-relative regardless of where it lives)
    repo_prefix = ""
    if args.repo:
        repo_prefix = str(Path(args.repo).resolve()).rstrip("/") + "/"
    out = summarize(reps)
    if args.table:
        out += "\n" + per_case_table(reps, repo_prefix)
    print(out)
    if args.md:
        open(args.md, "w").write(out)
        print(f"\nwritten -> {args.md}", file=sys.stderr)


if __name__ == "__main__":
    main()
