#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Single-purpose L2 driver used by ``scripts/prepare_l2_inputs.sh``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.pipeline import run_materialization  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=ROOT / "assets",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="repeatable L3 source slot, e.g. B3",
    )
    parser.add_argument(
        "--package",
        action="append",
        default=[],
        help="repeatable formal source package id",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--json", action="store_true", help="print the complete machine-readable report"
    )
    parser.add_argument(
        "--panel-purpose",
        choices=("grader", "self_check"),
        default="grader",
        help="grader creates shallow/middle/deep; self_check creates one real alternate-row input",
    )
    args = parser.parse_args()
    progress = None if args.json else lambda message: print(message, flush=True)
    cache_root = args.cache_root.resolve()
    asset_root = args.asset_root or cache_root / (
        "materialized_l2_self_check"
        if args.panel_purpose == "self_check"
        else "materialized_l2"
    )
    report = run_materialization(
        repo_root=ROOT,
        asset_root=asset_root.resolve(),
        cache_root=cache_root,
        device=args.device,
        selected_sources=args.source,
        selected_packages=args.package,
        dry_run=args.dry_run,
        panel_purpose=args.panel_purpose,
        progress=progress,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        counts: dict[str, int] = {}
        for row in report.get("results", []):
            status = str(row.get("status", "UNKNOWN"))
            counts[status] = counts.get(status, 0) + 1
        summary = (
            ", ".join(
                f"{status.lower()}={count}" for status, count in sorted(counts.items())
            )
            or "no package changes"
        )
        print(f"[DONE] selected={report['selected_package_count']}; {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
