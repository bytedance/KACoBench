# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Verify prepared L2 panel packages declared by the current cases.

Prepare both input purposes with `scripts/prepare_l2_inputs.sh <asset-root>`.
Use `make verify-inputs` to independently recheck existing grader packages.
This command validates existing packages; it does not download or copy weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CASES_ROOT = _REPO_ROOT / "cases"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _iter_prepared_cases():
    for meta_path in sorted((_CASES_ROOT / "l2").rglob("meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta.get("formal_input_panel"), dict):
            yield meta_path.parent, meta


def _verify(meta: dict) -> tuple[bool, list[str]]:
    from scripts.l2_inputs.pipeline import (
        PackageDeclaration,
        is_valid_skip,
    )
    from scripts.l2_inputs.routes import source_slot

    problems = []
    asset_root = _REPO_ROOT / "assets/materialized_l2"
    for record in meta["formal_input_panel"]["source_packages"]:
        declaration = PackageDeclaration(
            package_id=record["asset_package"],
            source_id=record["source_id"],
            source_slot=source_slot(record["source_id"]),
            family=meta["family"],
            case_id=meta["problem_id"],
            input_id=meta["case_id"],
        )
        ok, reason = is_valid_skip(asset_root, declaration)
        if not ok:
            problems.append(f"package={declaration.package_id!r}: {reason}")
    return not problems, problems


def _verify_one(folder: Path, meta: dict) -> str:
    rel = folder.relative_to(_REPO_ROOT)
    ok, problems = _verify(meta)
    if ok:
        return f"  OK    {rel}  (formal-input panel packages verified)"
    return f"  FAIL  {rel}\n        - " + "\n        - ".join(problems)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify prepared L2 panel packages.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--all", action="store_true", help="verify every case with prepared L2 inputs"
    )
    g.add_argument("--case", help="path to a single case folder")
    args = ap.parse_args()

    if args.case:
        folder = Path(args.case).resolve()
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta.get("formal_input_panel"), dict):
            print(f"  SKIP  {folder} has no prepared L2 inputs to verify.")
            return 0
        cases = [(folder, meta)]
    else:
        cases = list(_iter_prepared_cases())

    print(f"verifying {len(cases)} L2 case(s):\n")
    n_ok = n_bad = 0
    for folder, meta in cases:
        line = _verify_one(folder, meta)
        print(line)
        if line.lstrip().startswith("OK"):
            n_ok += 1
        else:
            n_bad += 1

    print(f"\n{n_ok} ok, {n_bad} need attention.")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
