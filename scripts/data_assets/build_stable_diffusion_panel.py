#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the Stable Diffusion scoring panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DATASET_KEY = "coco_t2i_clipscore"
SOURCE_KEY = "coco_caption_panels"
QUARTILE_CUTS = (9, 10, 11)


def _read_jsonl(path: Path, expected_rows: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != expected_rows:
        raise ValueError(f"unexpected JSONL shape: {path}")
    return rows


def _paired(
    inputs: list[dict[str, Any]], references: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    result = []
    for item, reference in zip(inputs, references, strict=True):
        if item["sample_id"] != reference["sample_id"]:
            raise ValueError("V5 source input/reference identity differs")
        result.append((item, reference))
    return result


def _quartile(prompt: str) -> int:
    length = len(prompt.split())
    return sum(length > cut for cut in QUARTILE_CUTS)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    payload = b"".join(
        json.dumps(
            row, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        + b"\n"
        for row in rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "path": path.name,
        "rows": len(rows),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def freeze(source_root: Path, output_root: Path) -> dict[str, Any]:
    scoring = _paired(
        _read_jsonl(source_root / "t2i_inputs.jsonl", 256),
        _read_jsonl(source_root / "t2i_references.jsonl", 256),
    )
    groups: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {
        index: [] for index in range(4)
    }
    for pair in scoring:
        groups[_quartile(str(pair[0]["prompt"]))].append(pair)
    if any(len(groups[index]) != 64 for index in range(4)):
        raise ValueError("V5 source panel no longer has 64 rows per quartile")
    selected = [pair for index in range(4) for pair in groups[index]]

    scoring_input = _write_jsonl(
        output_root / "scoring_inputs.jsonl", [dict(pair[0]) for pair in selected]
    )
    scoring_reference = _write_jsonl(
        output_root / "evaluator_only" / "scoring_references.jsonl",
        [dict(pair[1]) for pair in selected],
    )
    scoring_reference["path"] = "evaluator_only/scoring_references.jsonl"
    scoring_reference["evaluator_only"] = True

    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "slot_id": "V5",
        "status": "PASS_FROZEN",
        "source": {
            "dataset_key": SOURCE_KEY,
            "scoring_rows": 256,
        },
        "scoring": {
            "source_split": "COCO val2017 captions",
            "selection": (
                "existing frozen source order; whitespace-token quartiles cuts [9,10,11]; "
                "all 64 rows per quartile; concatenate quartiles 0,1,2,3"
            ),
            "length_quartile_cuts": list(QUARTILE_CUTS),
            "rows_per_quartile": [64, 64, 64, 64],
            "selected_rows": 256,
            "input": scoring_input,
            "reference": scoring_reference,
            "metric": "mean CLIPScore",
        },
        "privacy": {
            "input_and_reference_files_separate": True,
            "private_generation_seed_evaluator_only": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(args.source_root, args.output_root)
    payload = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    )
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(payload, encoding="utf-8")
    (args.output_root / "manifest.json").write_text(payload, encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
