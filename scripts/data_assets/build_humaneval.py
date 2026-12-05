#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Freeze the official HumanEval 164-task scoring panel."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.recipes import load_recipe
from kacobench.data_assets.manifest import (
    AssetError,
    canonical_json_bytes,
    download_verified_file,
    write_atomic,
    write_jsonl,
)  # noqa: E402


_RECIPE = load_recipe("humaneval")
REPOSITORY = _RECIPE["repository"]
REVISION = _RECIPE["revision"]
FILES = _RECIPE["files"]
DECODED_BYTES = 214_438
DECODED_SHA256 = "1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2"
ROWS = 164
_TASK_RE = re.compile(r"^HumanEval/([0-9]+)$", re.ASCII)
_ENTRY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$", re.ASCII)


def _url(record: dict) -> str:
    return f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{record['source_path']}"


def _stage(output_root: Path) -> Path:
    destination = output_root / "_sources" / f"humaneval_{REVISION}"
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = destination / name
        download_verified_file(url=_url(expected), target=target)
    return destination


def _strict_json(line: bytes, line_number: int) -> dict:
    value = json.loads(line.decode("utf-8"))
    if type(value) is not dict or set(value) != {
        "task_id",
        "prompt",
        "entry_point",
        "canonical_solution",
        "test",
    }:
        raise AssetError(f"HumanEval line {line_number} schema drifted")
    if any(type(value[key]) is not str or not value[key] for key in value):
        raise AssetError(
            f"HumanEval line {line_number} contains an empty or non-string field"
        )
    match = _TASK_RE.fullmatch(value["task_id"])
    if (
        match is None
        or int(match.group(1)) != line_number - 1
        or _ENTRY_RE.fullmatch(value["entry_point"]) is None
    ):
        raise AssetError(f"HumanEval line {line_number} identity drifted")
    return value


def build(output_root: Path, source_root: Path | None = None) -> dict:
    source = _stage(source_root or output_root)
    decoded = gzip.decompress((source / "HumanEval.jsonl.gz").read_bytes())
    rows = [
        _strict_json(line, index) for index, line in enumerate(decoded.splitlines(), 1)
    ]
    if len(rows) != ROWS:
        raise AssetError("HumanEval task universe drifted")
    inputs = []
    references = []
    for row in rows:
        sample_id = (
            "humaneval_"
            + hashlib.sha256(
                f"humaneval-v1:{row['task_id']}".encode("ascii")
            ).hexdigest()[:32]
        )
        inputs.append({"sample_id": sample_id, "prompt": row["prompt"]})
        references.append(
            {
                "sample_id": sample_id,
                "entry_point": row["entry_point"],
                "canonical_solution": row["canonical_solution"],
                "test": row["test"],
            }
        )
    processed = output_root / "humaneval_official_164"
    input_path = processed / "humaneval_inputs.jsonl"
    reference_path = processed / "humaneval_references.jsonl"
    n1, sha1, bytes1 = write_jsonl(input_path, inputs)
    n2, sha2, bytes2 = write_jsonl(reference_path, references)
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": "humaneval_official_164",
        "source": {
            "repository": f"https://github.com/{REPOSITORY}",
            "revision": REVISION,
            "split": "official complete HumanEval.jsonl.gz",
            "files": [
                {"path": name, "url": _url(FILES[name]), **FILES[name]}
                for name in sorted(FILES)
            ],
            "decoded_jsonl": {"bytes": DECODED_BYTES, "sha256": DECODED_SHA256},
        },
        "proxy": {
            "selection": "source indices 35 through 42, excluded from formal scoring",
            "selected_rows": 8,
            "formal_candidate_mount": False,
        },
        "scoring": {
            "selection": "all official tasks except source indices 35 through 42",
            "selected_rows": n1 - 8,
            "candidate_visible_fields": ["current Python function prompt only"],
            "evaluator_only_fields": [
                "tests",
                "canonical solution",
                "entry point",
                "sample identity",
                "future tasks",
            ],
            "metric": "pass@1 under greedy single-sample generation",
            "input": {
                "path": input_path.name,
                "rows": n1,
                "bytes": bytes1,
                "sha256": sha1,
                "contains_tests": False,
            },
            "reference": {
                "path": reference_path.name,
                "rows": n2,
                "bytes": bytes2,
                "sha256": sha2,
                "evaluator_only": True,
            },
        },
        "execution": {
            "candidate_generation_and_test_execution_separate": True,
            "untrusted_code_requires_existing_isolated_executor": True,
            "metric_recipe_public": True,
        },
        "license": {
            "spdx": "MIT",
            "verified_from_pinned_repository_license": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    payload = canonical_json_bytes(build(args.output_root, args.source_root))
    if args.manifest_output:
        write_atomic(args.manifest_output, payload)
    write_atomic(args.output_root / "humaneval_official_164" / "manifest.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
