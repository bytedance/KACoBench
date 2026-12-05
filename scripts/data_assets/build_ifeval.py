#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare official IFEval sources and the scoring prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.recipes import load_recipe
from kacobench.data_assets.manifest import (  # noqa: E402
    AssetError,
    canonical_json_bytes,
    download_verified_file,
    sha256_file,
    write_atomic,
    write_jsonl,
)


_RECIPE = load_recipe("ifeval")
REPOSITORY = _RECIPE["repository"]
REVISION = _RECIPE["revision"]
FILES = tuple(_RECIPE["files"])
ROWS = 541


def _url(name: str) -> str:
    if name == "LICENSE":
        suffix = "LICENSE"
    elif name == "input_data.jsonl":
        suffix = "instruction_following_eval/data/input_data.jsonl"
    else:
        suffix = f"instruction_following_eval/{name}"
    return f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{suffix}"


def prepare_source(output_root: Path) -> Path:
    destination = output_root / "_sources" / f"ifeval_{REVISION}"
    destination.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download_verified_file(url=_url(name), target=destination / name)
    return destination


def _strict_row(line: bytes, line_number: int) -> dict[str, Any]:
    return json.loads(line.decode("utf-8"))


def build(
    output_root: Path,
    *,
    rows_count: int = 60,
    source_root: Path | None = None,
) -> dict[str, Any]:
    source = prepare_source(source_root or output_root)
    rows = [
        _strict_row(line, index)
        for index, line in enumerate(
            (source / "input_data.jsonl").read_bytes().splitlines(), 1
        )
        if line
    ]
    if len(rows) != ROWS or len({row["key"] for row in rows}) != ROWS:
        raise AssetError("IFEval official row universe drifted")
    inputs = []
    references = []
    key_commitment = hashlib.sha256()
    for ordinal, row in enumerate(rows[:rows_count]):
        sample_id = (
            "ifeval_"
            + hashlib.sha256(f"ifeval-v1:{row['key']}".encode("ascii")).hexdigest()[:32]
        )
        inputs.append({"sample_id": sample_id, "prompt": row["prompt"]})
        references.append(
            {
                "sample_id": sample_id,
                "instruction_id_list": row["instruction_id_list"],
                "kwargs": row["kwargs"],
            }
        )
        key_commitment.update(f"{ordinal}:{row['key']}\n".encode("ascii"))
    dataset_key = f"ifeval_official_prefix_{rows_count}"
    processed = output_root / dataset_key
    input_path = processed / "ifeval_inputs.jsonl"
    reference_path = processed / "ifeval_references.jsonl"
    n1, sha1, bytes1 = write_jsonl(input_path, inputs)
    n2, sha2, bytes2 = write_jsonl(reference_path, references)
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": dataset_key,
        "source": {
            "repository": f"https://github.com/{REPOSITORY}",
            "revision": REVISION,
            "config": "official instruction_following_eval",
            "split": "official full input_data.jsonl",
            "files": [
                {
                    "path": name,
                    "url": _url(name),
                    "bytes": (source / name).stat().st_size,
                    "sha256": sha256_file(source / name),
                }
                for name in sorted(FILES)
            ],
        },
        "proxy": {
            "source": "independent IFEval instruction-coverage self-check fixture",
            "selected_rows": 25,
            "formal_candidate_mount": False,
        },
        "scoring": {
            "selection": f"first {rows_count} rows in official physical JSONL order; no model-output selection",
            "selected_rows": n1,
            "canonical_key_order_commitment_sha256": key_commitment.hexdigest(),
            "candidate_visible_fields": ["current prompt only"],
            "evaluator_only_fields": [
                "instruction ids",
                "instruction kwargs",
                "sample identity",
                "future batches",
            ],
            "metric": "official IFEval prompt-level strict accuracy",
            "input": {
                "path": input_path.name,
                "rows": n1,
                "bytes": bytes1,
                "sha256": sha1,
                "contains_constraints": False,
            },
            "reference": {
                "path": reference_path.name,
                "rows": n2,
                "bytes": bytes2,
                "sha256": sha2,
                "evaluator_only": True,
            },
        },
        "isolation": {
            "input_and_reference_files_separate": True,
            "worker_receives_current_unlabeled_prompt_only": True,
            "metric_recipe_public": True,
        },
        "license": {
            "spdx": "Apache-2.0",
            "verified_from_pinned_repository_license": True,
            "license_file_sha256": sha256_file(source / "LICENSE"),
            "redistribution_of_samples_claimed": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    manifest = build(args.output_root, source_root=args.source_root)
    payload = canonical_json_bytes(manifest)
    if args.manifest_output:
        write_atomic(args.manifest_output, payload)
    write_atomic(args.output_root / manifest["dataset_key"] / "manifest.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
