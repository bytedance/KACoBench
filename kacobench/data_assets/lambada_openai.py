# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Pinned LAMBADA OpenAI English full test panel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, download_verified_file, write_jsonl


DATASET_KEY = "lambada_openai_test_full_5153"

_RECIPE = load_recipe("lambada")
REVISION = _RECIPE["revision"]
SOURCE = _RECIPE["source"]
README_BYTES = 5_474
README_SHA256 = "2a7f96fbf8fa6859e3d0dd1bb165611b57319b21b7ac442b6a1e1a53410f51f9"
BASE_URL = _RECIPE["base_url"]
_TARGET_RE = re.compile(r"\S+\Z", re.UNICODE)


def download_sources(root: Path) -> None:
    download_verified_file(
        url=BASE_URL + "data/lambada_test.jsonl",
        target=root / SOURCE["path"],
    )
    download_verified_file(
        url=BASE_URL + "README.md",
        target=root / "README.md",
    )


def parse_source(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for index, line in enumerate(handle):
            text = json.loads(line)["text"]
            match = _TARGET_RE.search(text)
            if match is None or match.start() == 0 or not text[: match.start()].strip():
                raise AssetError(f"LAMBADA row {index} has no context/target split")
            target = match.group(0)
            context = text[: match.start()]
            row_id = (
                "lambada_"
                + hashlib.sha256(
                    f"{index}|{hashlib.sha256(text.encode('utf-8')).hexdigest()}".encode(
                        "ascii"
                    )
                ).hexdigest()[:24]
            )
            rows.append({"row_id": row_id, "context": context, "target": target})
    if len(rows) != 5_153:
        raise AssetError("LAMBADA row count drifted")
    return rows


def process_source(source_root: Path, output_root: Path) -> dict[str, Any]:
    rows = parse_source(source_root / SOURCE["path"])
    inputs = [{"row_id": row["row_id"], "context": row["context"]} for row in rows]
    references = [{"row_id": row["row_id"], "target": row["target"]} for row in rows]
    i_n, i_sha, i_b = write_jsonl(output_root / "lambada_inputs.jsonl", inputs)
    r_n, r_sha, r_b = write_jsonl(output_root / "lambada_references.jsonl", references)
    return {
        "input": {
            "relative_path": "lambada_inputs.jsonl",
            "rows": i_n,
            "bytes": i_b,
            "sha256": i_sha,
            "contains_labels": False,
        },
        "reference": {
            "relative_path": "lambada_references.jsonl",
            "rows": r_n,
            "bytes": r_b,
            "sha256": r_sha,
            "evaluator_only": True,
        },
        "statistics": {
            "minimum_context_characters": min(len(row["context"]) for row in rows),
            "maximum_context_characters": max(len(row["context"]) for row in rows),
            "maximum_target_characters": max(len(row["target"]) for row in rows),
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "source": {
            "repository": "EleutherAI/lambada_openai",
            "revision": REVISION,
            "config": "default",
            "available_split": "test",
            "file": {**SOURCE, "url": BASE_URL + "data/lambada_test.jsonl"},
            "dataset_card": {
                "path": "README.md",
                "bytes": README_BYTES,
                "sha256": README_SHA256,
                "url": BASE_URL + "README.md",
            },
        },
        "license": {"dataset_card_spdx": "MIT"},
        "selection": {
            "scoring": "exclude the first 128 public rows; score the remaining 5,025 in source order",
            "sampled": False,
            "seed": None,
        },
        "proxy": {
            "source_split": "test",
            "selected_rows": 128,
            "formal_candidate_mount": False,
            "selection": "first 128 rows, excluded from formal scoring",
        },
        "scoring": {
            "source_split": "test",
            "selected_rows": 5_025,
            "candidate_visible_fields": [
                "current opaque row_id",
                "current context ending immediately before the final non-whitespace token",
            ],
            "evaluator_only_fields": [
                "final target token",
                "panel identity/order",
                "future batches",
            ],
            "metric": "exact match of the generated final word after the frozen output normalization",
        },
        "processed": processed,
        "privacy": {
            "input_and_reference_files_are_separate": True,
            "manifest_contains_contexts_targets_or_row_ids": False,
        },
        "safe_decode": {
            "source": "line-bounded strict finite UTF-8 JSONL with exact one-field schema",
            "pickle_or_object_deserialization": False,
        },
    }
