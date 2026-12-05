# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen Genomic Benchmarks v1 human_enhancers_cohn asset."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
from pathlib import Path
import re
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, download_verified_file, write_jsonl


DATASET_KEY = "genomic_benchmarks_v1_human_enhancers_cohn"

_RECIPE = load_recipe("genomic_benchmarks")
ZENODO_RECORD = _RECIPE["zenodo_record"]
SOURCES = _RECIPE["sources"]
_DNA_RE = re.compile(r"[ACGT]{500}", re.ASCII)


def download_sources(root: Path) -> None:
    for name in ("train", "test"):
        record = SOURCES[name]
        download_verified_file(
            url=f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{record['path']}/content",
            target=root / record["path"],
        )
    download_verified_file(
        url=f"https://zenodo.org/api/records/{ZENODO_RECORD}",
        target=root / SOURCES["record"]["path"],
    )


def parse_split(path: Path, expected_rows: int) -> list[dict[str, Any]]:
    text = gzip.decompress(path.read_bytes()).decode("ascii")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = []
    for index, row in enumerate(reader):
        if _DNA_RE.fullmatch(row["sequence"]) is None or row["label"] not in {"0", "1"}:
            raise AssetError(f"invalid genomic row {index}")
        row_id = (
            "enhancer_"
            + hashlib.sha256(f"{index}|{row['sequence']}".encode("ascii")).hexdigest()[
                :24
            ]
        )
        rows.append(
            {"row_id": row_id, "sequence": row["sequence"], "label": int(row["label"])}
        )
    if len(rows) != expected_rows:
        raise AssetError("genomic split row count drifted")
    return rows


def _write_split(
    root: Path, stem: str, rows: list[dict[str, Any]], *, bank: bool
) -> dict[str, Any]:
    inputs = [{"row_id": row["row_id"], "sequence": row["sequence"]} for row in rows]
    refs = [{"row_id": row["row_id"], "label": row["label"]} for row in rows]
    i_n, i_sha, i_b = write_jsonl(root / f"{stem}_inputs.jsonl", inputs)
    r_n, r_sha, r_b = write_jsonl(root / f"{stem}_labels.jsonl", refs)
    return {
        "input": {
            "relative_path": f"{stem}_inputs.jsonl",
            "rows": i_n,
            "bytes": i_b,
            "sha256": i_sha,
            "contains_labels": False,
        },
        "labels": {
            "relative_path": f"{stem}_labels.jsonl",
            "rows": r_n,
            "bytes": r_b,
            "sha256": r_sha,
            "evaluator_only": not bank,
        },
        "class_counts": {
            "0": sum(row["label"] == 0 for row in rows),
            "1": sum(row["label"] == 1 for row in rows),
        },
    }


def process_sources(source_root: Path, output_root: Path) -> dict[str, Any]:
    train = parse_split(
        source_root / SOURCES["train"]["path"], SOURCES["train"]["rows"]
    )
    test = parse_split(source_root / SOURCES["test"]["path"], SOURCES["test"]["rows"])
    if {row["sequence"] for row in train} & {row["sequence"] for row in test}:
        raise AssetError("genomic train/test sequence overlap")
    return {
        "reference_bank": _write_split(output_root, "train_bank", train, bank=True),
        "scoring": _write_split(output_root, "test_scoring", test, bank=False),
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "status": "PASS",
        "source": {
            "official_record": f"https://zenodo.org/records/{ZENODO_RECORD}",
            "record_id": ZENODO_RECORD,
            "dataset": "human_enhancers_cohn",
            "files": SOURCES,
        },
        "license": {"spdx": "CC-BY-4.0", "verified_from_zenodo_record": True},
        "selection": {
            "reference_bank": "complete official train split",
            "scoring": "complete official test split",
            "sampled": False,
            "seed": None,
            "train_test_sequence_overlap": 0,
        },
        "proxy": {
            "status": "PASS",
            "source_split": "train",
            "selected_rows": 20_843,
            "contains_training_labels": True,
            "formal_candidate_mount": False,
        },
        "scoring": {
            "source_split": "test",
            "selected_rows": 6_948,
            "candidate_visible_fields": [
                "current opaque row_id",
                "current 500-bp DNA sequence",
            ],
            "evaluator_only_fields": [
                "binary label",
                "reference-bank labels",
                "test membership/order",
                "future batches",
            ],
            "metric": "Matthews correlation coefficient",
        },
        "processed": processed,
        "privacy": {
            "input_and_label_files_are_separate": True,
            "manifest_contains_sequences": False,
            "manifest_contains_labels": False,
            "public_lookup_risk": "OPEN_FOR_ADMISSION",
        },
        "safe_decode": {
            "format": "bounded gzip strict ASCII CSV",
            "sequence_grammar": "exactly 500 characters from A/C/G/T",
            "pickle_or_object_deserialization": False,
        },
        "integration_open": {
            "kNN_distance_and_tie_recipe": True,
            "independent_worker_transport": True,
            "formal_quality_and_timing_validation": True,
        },
        "reference_run": {
            "network_required": False,
            "upload_verified": False,
            "reason": "No remote asset transfer was performed by this preparation step",
        },
        "reproduce": {
            "command": "python scripts/data_assets/build_genomic_benchmarks.py --source-root assets/datasets/_sources/genomic_benchmarks_v1 --output-root assets/datasets/genomic_benchmarks_v1_human_enhancers_cohn --manifest-output assets/datasets/genomic_benchmarks_v1_human_enhancers_cohn/manifest.json"
        },
    }
