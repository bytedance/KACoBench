#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen CIFAR-100 kNN bank, public proxy, and test panel."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.recipes import load_recipe
from kacobench.data_assets.manifest import (  # noqa: E402
    AssetError,
    canonical_json_bytes,
    write_atomic,
    write_jsonl,
)


_RECIPE = load_recipe("cifar100")
HF_ID = _RECIPE["hf_id"]
REVISION = _RECIPE["revision"]
SOURCE_FILES = tuple(_RECIPE["source_files"])

EXPECTED_ROWS = {"train": 50_000, "test": 10_000}
PANEL_ROWS_PER_CLASS = {"train": 75, "test": 10}


def _verify(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssetError(f"missing or empty CIFAR-100 source: {path}")


def _stage(snapshot: Path, output_root: Path) -> Path:
    staged = output_root / "_sources" / f"uoft-cs_cifar100_{REVISION}"
    for relative in SOURCE_FILES:
        target = staged / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(snapshot / relative, target)
    return staged


def _download_snapshot(output_root: Path) -> Path:
    from huggingface_hub import snapshot_download

    destination = output_root / "_downloads" / f"uoft-cs_cifar100_{REVISION}"
    snapshot_download(
        repo_id=HF_ID,
        repo_type="dataset",
        revision=REVISION,
        allow_patterns=tuple(SOURCE_FILES),
        local_dir=destination,
    )
    return destination


def _local_source(output_root: Path) -> Path | None:
    staged = output_root / "_sources" / f"uoft-cs_cifar100_{REVISION}"
    try:
        for relative in SOURCE_FILES:
            _verify(staged / relative)
    except AssetError:
        return None
    return staged


def _read_rows(path: Path, split: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["img", "fine_label", "coarse_label"])
    rows = table.to_pylist()
    if len(rows) != EXPECTED_ROWS[split]:
        raise AssetError(f"CIFAR-100 {split} row count drifted")
    return rows


def _decode_png(row: dict[str, Any]) -> tuple[bytes, int, int]:
    return row["img"]["bytes"], row["fine_label"], row["coarse_label"]


def _opaque_id(split: str, index: int) -> str:
    digest = hashlib.sha256(f"cifar100-v1:{split}:{index}".encode("ascii")).hexdigest()
    return f"cifar100_{split}_{digest[:32]}"


def _class_balanced_prefix(
    rows: list[dict[str, Any]],
    split: str,
) -> list[tuple[int, dict[str, Any]]]:
    per_class = PANEL_ROWS_PER_CLASS[split]
    counts = {label: 0 for label in range(100)}
    selected: list[tuple[int, dict[str, Any]]] = []
    for index, row in enumerate(rows):
        label = row.get("fine_label")
        if type(label) is int and label in counts and counts[label] < per_class:
            selected.append((index, row))
            counts[label] += 1
        if all(count == per_class for count in counts.values()):
            break
    if any(count != per_class for count in counts.values()):
        raise AssetError(f"CIFAR-100 {split} lacks a fine class for the frozen panel")
    return selected


def _process_split(
    rows: list[tuple[int, dict[str, Any]]],
    split: str,
    output: Path,
) -> dict[str, Any]:
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    digest_sequence = hashlib.sha256()
    blobs = output / "images"
    for source_index, row in rows:
        payload, fine, coarse = _decode_png(row)
        digest = hashlib.sha256(payload).hexdigest()
        destination = blobs / digest[:2] / f"{digest}.png"
        if not destination.exists():
            write_atomic(destination, payload)
        sample_id = _opaque_id(split, source_index)
        inputs.append(
            {
                "sample_id": sample_id,
                "image_sha256": digest,
                "image_bytes": len(payload),
                "width": 32,
                "height": 32,
                "mode": "RGB",
                "format": "PNG",
            }
        )
        references.append(
            {"sample_id": sample_id, "fine_label": fine, "coarse_label": coarse}
        )
        digest_sequence.update(bytes.fromhex(digest))
    input_path = output / f"cifar100_{split}_inputs.jsonl"
    reference_path = output / f"cifar100_{split}_references.jsonl"
    n1, sha1, bytes1 = write_jsonl(input_path, inputs)
    n2, sha2, bytes2 = write_jsonl(reference_path, references)
    return {
        "input": {
            "path": input_path.name,
            "rows": n1,
            "bytes": bytes1,
            "sha256": sha1,
            "contains_labels": False,
        },
        "reference": {
            "path": reference_path.name,
            "rows": n2,
            "bytes": bytes2,
            "sha256": sha2,
            "evaluator_only": True,
        },
        "image_blobs": {
            "directory": "images",
            "rows": len(rows),
            "digest_sequence_sha256": digest_sequence.hexdigest(),
        },
    }


def build(output_root: Path, source_root: Path | None = None) -> dict[str, Any]:
    source_root = source_root or output_root
    source = _local_source(source_root)
    if source is None:
        source = _stage(_download_snapshot(source_root), source_root)
    train = _read_rows(source / "cifar100/train-00000-of-00001.parquet", "train")
    test = _read_rows(source / "cifar100/test-00000-of-00001.parquet", "test")
    panel_train = _class_balanced_prefix(train, "train")
    panel_test = _class_balanced_prefix(test, "test")
    processed = output_root / "cifar100_knn"
    bank = _process_split(panel_train, "train", processed)
    scoring = _process_split(panel_test, "test", processed)
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": "cifar100_knn",
        "source": {
            "repository": HF_ID,
            "revision": REVISION,
            "config": "cifar100",
            "files": [{"path": key} for key in sorted(SOURCE_FILES)],
        },
        "proxy": {
            "source_split": "train",
            "selection": "first 5 images per fine class as bank; next image per class as query",
            "bank_per_class": 5,
            "reference_bank_rows": 500,
            "query_rows": 100,
            "candidate_visible_during_development": True,
            "may_include_training_labels": True,
            "formal_candidate_mount": False,
            "files": {
                "inputs": "cifar100_train_inputs.jsonl",
                "references": "cifar100_train_references.jsonl",
            },
        },
        "reference_bank": {
            "source_split": "train",
            "selection": "source-order prefix of 75 images within each fine class",
            "selected_rows": 7_500,
            "labels_evaluator_only": True,
            "index_build_off_clock": True,
            "model_embedding_forward_on_clock": True,
            "processed": bank,
        },
        "scoring": {
            "source_split": "test",
            "selection": "source-order prefix of 10 images within each fine class",
            "selected_rows": 1_000,
            "candidate_visible_fields": ["current RGB image tensor only"],
            "evaluator_only_fields": [
                "fine label",
                "sample identity",
                "future batches",
                "reference-bank labels",
            ],
            "metric": "kNN top-1 accuracy",
            "processed": scoring,
        },
        "isolation": {
            "proxy_and_scoring_source_splits_disjoint": True,
            "input_and_reference_files_separate": True,
            "worker_receives_current_unlabeled_input_only": True,
        },
        "license": {
            "status": "REVIEW_OPEN",
            "dataset_card_value": "unknown",
            "uniform_spdx": None,
            "redistribution_of_samples_claimed": False,
        },
        "reproduce": {
            "command": "python scripts/data_assets/build_cifar100_knn.py --output-root assets/datasets"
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
    local = args.output_root / "cifar100_knn" / "manifest.json"
    write_atomic(local, payload)
    print(local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
