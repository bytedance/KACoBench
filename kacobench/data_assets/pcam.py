# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen PatchCamelyon kNN-bank and balanced test-panel data asset."""

from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path
import shutil
from typing import Any, Iterable

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, download_verified_file, sha256_file, write_jsonl


DATASET_KEY = "pcam_knn_train10000_test5000"
SEED = 20260820

_RECIPE = load_recipe("pcam")
REPOSITORY_REVISION = _RECIPE["repository_revision"]
ZENODO_RECORD = _RECIPE["zenodo_record"]
REPOSITORY_URL = _RECIPE["repository_url"]
ZENODO_API = _RECIPE["zenodo_api"]
HF_MIRROR_REPOSITORY = _RECIPE["hf_mirror_repository"]
HF_MIRROR_REVISION = _RECIPE["hf_mirror_revision"]

# The Zenodo valid/test object names are swapped relative to the authoritative
# PCam README checksums.  The local canonical names follow the README split
# identity; ``zenodo_key`` records the object that contains those exact bytes.
# The pinned HF mirror retains these object names and the same compressed bytes.
SOURCES = _RECIPE["sources"]
EXPECTED = {
    "train": {"rows": 262_144, "shape": (262_144, 96, 96, 3)},
    "test": {"rows": 32_768, "shape": (32_768, 96, 96, 3)},
}
PANEL_COUNTS = {
    "bank": {0: 5_000, 1: 5_000},
    "proxy": {0: 64, 1: 64},
    "scoring": {0: 2_500, 1: 2_500},
}


def _source_record(path: Path, record: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": path.name,
        "zenodo_key": record["zenodo_key"],
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def source_records(root: Path) -> dict[str, dict[str, Any]]:
    return {
        name: _source_record(root / record["path"], record)
        for name, record in SOURCES.items()
    }


def download_sources(root: Path) -> None:
    """Download the four official files from a pinned, byte-identical HF mirror.

    Source hashes are computed once, by ``process_sources``, for the manifest.
    """

    root.mkdir(parents=True, exist_ok=True)
    for record in SOURCES.values():
        target = root / record["path"]
        download_verified_file(
            url=f"https://huggingface.co/datasets/{HF_MIRROR_REPOSITORY}/resolve/"
            f"{HF_MIRROR_REVISION}/pcam/{record['zenodo_key']}",
            target=target,
        )


def _decompress(source: Path, destination: Path) -> None:
    with gzip.open(source, "rb") as encoded, destination.open("wb") as decoded:
        shutil.copyfileobj(encoded, decoded, 8 * 1024 * 1024)


def _seed_rank(split: str, index: int) -> str:
    return hashlib.sha256(f"{SEED}:pcam:{split}:{index}".encode("ascii")).hexdigest()


def select_indices(
    labels: Iterable[int],
    split: str,
    per_class: int,
    *,
    excluded: set[int] | None = None,
) -> list[int]:
    excluded = set() if excluded is None else excluded
    groups: dict[int, list[tuple[str, int]]] = {0: [], 1: []}
    for index, value in enumerate(labels):
        if index not in excluded:
            groups[value].append((_seed_rank(split, index), index))
    selected: list[int] = []
    for label in (0, 1):
        if len(groups[label]) < per_class:
            raise AssetError("PCam class contains too few eligible rows")
        selected.extend(index for _, index in sorted(groups[label])[:per_class])
    return sorted(selected, key=lambda index: _seed_rank(split, index))


def _require_hdf5(
    path: Path, dataset_name: str, expected_shape: tuple[int, ...], expected_dtype: str
):
    import h5py

    handle = h5py.File(path, "r")
    dataset = handle[dataset_name]
    if tuple(dataset.shape) != expected_shape or str(dataset.dtype) != expected_dtype:
        handle.close()
        raise AssetError("PCam HDF5 shape/dtype drifted")
    return handle, dataset


def _read_labels(path: Path, split: str) -> list[int]:
    rows = EXPECTED[split]["rows"]
    handle, dataset = _require_hdf5(path, "y", (rows, 1, 1, 1), "uint8")
    try:
        values = dataset[:, 0, 0, 0].tolist()
    finally:
        handle.close()
    return [int(value) for value in values]


def _write_image_panel(
    source_h5: Path, split: str, indices: list[int], destination: Path
) -> dict[str, Any]:
    import numpy as np

    expected_shape = EXPECTED[split]["shape"]
    handle, dataset = _require_hdf5(source_h5, "x", expected_shape, "uint8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f".{destination.name}.building")
    try:
        output = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.uint8, shape=(len(indices), 96, 96, 3)
        )
        by_source = sorted(enumerate(indices), key=lambda pair: pair[1])
        for offset in range(0, len(by_source), 256):
            batch = by_source[offset : offset + 256]
            source_indices = [source_index for _, source_index in batch]
            values = dataset[source_indices]
            for value, (target_index, _) in zip(values, batch, strict=True):
                output[target_index] = value
        output.flush()
        del output
        os.replace(temp, destination)
    finally:
        handle.close()
        try:
            temp.unlink()
        except FileNotFoundError:
            pass
    return {
        "path": destination.name,
        "rows": len(indices),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "dtype": "uint8",
        "shape": [len(indices), 96, 96, 3],
    }


def _panel_rows(
    split: str, indices: list[int], labels: list[int], *, prefix: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    inputs, references = [], []
    commitment = hashlib.sha256()
    for panel_index, source_index in enumerate(indices):
        row_id = (
            f"pcam_{prefix}_"
            + hashlib.sha256(f"{split}:{source_index}".encode("ascii")).hexdigest()[:28]
        )
        inputs.append({"row_id": row_id, "array_row": panel_index})
        references.append({"row_id": row_id, "label": labels[source_index]})
        commitment.update(f"{source_index}:{labels[source_index]}\n".encode("ascii"))
    return inputs, references, commitment.hexdigest()


def _write_panel(
    output_root: Path,
    name: str,
    split: str,
    indices: list[int],
    labels: list[int],
    source_h5: Path,
) -> dict[str, Any]:
    image = _write_image_panel(
        source_h5, split, indices, output_root / f"{name}_images.npy"
    )
    inputs, references, commitment = _panel_rows(split, indices, labels, prefix=name)
    n_i, sha_i, bytes_i = write_jsonl(output_root / f"{name}_inputs.jsonl", inputs)
    n_r, sha_r, bytes_r = write_jsonl(
        output_root / f"{name}_references.jsonl", references
    )
    return {
        "images": image,
        "input": {
            "path": f"{name}_inputs.jsonl",
            "rows": n_i,
            "bytes": bytes_i,
            "sha256": sha_i,
            "contains_labels": False,
        },
        "reference": {
            "path": f"{name}_references.jsonl",
            "rows": n_r,
            "bytes": bytes_r,
            "sha256": sha_r,
            "evaluator_only": True,
        },
        "ordered_source_index_label_commitment_sha256": commitment,
        "class_counts": {
            "0": sum(labels[index] == 0 for index in indices),
            "1": sum(labels[index] == 1 for index in indices),
        },
    }


def process_sources(source_root: Path, output_root: Path) -> dict[str, Any]:
    sources = source_records(source_root)
    output_root.mkdir(parents=True, exist_ok=True)
    decoded_root = output_root / "_decoded_hdf5"
    decoded_root.mkdir(parents=True, exist_ok=True)
    decoded: dict[str, Path] = {}
    for key, record in SOURCES.items():
        destination = decoded_root / record["path"].removesuffix(".gz")
        _decompress(source_root / record["path"], destination)
        decoded[key] = destination
    try:
        train_labels = _read_labels(decoded["train_y"], "train")
        test_labels = _read_labels(decoded["test_y"], "test")
        bank_indices = select_indices(train_labels, "train", PANEL_COUNTS["bank"][0])
        proxy_indices = select_indices(
            train_labels, "train", PANEL_COUNTS["proxy"][0], excluded=set(bank_indices)
        )
        scoring_indices = select_indices(
            test_labels, "test", PANEL_COUNTS["scoring"][0]
        )
        bank = _write_panel(
            output_root,
            "train_bank",
            "train",
            bank_indices,
            train_labels,
            decoded["train_x"],
        )
        proxy = _write_panel(
            output_root,
            "train_proxy",
            "train",
            proxy_indices,
            train_labels,
            decoded["train_x"],
        )
        scoring = _write_panel(
            output_root,
            "test_scoring",
            "test",
            scoring_indices,
            test_labels,
            decoded["test_x"],
        )
    finally:
        shutil.rmtree(decoded_root, ignore_errors=True)
    return {
        "sources": sources,
        "source_label_counts": {
            "train": {"0": train_labels.count(0), "1": train_labels.count(1)},
            "test": {"0": test_labels.count(0), "1": test_labels.count(1)},
        },
        "bank": bank,
        "proxy": proxy,
        "scoring": scoring,
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "status": "PASS",
        "source": {
            "official_repository": REPOSITORY_URL,
            "repository_revision": REPOSITORY_REVISION,
            "zenodo_record": ZENODO_RECORD,
            "zenodo_api": ZENODO_API,
            "files": processed["sources"],
            "label_counts": processed["source_label_counts"],
            "note": "Zenodo valid/test object names are swapped; canonical split identity follows the checksums in the pinned official README",
        },
        "license": {"dataset": "CC0-1.0", "repository_code": "MIT"},
        "selection": {
            "seed": SEED,
            "canonical_sample_id": "pcam:<official split>:<zero-based HDF5 row index>",
            "rank": "SHA256('20260820:' + canonical_sample_id)",
            "stratification_axes": ["official split", "binary tumor label"],
            "train_bank": "5,000 lowest-ranked rows per label from official train",
            "train_proxy": "64 lowest-ranked rows per label from official train after excluding the bank",
            "test_scoring": "2,500 lowest-ranked rows per label from official test",
        },
        "proxy": {
            "source_split": "official train",
            "selected_rows": 128,
            "contains_labels": True,
            "formal_candidate_mount": False,
            "processed": processed["proxy"],
        },
        "reference_bank": {
            "source_split": "official train",
            "selected_rows": 10_000,
            "labels_evaluator_only": True,
            "index_build_off_clock": True,
            "processed": processed["bank"],
        },
        "scoring": {
            "source_split": "official test",
            "selected_rows": 5_000,
            "candidate_visible_fields": [
                "current opaque row_id",
                "current 96x96 RGB uint8 patch",
            ],
            "evaluator_only_fields": [
                "binary tumor label",
                "reference-bank labels",
                "panel membership/order",
                "future batches",
            ],
            "metric": "AUROC over kNN positive-class score",
            "processed": processed["scoring"],
        },
        "safe_decode": {
            "source": "bounded gzip then exact-schema HDF5 numeric arrays",
            "processed": "NumPy v1 uint8 arrays plus canonical JSONL",
            "pickle_or_object_deserialization": False,
        },
        "privacy": {
            "input_and_reference_files_are_separate": True,
            "manifest_contains_labels_or_sample_ids": False,
            "public_lookup_risk": "OPEN_FOR_ADMISSION",
        },
        "integration_open": {
            "model_preprocess_recipe": True,
            "knn_k_and_similarity": True,
            "independent_worker_transport": True,
            "formal_quality_and_timing_validation": True,
        },
        "reference_run": {
            "network_required": False,
            "upload_verified": False,
            "reason": "No remote asset transfer was performed by this preparation step",
        },
        "reproduce": {
            "authoring_dependencies": ["h5py==3.14.0", "numpy"],
            "command": "python scripts/data_assets/build_pcam.py --source-root assets/datasets/_sources/pcam_official --output-root assets/datasets/pcam_knn_train10000_test5000 --manifest-output assets/datasets/pcam_knn_train10000_test5000/manifest.json",
        },
    }
