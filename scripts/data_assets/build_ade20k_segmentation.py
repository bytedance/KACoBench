#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen ADE20K train proxy and full validation segmentation panel."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import shutil
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.recipes import load_recipe
from kacobench.data_assets.manifest import (
    AssetError,
    canonical_json_bytes,
    write_atomic,
    write_jsonl,
)  # noqa: E402


_RECIPE = load_recipe("ade20k")
HF_ID = _RECIPE["hf_id"]
REVISION = _RECIPE["revision"]
FILES = _RECIPE["files"]
PROXY_ROWS = 128
SCORING_ROWS = 2_000


def _stage(output_root: Path) -> Path:
    destination = output_root / "_sources" / f"ade20k_{REVISION}"
    members = []
    for name in FILES:
        if not (destination / name).is_file():
            members.append(name)
    if not any(name.endswith(".parquet") for name in members):
        return destination
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=HF_ID,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=tuple(FILES[name]["repo_path"] for name in members),
            local_dir=output_root / "_downloads" / f"ade20k_{REVISION}",
        )
    )
    for name in members:
        expected = FILES[name]
        source = snapshot / expected["repo_path"]
        if not source.is_file():
            source = snapshot / name
        if not source.is_file():
            continue  # an optional README; missing Parquet fails when read
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
    return destination


def _read_rows(path: Path, *, limit: int | None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    rows = []
    for batch in parquet.iter_batches(
        batch_size=128, columns=["image", "annotation", "scene_category"]
    ):
        rows.extend(batch.to_pylist())
        if limit is not None and len(rows) >= limit:
            return rows[:limit]
    return rows


def _decode(row: dict[str, Any]) -> tuple[bytes, bytes, tuple[int, int]]:
    from PIL import Image

    image, mask = row["image"]["bytes"], row["annotation"]["bytes"]
    with Image.open(io.BytesIO(image)) as opened:
        size = opened.size
    return image, mask, size


def _blob(root: Path, payload: bytes, suffix: str) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    target = root / digest[:2] / f"{digest}.{suffix}"
    if not target.exists():
        write_atomic(target, payload)
    return digest


def _process(rows: list[dict[str, Any]], split: str, output: Path) -> dict[str, Any]:
    inputs, references = [], []
    for ordinal, row in enumerate(rows):
        image, mask, (width, height) = _decode(row)
        image_sha = _blob(output / "images", image, "jpg")
        mask_sha = _blob(output / "masks", mask, "png")
        sample_id = (
            "ade20k_"
            + hashlib.sha256(
                f"ade20k-v1:{split}:{ordinal}".encode("ascii")
            ).hexdigest()[:32]
        )
        inputs.append(
            {
                "sample_id": sample_id,
                "image_sha256": image_sha,
                "image_bytes": len(image),
                "width": width,
                "height": height,
                "mode": "RGB",
                "format": "JPEG",
            }
        )
        references.append(
            {
                "sample_id": sample_id,
                "mask_sha256": mask_sha,
                "mask_bytes": len(mask),
                "width": width,
                "height": height,
                "class_domain": "uint8 0..150",
            }
        )
    input_path = output / f"ade20k_{split}_inputs.jsonl"
    reference_path = output / f"ade20k_{split}_references.jsonl"
    n1, sha1, bytes1 = write_jsonl(input_path, inputs)
    n2, sha2, bytes2 = write_jsonl(reference_path, references)
    return {
        "input": {
            "path": input_path.name,
            "rows": n1,
            "bytes": bytes1,
            "sha256": sha1,
            "contains_masks": False,
        },
        "reference": {
            "path": reference_path.name,
            "rows": n2,
            "bytes": bytes2,
            "sha256": sha2,
            "evaluator_only": True,
        },
    }


def build(output_root: Path, source_root: Path | None = None) -> dict[str, Any]:
    source = _stage(source_root or output_root)
    proxy_rows = _read_rows(source / "train-00000.parquet", limit=PROXY_ROWS)
    scoring_rows = _read_rows(source / "validation.parquet", limit=None)
    if len(proxy_rows) != PROXY_ROWS or len(scoring_rows) != SCORING_ROWS:
        raise AssetError("ADE20K selected row universe drifted")
    processed = output_root / "ade20k_segmentation"
    proxy = _process(proxy_rows, "train_proxy", processed)
    scoring = _process(scoring_rows, "validation", processed)
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": "ade20k_segmentation",
        "source": {
            "repository": HF_ID,
            "revision": REVISION,
            "config": "scene_parse_150",
            "files": [{"path": name, **FILES[name]} for name in sorted(FILES)],
        },
        "proxy": {
            "source_split": "train",
            "selection": "natural-order first 128 rows from the first official train shard",
            "selected_rows": PROXY_ROWS,
            "candidate_visible_during_development": True,
            "may_include_training_masks": True,
            "formal_candidate_mount": False,
            "processed": proxy,
        },
        "scoring": {
            "source_split": "validation",
            "selection": "complete official 2000-row validation split; no sampling",
            "selected_rows": SCORING_ROWS,
            "candidate_visible_fields": ["current decoded RGB image tensor only"],
            "evaluator_only_fields": [
                "segmentation mask",
                "sample identity",
                "future images",
            ],
            "preprocess": "preserve source images and masks; runtime uses the pinned MMSeg resize/normalization pipeline and returns predictions at original image size",
            "metric": "mIoU over 150 semantic classes under official ignore-label convention",
            "processed": scoring,
        },
        "isolation": {
            "proxy_and_scoring_source_splits_disjoint": True,
            "input_and_reference_files_separate": True,
            "worker_receives_current_unlabeled_input_only": True,
        },
        "license": {
            "status": "REVIEW_OPEN",
            "dataset_card_spdx": None,
            "redistribution_of_samples_claimed": False,
        },
        "reproduce": {
            "command": "python scripts/data_assets/build_ade20k_segmentation.py --output-root assets/datasets"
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
    write_atomic(args.output_root / "ade20k_segmentation" / "manifest.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
