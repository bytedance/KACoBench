# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Safe authoring for the public COCO train2017 proxy panel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import zipfile
from typing import Any

from .coco2017 import (
    EXPECTED_CATEGORY_IDS,
    EXPECTED_LICENSES,
    _image_geometry,
    _strict_json,
    _write_image_blob,
)
from .manifest import AssetError, canonical_json_bytes, write_jsonl


TRAIN_MEMBER = {
    "path": "annotations/instances_train2017.json",
    "bytes": 469_785_474,
    "sha256": "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d",
}
TRAIN_IMAGES = 118_287
TRAIN_ANNOTATIONS = 860_001
PROXY_ROWS = len(EXPECTED_CATEGORY_IDS)
_FILE_RE = re.compile(r"([0-9]{12})\.jpg", re.ASCII)


def _read_train_member(annotation_zip: Path) -> bytes:
    with zipfile.ZipFile(annotation_zip) as archive:
        return archive.read(TRAIN_MEMBER["path"])


def _parse_selected_train(payload: bytes) -> dict[str, Any]:
    root = _strict_json(payload)
    images_raw = root["images"]
    annotations_raw = root["annotations"]
    if len(images_raw) != TRAIN_IMAGES or len(annotations_raw) != TRAIN_ANNOTATIONS:
        raise AssetError("COCO train row universe drifted")
    category_ids = tuple(sorted(row["id"] for row in root["categories"]))
    if (
        category_ids != EXPECTED_CATEGORY_IDS
        or len(root["licenses"]) != EXPECTED_LICENSES
    ):
        raise AssetError("COCO train category or license universe drifted")

    images: dict[int, dict[str, Any]] = {}
    for row in images_raw:
        image_id = row["id"]
        filename = row["file_name"]
        match = _FILE_RE.fullmatch(filename)
        if match is None or int(match.group(1)) != image_id or image_id in images:
            raise AssetError("COCO train image identity drifted")
        images[image_id] = {
            "source_id": image_id,
            "file_name": filename,
            "width": row["width"],
            "height": row["height"],
            "license_id": row["license"],
        }
    image_ids_by_category: dict[int, set[int]] = {
        category_id: set() for category_id in EXPECTED_CATEGORY_IDS
    }
    for row in annotations_raw:
        image_ids_by_category[row["category_id"]].add(row["image_id"])
    selected_ids_list: list[int] = []
    selected_set: set[int] = set()
    for category_id in EXPECTED_CATEGORY_IDS:
        image_id = next(
            (
                candidate
                for candidate in sorted(image_ids_by_category[category_id])
                if candidate not in selected_set
            ),
            None,
        )
        if image_id is None:
            raise AssetError(f"COCO train category {category_id} has no unused image")
        selected_ids_list.append(image_id)
        selected_set.add(image_id)
    selected_ids = tuple(selected_ids_list)
    selected = {image_id: images[image_id] for image_id in selected_ids}
    annotations: dict[int, list[dict[str, Any]]] = {
        image_id: [] for image_id in selected
    }
    seen_annotation_ids: set[int] = set()
    for row in annotations_raw:
        image_id = row["image_id"]
        if image_id not in selected:
            continue
        annotation_id = row["id"]
        if annotation_id in seen_annotation_ids:
            raise AssetError("COCO selected train annotation id is duplicated")
        x, y, width, height = (float(value) for value in row["bbox"])
        area = float(row["area"])
        image = selected[image_id]
        if (
            x < 0.0
            or y < 0.0
            or width <= 0.0
            or height <= 0.0
            or area <= 0.0
            or x + width > image["width"] + 1e-6
            or y + height > image["height"] + 1e-6
        ):
            raise AssetError("COCO selected train annotation is outside image geometry")
        seen_annotation_ids.add(annotation_id)
        annotations[image_id].append(
            {
                "source_id": annotation_id,
                "class_id": row["category_id"],
                "box_xyxy": [x, y, x + width, y + height],
                "area": area,
                "iscrowd": bool(row["iscrowd"]),
                "ignore": False,
            }
        )
    for rows in annotations.values():
        rows.sort(key=lambda value: value["source_id"])
    return {
        "images": selected,
        "annotations": annotations,
        "selected_ids": selected_ids,
    }


def _opaque_id(kind: str, source_id: int) -> str:
    digest = hashlib.sha256(
        f"coco-train2017-proxy-v2:{kind}:{source_id}".encode("ascii")
    ).hexdigest()
    return f"coco_proxy_{kind}_{digest[:32]}"


def process_train_proxy(
    annotation_zip: Path,
    image_dir: Path,
    processed_dir: Path,
) -> dict[str, Any]:
    parsed = _parse_selected_train(_read_train_member(annotation_zip))
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    attribution: list[dict[str, Any]] = []
    selection_commitment = hashlib.sha256()
    image_commitment = hashlib.sha256()
    image_bytes = 0
    processed_dir.mkdir(parents=True, exist_ok=True)
    for image_id in parsed["selected_ids"]:
        image = parsed["images"][image_id]
        payload = (image_dir / image["file_name"]).read_bytes()
        width, height, mode = _image_geometry(payload)
        if (width, height) != (image["width"], image["height"]):
            raise AssetError("COCO train proxy JPEG geometry drifted")
        digest = hashlib.sha256(payload).hexdigest()
        _write_image_blob(processed_dir / "images", digest, payload)
        opaque = _opaque_id("image", image_id)
        inputs.append(
            {
                "image_id": opaque,
                "image_sha256": digest,
                "image_bytes": len(payload),
                "width": width,
                "height": height,
                "mode": mode,
                "format": "JPEG",
            }
        )
        references.append(
            {
                "image_id": opaque,
                "annotations": [
                    {
                        "annotation_id": _opaque_id("annotation", row["source_id"]),
                        "class_id": row["class_id"],
                        "box_xyxy": row["box_xyxy"],
                        "area": row["area"],
                        "iscrowd": row["iscrowd"],
                        "ignore": row["ignore"],
                    }
                    for row in parsed["annotations"][image_id]
                ],
            }
        )
        attribution.append({"image_id": opaque, "license_id": image["license_id"]})
        selection_commitment.update(f"{image_id}\n".encode("ascii"))
        image_commitment.update(bytes.fromhex(digest))
        image_bytes += len(payload)
    input_path = processed_dir / "coco_train2017_proxy_inputs.jsonl"
    reference_path = processed_dir / "coco_train2017_proxy_references.jsonl"
    attribution_path = processed_dir / "coco_train2017_proxy_attribution.jsonl"
    input_count, input_sha, input_size = write_jsonl(input_path, inputs)
    ref_count, ref_sha, ref_size = write_jsonl(reference_path, references)
    attr_count, attr_sha, attr_size = write_jsonl(attribution_path, attribution)
    return {
        "selection": {
            "canonical_sample_id": "coco:train2017:{official integer image id}",
            "rule": "in official COCO category-id order, select the lowest image id not "
            "already selected that contains the category",
            "universe_rows": TRAIN_IMAGES,
            "selected_rows": input_count,
            "selected_source_id_commitment_sha256": selection_commitment.hexdigest(),
            "category_count": len(EXPECTED_CATEGORY_IDS),
            "selection_slots_per_category": 1,
        },
        "input": {
            "relative_path": input_path.name,
            "rows": input_count,
            "bytes": input_size,
            "sha256": input_sha,
            "contains_labels": False,
        },
        "reference": {
            "relative_path": reference_path.name,
            "rows": ref_count,
            "bytes": ref_size,
            "sha256": ref_sha,
            "annotations": sum(len(row["annotations"]) for row in references),
            "development_proxy_only": True,
        },
        "attribution": {
            "relative_path": attribution_path.name,
            "rows": attr_count,
            "bytes": attr_size,
            "sha256": attr_sha,
        },
        "image_blobs": {
            "count": input_count,
            "total_bytes": image_bytes,
            "digest_sequence_sha256": image_commitment.hexdigest(),
        },
    }


def augment_manifest(
    scoring_manifest: dict[str, Any], proxy: dict[str, Any]
) -> dict[str, Any]:
    result = json.loads(canonical_json_bytes(scoring_manifest))
    result["dataset_key"] = "coco2017_detection_proxy_and_scoring"
    result["status"] = "PASS_GATED"
    result["summary_status"] = "PASS_WITH_CAVEAT"
    result["proxy"] = {
        "dataset_key": "coco_train2017_proxy",
        "source_split": "train2017",
        "candidate_visible_during_development": True,
        "may_include_training_labels": True,
        "formal_candidate_mount": False,
        "source_member": dict(TRAIN_MEMBER),
        "processed": proxy,
    }
    result["scoring"] = {
        "source_split": "val2017",
        "selection": "complete official instances val2017 split; no sampling",
        "selected_rows": 5_000,
        "candidate_visible_fields": ["current decoded image tensor only"],
        "evaluator_only_fields": [
            "annotations",
            "image identity",
            "future batches",
            "license attribution",
        ],
        "metric": "official COCO bbox mAP@[.50:.95]",
        "processed": result.pop("processed"),
    }
    result["privacy"]["proxy_and_scoring_source_splits_disjoint"] = True
    result["privacy"]["formal_candidate_mounts_proxy"] = False
    result["reproduce"]["command"] = (
        "python scripts/data_assets/build_coco2017_assets.py --output-root assets/datasets"
    )
    return result
