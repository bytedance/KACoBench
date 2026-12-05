# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Safe authoring for the official COCO val2017 object-detection universe."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any
import zipfile

from PIL import Image

from kacobench.data_assets.recipes import load_recipe
from .manifest import (
    AssetError,
    canonical_json_bytes,
    download_verified_file,
    write_atomic,
    write_jsonl,
)


DATASET_KEY = "coco_val2017_instances"

_RECIPE = load_recipe("coco2017")
SOURCE_REPOSITORY = _RECIPE["source_repository"]
TRAIN_IMAGE_URL = _RECIPE["train_image_url"]
VAL_ARCHIVE = _RECIPE["val_archive"]
ANNOTATION_ARCHIVE = _RECIPE["annotation_archive"]
INSTANCE_MEMBER = {
    "path": "annotations/instances_val2017.json",
    "bytes": 19_987_840,
    "sha256": "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
}

EXPECTED_IMAGES = 5_000
EXPECTED_ANNOTATIONS = 36_781
EXPECTED_CATEGORIES = 80
EXPECTED_LICENSES = 8
EXPECTED_CROWD = 446
EXPECTED_EMPTY_IMAGES = 48
EXPECTED_MODES = {"RGB": 4_990, "L": 10}
EXPECTED_IMAGE_LICENSE_COUNTS = {
    1: 1_431,
    2: 630,
    3: 1_414,
    4: 857,
    5: 417,
    6: 246,
    7: 5,
    8: 0,
}
EXPECTED_CATEGORY_IDS = tuple(
    i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
)
MAX_IMAGE_ARCHIVE_BYTES = 820_000_000
MAX_ANNOTATION_DECODED_BYTES = 850_000_000
MAX_IMAGE_BYTES = 1_000_000
MAX_IMAGE_PIXELS = 500_000
_FILE_RE = re.compile(r"([0-9]{12})\.jpg", re.ASCII)


def download_annotation_file(raw_dir: Path) -> Path:
    """Download the shared COCO train/val annotation archive only."""

    raw_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = raw_dir / ANNOTATION_ARCHIVE["path"]
    download_verified_file(
        url=ANNOTATION_ARCHIVE["url"],
        target=annotation_path,
    )
    return annotation_path


def download_source_files(raw_dir: Path) -> tuple[Path, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    val_path = raw_dir / VAL_ARCHIVE["path"]
    download_verified_file(
        url=VAL_ARCHIVE["url"],
        target=val_path,
    )
    annotation_path = download_annotation_file(raw_dir)
    return val_path, annotation_path


def _strict_json(payload: bytes) -> Any:
    return json.loads(payload)


def _parse_instances(
    payload: bytes,
    *,
    expected_images: int = EXPECTED_IMAGES,
    expected_annotations: int = EXPECTED_ANNOTATIONS,
) -> dict[str, Any]:
    root = _strict_json(payload)
    images_raw, annotations_raw = root["images"], root["annotations"]
    categories_raw, licenses_raw = root["categories"], root["licenses"]
    if (
        len(images_raw) != expected_images
        or len(annotations_raw) != expected_annotations
    ):
        raise AssetError("COCO instances row universe drifted")
    licenses: dict[int, dict[str, Any]] = {}
    for row in licenses_raw:
        licenses[row["id"]] = {"id": row["id"], "name": row["name"], "url": row["url"]}
    categories: dict[int, dict[str, Any]] = {}
    for row in categories_raw:
        categories[row["id"]] = {
            "id": row["id"],
            "name": row["name"],
            "supercategory": row["supercategory"],
        }
    if expected_images == EXPECTED_IMAGES:
        if (
            tuple(sorted(categories)) != EXPECTED_CATEGORY_IDS
            or len(licenses) != EXPECTED_LICENSES
        ):
            raise AssetError("COCO category or license universe drifted")
    images: dict[int, dict[str, Any]] = {}
    filenames: set[str] = set()
    for row in images_raw:
        match = _FILE_RE.fullmatch(row["file_name"])
        if (
            match is None
            or int(match.group(1)) != row["id"]
            or row["id"] in images
            or row["file_name"] in filenames
        ):
            raise AssetError("COCO image metadata identity drifted")
        filenames.add(row["file_name"])
        images[row["id"]] = {
            "source_id": row["id"],
            "file_name": row["file_name"],
            "width": row["width"],
            "height": row["height"],
            "license_id": row["license"],
        }
    annotations: dict[int, list[dict[str, Any]]] = {image_id: [] for image_id in images}
    annotation_ids: set[int] = set()
    crowd_count = 0
    for row in annotations_raw:
        if (
            row["id"] in annotation_ids
            or row["image_id"] not in images
            or row["category_id"] not in categories
        ):
            raise AssetError("COCO annotation identity drifted")
        x, y, width, height = (float(value) for value in row["bbox"])
        area = float(row["area"])
        image = images[row["image_id"]]
        if (
            x < 0.0
            or y < 0.0
            or width <= 0.0
            or height <= 0.0
            or area <= 0.0
            or x + width > image["width"] + 1e-6
            or y + height > image["height"] + 1e-6
        ):
            raise AssetError("COCO bounding box or area is outside the frozen domain")
        annotation_ids.add(row["id"])
        crowd_count += row["iscrowd"]
        annotations[row["image_id"]].append(
            {
                "source_id": row["id"],
                "class_id": row["category_id"],
                "box_xyxy": [x, y, x + width, y + height],
                "area": area,
                "iscrowd": bool(row["iscrowd"]),
                "ignore": False,
            }
        )
    for rows in annotations.values():
        rows.sort(key=lambda row: row["source_id"])
    if expected_images == EXPECTED_IMAGES:
        if (
            crowd_count != EXPECTED_CROWD
            or sum(not rows for rows in annotations.values()) != EXPECTED_EMPTY_IMAGES
        ):
            raise AssetError("COCO crowd or empty-image counts drifted")
    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "licenses": licenses,
    }


def _image_geometry(payload: bytes) -> tuple[int, int, str]:
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
        return width, height, image.mode


def _opaque_id(prefix: str, source: str) -> str:
    digest = hashlib.sha256(
        f"coco-val2017-v1:{prefix}:{source}".encode("ascii")
    ).hexdigest()
    return f"coco_{prefix}_{digest[:32]}"


def _write_image_blob(root: Path, digest: str, payload: bytes) -> Path:
    destination = root / digest[:2] / f"{digest}.jpg"
    # Content-addressed and written atomically: an existing file is final.
    if not destination.exists():
        write_atomic(destination, payload)
    return destination


def process_sources(
    image_zip: Path, annotation_zip: Path, processed_dir: Path
) -> dict[str, Any]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(annotation_zip, "r") as archive:
        parsed = _parse_instances(archive.read(INSTANCE_MEMBER["path"]))
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    attribution: list[dict[str, Any]] = []
    mode_counts = {mode: 0 for mode in EXPECTED_MODES}
    license_counts = {license_id: 0 for license_id in parsed["licenses"]}
    image_bytes = 0
    digests: set[str] = set()
    digest_commitment = hashlib.sha256()
    with zipfile.ZipFile(image_zip, "r") as archive:
        actual = {
            name.removeprefix("val2017/")
            for name in archive.namelist()
            if name != "val2017/"
        }
        expected = {row["file_name"] for row in parsed["images"].values()}
        if actual != expected:
            raise AssetError(
                "COCO val image members and annotations are not one-to-one"
            )
        for image in sorted(
            parsed["images"].values(), key=lambda row: row["file_name"]
        ):
            payload = archive.read(f"val2017/{image['file_name']}")
            width, height, mode = _image_geometry(payload)
            if (width, height) != (image["width"], image["height"]):
                raise AssetError(
                    "COCO encoded JPEG geometry disagrees with instances metadata"
                )
            digest = hashlib.sha256(payload).hexdigest()
            digests.add(digest)
            _write_image_blob(processed_dir / "images", digest, payload)
            sample_id = _opaque_id("image", str(image["source_id"]))
            inputs.append(
                {
                    "image_id": sample_id,
                    "image_sha256": digest,
                    "image_bytes": len(payload),
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": "JPEG",
                }
            )
            trusted_annotations = []
            for annotation in parsed["annotations"][image["source_id"]]:
                trusted_annotations.append(
                    {
                        "annotation_id": _opaque_id(
                            "annotation", str(annotation["source_id"])
                        ),
                        "class_id": annotation["class_id"],
                        "box_xyxy": annotation["box_xyxy"],
                        "area": annotation["area"],
                        "iscrowd": annotation["iscrowd"],
                        "ignore": annotation["ignore"],
                    }
                )
            references.append(
                {"image_id": sample_id, "annotations": trusted_annotations}
            )
            attribution.append(
                {"image_id": sample_id, "license_id": image["license_id"]}
            )
            mode_counts[mode] += 1
            license_counts[image["license_id"]] += 1
            image_bytes += len(payload)
            digest_commitment.update(bytes.fromhex(digest))
    if (
        len(digests) != EXPECTED_IMAGES
        or mode_counts != EXPECTED_MODES
        or license_counts != EXPECTED_IMAGE_LICENSE_COUNTS
    ):
        raise AssetError("COCO processed image universe drifted")
    input_path = processed_dir / "coco_val2017_inputs.jsonl"
    reference_path = processed_dir / "coco_val2017_references.jsonl"
    attribution_path = processed_dir / "coco_val2017_attribution.jsonl"
    input_count, input_sha, input_size = write_jsonl(input_path, inputs)
    ref_count, ref_sha, ref_size = write_jsonl(reference_path, references)
    attr_count, attr_sha, attr_size = write_jsonl(attribution_path, attribution)
    category_rows = [parsed["categories"][key] for key in sorted(parsed["categories"])]
    license_rows = [parsed["licenses"][key] for key in sorted(parsed["licenses"])]
    return {
        "input": {
            "relative_path": input_path.name,
            "rows": input_count,
            "bytes": input_size,
            "sha256": input_sha,
            "contains_labels": False,
            "schema": {
                "image_id": "str",
                "image_sha256": "lowercase_sha256",
                "image_bytes": "int",
                "width": "int",
                "height": "int",
                "mode": "RGB|L",
                "format": "literal JPEG",
            },
        },
        "reference": {
            "relative_path": reference_path.name,
            "rows": ref_count,
            "bytes": ref_size,
            "sha256": ref_sha,
            "evaluator_only": True,
            "annotations": EXPECTED_ANNOTATIONS,
            "class_id_convention": "raw COCO category_id in 1..90 with official gaps",
            "box_convention": "absolute continuous xyxy in original encoded image frame",
            "schema": {
                "image_id": "str",
                "annotations": "list[annotation]",
                "annotation": {
                    "annotation_id": "str",
                    "class_id": "int",
                    "box_xyxy": "float[4]",
                    "area": "float",
                    "iscrowd": "bool",
                    "ignore": "literal false",
                },
            },
        },
        "attribution": {
            "relative_path": attribution_path.name,
            "rows": attr_count,
            "bytes": attr_size,
            "sha256": attr_sha,
            "worker_visible": False,
            "schema": {"image_id": "str", "license_id": "int"},
        },
        "image_blobs": {
            "directory": "images",
            "count": len(digests),
            "total_bytes": image_bytes,
            "content_addressed_by": "sha256 of exact encoded JPEG bytes",
            "digest_of_sorted_filename_digests_sha256": digest_commitment.hexdigest(),
            "mode_counts": mode_counts,
            "decoder_contract": "preserve original RGB or L mode; no EXIF transpose",
        },
        "categories": {
            "count": len(category_rows),
            "commitment_sha256": hashlib.sha256(
                canonical_json_bytes(category_rows)
            ).hexdigest(),
        },
        "license_matrix": {
            "rows": license_rows,
            "image_counts": license_counts,
            "commitment_sha256": hashlib.sha256(
                canonical_json_bytes(license_rows)
            ).hexdigest(),
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": DATASET_KEY,
        "status": "FROZEN_DATA_ASSET_WITH_LICENSE_REVIEW_OPEN",
        "source": {
            "repository": SOURCE_REPOSITORY,
            "revision": "COCO 2017 official release",
            "config": "instances",
            "split": "val2017",
            "files": [dict(VAL_ARCHIVE), dict(ANNOTATION_ARCHIVE)],
            "verified_archive_member": dict(INSTANCE_MEMBER),
        },
        "license": {
            "status": "MIXED_PER_IMAGE_LICENSE_MATRIX",
            "verified_from_instances_json": True,
            "uniform_spdx": None,
            "commercial_use_uniformly_permitted": False,
            "image_license_review_open": True,
            "evidence": "instances_val2017 licenses table plus per-image license ids",
            "matrix_commitment_sha256": processed["license_matrix"][
                "commitment_sha256"
            ],
        },
        "safe_decode": {
            "format": "bounded_stored_jpeg_zip_plus_deflated_strict_json_zip",
            "maximum_decoded_image_bytes": MAX_IMAGE_ARCHIVE_BYTES,
            "maximum_annotation_decoded_bytes": MAX_ANNOTATION_DECODED_BYTES,
            "maximum_image_bytes": MAX_IMAGE_BYTES,
            "maximum_image_pixels": MAX_IMAGE_PIXELS,
            "pickle_or_executable_deserialization": False,
            "symbolic_links_allowed": False,
        },
        "selection": {
            "rule": "all official instances_val2017 images in ascending file_name; annotations ascending source id",
            "selected_images": EXPECTED_IMAGES,
            "selected_annotations": EXPECTED_ANNOTATIONS,
            "categories": EXPECTED_CATEGORIES,
            "crowd_annotations": EXPECTED_CROWD,
            "empty_images": EXPECTED_EMPTY_IMAGES,
            "opaque_id_rule": "coco_{image|annotation}_ + first32(sha256('coco-val2017-v1:' + kind + ':' + source id))",
        },
        "processed": processed,
        "privacy": {
            "manifest_contains_samples": False,
            "manifest_contains_per_row_labels": False,
            "worker_index_contains_annotations": False,
            "worker_index_contains_source_ids": False,
            "original_label-bearing_filenames_removed": True,
            "input_and_reference_files_are_separate": True,
            "public_dataset_lookup_risk": "OPEN_FOR_ADMISSION",
        },
        "integration_open": {
            "official_coco_ap_parity": True,
            "model_class_id_mapping_parity": True,
            "license_admission_review": True,
        },
        "reproduce": {
            "command": "python scripts/data_assets/build_coco2017_assets.py --output-root assets/datasets/coco_val2017_instances"
        },
    }
