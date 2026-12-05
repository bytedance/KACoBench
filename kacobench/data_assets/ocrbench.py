# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen OCRBench v1 full 1,000-question data asset."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import (
    AssetError,
    download_verified_file,
    write_atomic,
    write_jsonl,
)


DATASET_KEY = "ocrbench_v1_full_1000"

_RECIPE = load_recipe("ocrbench")
HF_REVISION = _RECIPE["hf_revision"]
OFFICIAL_REVISION = _RECIPE["official_revision"]
SOURCES = _RECIPE["sources"]
EXPECTED_TYPE_COUNTS = {
    "Regular Text Recognition": 50,
    "Irregular Text Recognition": 50,
    "Artistic Text Recognition": 50,
    "Handwriting Recognition": 50,
    "Digit String Recognition": 50,
    "Non-Semantic Text Recognition": 50,
    "Scene Text-centric VQA": 200,
    "Doc-oriented VQA": 200,
    "Key Information Extraction": 200,
    "Handwritten Mathematical Expression Recognition": 100,
}


def download_sources(root: Path) -> dict[str, Path]:
    for record in SOURCES.values():
        download_verified_file(
            url=record["url"],
            target=root / record["path"],
        )
    return source_paths(root)


def source_paths(root: Path) -> dict[str, Path]:
    return {name: root / record["path"] for name, record in SOURCES.items()}


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def _image_size(raw: bytes) -> tuple[int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as image:
        return image.size


def parse_sources(paths: dict[str, Path]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    mirror = pq.ParquetFile(paths["mirror"]).read().to_pylist()
    official = json.loads(
        paths["official_json"].read_text("utf-8"), parse_constant=_reject_constant
    )
    if len(official) != 1_000 or len(mirror) != 1_000:
        raise AssetError("OCRBench official/mirror row count drifted")
    rows = []
    type_counts = {key: 0 for key in EXPECTED_TYPE_COUNTS}
    for index, (row, truth) in enumerate(zip(mirror, official, strict=True)):
        answers = (
            truth["answers"] if type(truth["answers"]) is list else [truth["answers"]]
        )
        if (
            row["dataset"] != truth["dataset_name"]
            or row["question"] != truth["question"]
            or row["question_type"] != truth["type"]
            or row["answer"] != answers
        ):
            raise AssetError(
                f"OCRBench official/mirror metadata mismatch at row {index}"
            )
        # An empty question or accepted answer would silently change substring scoring.
        if not row["question"] or any(
            type(answer) is not str or not answer for answer in answers
        ):
            raise AssetError(f"OCRBench row {index} text invalid")
        image = row["image"]
        width, height = _image_size(image["bytes"])
        digest = hashlib.sha256(image["bytes"]).hexdigest()
        row_id = (
            "ocrbench_"
            + hashlib.sha256(
                f"{index}|{digest}|{row['question']}".encode("utf-8")
            ).hexdigest()[:24]
        )
        rows.append(
            {
                "row_id": row_id,
                "question": row["question"],
                "image": image["bytes"],
                "image_sha256": digest,
                "width": width,
                "height": height,
                "answers": answers,
                "dataset": row["dataset"],
                "question_type": row["question_type"],
            }
        )
        type_counts[row["question_type"]] += 1
    if type_counts != EXPECTED_TYPE_COUNTS:
        raise AssetError("OCRBench question-type distribution drifted")
    return rows


def process_sources(source_root: Path, output_root: Path) -> dict[str, Any]:
    rows = parse_sources(source_paths(source_root))
    blob_root = output_root / "images"
    inputs, references = [], []
    for row in rows:
        blob = blob_root / f"{row['image_sha256']}.jpg"
        if not blob.exists():
            write_atomic(blob, row["image"])
        inputs.append(
            {
                "row_id": row["row_id"],
                "question": row["question"],
                "image": {
                    "relative_path": f"images/{blob.name}",
                    "sha256": row["image_sha256"],
                    "bytes": len(row["image"]),
                    "width": row["width"],
                    "height": row["height"],
                },
            }
        )
        references.append(
            {
                "row_id": row["row_id"],
                "answers": row["answers"],
                "dataset": row["dataset"],
                "question_type": row["question_type"],
            }
        )
    i_n, i_sha, i_b = write_jsonl(output_root / "ocrbench_inputs.jsonl", inputs)
    r_n, r_sha, r_b = write_jsonl(output_root / "ocrbench_references.jsonl", references)
    blobs = list(blob_root.iterdir())
    return {
        "input": {
            "relative_path": "ocrbench_inputs.jsonl",
            "rows": i_n,
            "bytes": i_b,
            "sha256": i_sha,
            "contains_labels": False,
        },
        "reference": {
            "relative_path": "ocrbench_references.jsonl",
            "rows": r_n,
            "bytes": r_b,
            "sha256": r_sha,
            "evaluator_only": True,
        },
        "image_blobs": {
            "relative_path": "images",
            "count": len(blobs),
            "total_bytes": sum(path.stat().st_size for path in blobs),
        },
        "statistics": {
            "question_type_counts": EXPECTED_TYPE_COUNTS,
            "source_datasets": len({row["dataset"] for row in rows}),
            "maximum_encoded_image_bytes": max(len(row["image"]) for row in rows),
            "maximum_pixels": max(row["width"] * row["height"] for row in rows),
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "status": "PASS_GATED",
        "source": {
            "official_repository": "https://github.com/qywh2023/OCRbench",
            "official_revision": OFFICIAL_REVISION,
            "image_mirror": "echo840/OCRBench",
            "mirror_revision": HF_REVISION,
            "files": SOURCES,
        },
        "license": {
            "repository_spdx": "MIT",
            "underlying_25_dataset_terms_review_open": True,
        },
        "selection": {
            "scoring": "all 1,000 rows in official OCRBench.json order",
            "sampled": False,
            "seed": None,
            "question_type_counts": EXPECTED_TYPE_COUNTS,
        },
        "proxy": {
            "status": "NEEDS_REVIEW",
            "source_split": None,
            "selected_rows": 0,
            "formal_candidate_mount": False,
            "reason": "OCRBench v1 publishes only benchmark test rows; no scoring rows were exposed as proxy",
        },
        "scoring": {
            "source_split": "official OCRBench v1 full",
            "selected_rows": 1_000,
            "candidate_visible_fields": [
                "current opaque row_id",
                "current verified JPEG image",
                "current question",
            ],
            "evaluator_only_fields": [
                "accepted answers",
                "question type/dataset routing",
                "panel membership/order",
                "future batches",
            ],
            "metric": "OCRBench total score (0..1000), official case-insensitive stripped substring match; HME removes all spaces/newlines before substring match",
        },
        "processed": processed,
        "privacy": {
            "input_and_reference_files_are_separate": True,
            "manifest_contains_questions_or_answers": False,
            "public_lookup_risk": "OPEN_FOR_ADMISSION",
        },
        "safe_decode": {
            "source_format": "bounded Apache Parquet plus cross-checked strict JSON",
            "image_format": "verified RGB JPEG, <=40M pixels and <=3MB encoded",
            "pickle_or_object_deserialization": False,
        },
        "integration_open": {
            "underlying_dataset_license_review": True,
            "official_prompt_and_output_normalization_wiring": True,
            "independent_worker_transport": True,
            "formal_quality_and_timing_validation": True,
        },
        "reference_run": {
            "network_required": False,
            "upload_verified": False,
            "reason": "No remote asset transfer was performed by this preparation step",
        },
        "reproduce": {
            "authoring_dependencies": ["pyarrow==24.0.0", "Pillow"],
            "command": "python scripts/data_assets/build_ocrbench.py --source-root assets/datasets/_sources/ocrbench_92a54bd --output-root assets/datasets/ocrbench_v1_full_1000 --manifest-output assets/datasets/ocrbench_v1_full_1000/manifest.json",
        },
    }
