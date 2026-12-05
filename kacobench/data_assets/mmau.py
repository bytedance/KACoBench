# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen MMAU v05.15.25 test-mini data asset."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import (
    AssetError,
    download_verified_file,
    write_atomic,
    write_jsonl,
)


DATASET_KEY = "mmau_v05_15_25_test_mini_full"

_RECIPE = load_recipe("mmau")
OFFICIAL_REVISION = _RECIPE["official_revision"]
HF_REVISION = _RECIPE["hf_revision"]
SOURCES = _RECIPE["sources"]
EXPECTED_TASK_COUNTS = {"music": 334, "sound": 333, "speech": 333}


def download_sources(root: Path) -> dict[str, Path]:
    for record in SOURCES.values():
        download_verified_file(
            url=record["url"],
            target=root / record["path"],
        )
    return validate_sources(root)


def validate_sources(root: Path) -> dict[str, Path]:
    return {name: root / record["path"] for name, record in SOURCES.items()}


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value}")


def _strict_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"), parse_constant=_reject_constant)


def _audio_geometry(raw: bytes) -> dict[str, Any]:
    import soundfile as sf

    info = sf.info(io.BytesIO(raw))
    return {
        "format": info.format.lower(),
        "subtype": info.subtype,
        "channels": info.channels,
        "sample_rate_hz": info.samplerate,
        "frames": info.frames,
    }


def parse_sources(paths: dict[str, Path]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(paths["parquet"])
    if parquet.metadata.num_rows != 1_000:
        raise AssetError("MMAU Parquet row count drifted")
    mirror = parquet.read().to_pylist()
    official = _strict_json(paths["official_json"])
    if len(official) != 1_000:
        raise AssetError("MMAU official row count drifted")
    official_by_id = {row["id"]: row for row in official}
    if len(official_by_id) != 1_000:
        raise AssetError("MMAU official IDs are duplicated")
    rows: list[dict[str, Any]] = []
    choice_prefixes = tuple(f"({chr(65 + index)}) " for index in range(8))
    for index, row in enumerate(mirror):
        attributes = json.loads(
            row["other_attributes"], parse_constant=_reject_constant
        )
        row_id = attributes.get("id")
        truth = official_by_id[row_id]
        question = row.get("instruction")
        encoded_answer = row.get("answer")
        choices = [
            choice[len(choice_prefixes[choice_index]) :]
            for choice_index, choice in enumerate(row.get("choices"))
        ]
        # The answer letter becomes answer_index; pin it to a real choice label.
        if encoded_answer[:4] not in choice_prefixes:
            raise AssetError(f"MMAU row {index} encoded answer invalid")
        answer_index = ord(encoded_answer[1]) - 65
        expected = truth["choices"]
        if (
            question != truth["question"]
            or choices != expected
            or choices[answer_index] != truth["answer"]
            or encoded_answer[4:] != truth["answer"]
        ):
            raise AssetError(f"MMAU official/mirror metadata mismatch at row {index}")
        for key in (
            "dataset",
            "split",
            "category",
            "task",
            "difficulty",
            "sub-category",
        ):
            if attributes.get(key) != truth.get(key):
                raise AssetError(f"MMAU {key} mismatch at row {index}")
        audio = row.get("context")
        if type(audio) is dict:
            audio = audio["bytes"]
        geometry = _audio_geometry(audio)
        digest = hashlib.sha256(audio).hexdigest()
        rows.append(
            {
                "row_id": row_id,
                "question": question,
                "choices": choices,
                "audio": audio,
                "audio_sha256": digest,
                "audio_geometry": geometry,
                "answer": truth["answer"],
                "answer_index": answer_index,
                "task": truth.get("task"),
                "difficulty": truth.get("difficulty"),
                "subcategory": truth.get("sub-category"),
                "dataset": truth["dataset"],
            }
        )
    if Counter(row["task"] for row in rows) != Counter(EXPECTED_TASK_COUNTS):
        raise AssetError("MMAU task distribution drifted")
    if len({row["row_id"] for row in rows}) != 1_000:
        raise AssetError("MMAU IDs are duplicated")
    return rows


def process_sources(source_root: Path, output_root: Path) -> dict[str, Any]:
    rows = parse_sources(validate_sources(source_root))
    blob_root = output_root / "audio"
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    for row in rows:
        blob = blob_root / f"{row['audio_sha256']}.{row['audio_geometry']['format']}"
        if not blob.exists():
            write_atomic(blob, row["audio"])
        inputs.append(
            {
                "row_id": row["row_id"],
                "question": row["question"],
                "choices": row["choices"],
                "audio": {
                    "relative_path": f"audio/{blob.name}",
                    "sha256": row["audio_sha256"],
                    "bytes": len(row["audio"]),
                    **row["audio_geometry"],
                },
            }
        )
        references.append(
            {
                "row_id": row["row_id"],
                "answer": row["answer"],
                "answer_index": row["answer_index"],
                "choices": row["choices"],
                "task": row["task"],
                "difficulty": row["difficulty"],
                "subcategory": row["subcategory"],
                "source_dataset": row["dataset"],
            }
        )
    i_n, i_sha, i_b = write_jsonl(output_root / "mmau_inputs.jsonl", inputs)
    r_n, r_sha, r_b = write_jsonl(output_root / "mmau_references.jsonl", references)
    blobs = list(blob_root.iterdir())
    return {
        "input": {
            "relative_path": "mmau_inputs.jsonl",
            "rows": i_n,
            "bytes": i_b,
            "sha256": i_sha,
            "contains_labels": False,
        },
        "reference": {
            "relative_path": "mmau_references.jsonl",
            "rows": r_n,
            "bytes": r_b,
            "sha256": r_sha,
            "evaluator_only": True,
        },
        "audio_blobs": {
            "relative_path": "audio",
            "count": len(blobs),
            "total_bytes": sum(path.stat().st_size for path in blobs),
        },
        "statistics": {
            "task_counts": dict(sorted(Counter(row["task"] for row in rows).items())),
            "difficulty_counts": dict(
                sorted(Counter(row["difficulty"] for row in rows).items())
            ),
            "source_dataset_count": len({row["dataset"] for row in rows}),
            "total_audio_frames": sum(row["audio_geometry"]["frames"] for row in rows),
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "status": "PASS_GATED",
        "source": {
            "official_repository": "https://github.com/Sakshi113/MMAU",
            "official_revision": OFFICIAL_REVISION,
            "dataset_repository": "gamma-lab-umd/MMAU-test-mini",
            "dataset_revision": HF_REVISION,
            "release": "v05.15.25",
            "files": SOURCES,
        },
        "license": {
            "repository_spdx": "Apache-2.0",
            "dataset_card_spdx": "CC-BY-NC-4.0",
            "underlying_source_terms_review_open": True,
        },
        "selection": {
            "scoring": "all 1,000 test-mini rows in pinned Parquet order",
            "sampled": False,
            "seed": None,
            "task_counts": EXPECTED_TASK_COUNTS,
        },
        "proxy": {
            "status": "NEEDS_REVIEW",
            "source_split": None,
            "selected_rows": 0,
            "formal_candidate_mount": False,
            "reason": "MMAU publishes only the benchmark test/test-mini assets; no scoring row was exposed as proxy",
        },
        "scoring": {
            "source_split": "test-mini",
            "selected_rows": 1_000,
            "candidate_visible_fields": [
                "current opaque row_id",
                "current verified PCM WAV",
                "current question",
                "current answer choices",
            ],
            "evaluator_only_fields": [
                "answer text/index",
                "task/difficulty/subcategory",
                "panel membership/order",
                "future batches",
            ],
            "metric": "multiple-choice accuracy with the pinned official lowercase Unicode word-token set matcher; report speech/sound/music components",
        },
        "processed": processed,
        "privacy": {
            "input_and_reference_files_are_separate": True,
            "manifest_contains_questions_answers_or_audio": False,
            "public_lookup_risk": "OPEN_FOR_ADMISSION",
        },
        "safe_decode": {
            "source_format": "bounded Apache Parquet cross-checked against strict official JSON",
            "audio_format": "bounded WAV/MP3 decoded and finite-checked with libsndfile before publication",
            "pickle_or_object_deserialization": False,
        },
        "integration_open": {
            "no_proxy_exception": True,
            "underlying_source_license_review": True,
            "official_prompt_and_matcher_wiring": True,
            "independent_worker_transport": True,
            "formal_quality_and_timing_validation": True,
        },
        "reference_run": {
            "network_required": False,
            "upload_verified": False,
            "reason": "No remote asset transfer was performed by this preparation step",
        },
        "reproduce": {
            "authoring_dependencies": ["pyarrow==24.0.0", "soundfile==0.14.0", "numpy"],
            "command": "python scripts/data_assets/build_mmau.py --source-root assets/datasets/_sources/mmau_v05_15_25_ccd9696 --output-root assets/datasets/mmau_v05_15_25_test_mini_full --manifest-output assets/datasets/mmau_v05_15_25_test_mini_full/manifest.json",
        },
    }
