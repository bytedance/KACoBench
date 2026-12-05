# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Author LibriSpeech clean train proxy and complete test-clean scoring assets."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, download_verified_file, sha256_file, write_jsonl
from kacobench.data_assets import librispeech_audio_sidecar as audio_sidecar


DATASET_KEY = "librispeech_clean_train_proxy_test_scoring"

_RECIPE = load_recipe("librispeech")
REVISION = _RECIPE["revision"]
REPOSITORY = _RECIPE["repository"]
SEED = 20260820
PROXY_ROWS = 128
SOURCES = _RECIPE["sources"]


def download_sources(source_root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for name, record in SOURCES.items():
        target = source_root / record["path"]
        url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{record['repository_path']}"
        download_verified_file(
            url=url,
            target=target,
        )
        result[name] = target
    return result


def validate_sources(source_root: Path) -> dict[str, Path]:
    return {name: source_root / record["path"] for name, record in SOURCES.items()}


def _read_parquet(path: Path, expected_rows: int) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != expected_rows:
        raise AssetError("LibriSpeech Parquet row count drifted")
    return parquet.read(
        columns=["audio", "text", "speaker_id", "chapter_id", "id"]
    ).to_pylist()


def _metadata_frames(raw: bytes) -> int:
    import soundfile as sf

    return int(sf.info(io.BytesIO(raw)).frames)


def select_proxy(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata = []
    for row in rows:
        raw = row["audio"]["bytes"]
        frames = _metadata_frames(raw)
        digest = hashlib.sha256(raw).hexdigest()
        rank = hashlib.sha256(
            f"{SEED}|proxy|{row['id']}|{digest}".encode("ascii")
        ).hexdigest()
        metadata.append((frames, row["id"], rank, row))
    metadata.sort(key=lambda item: (item[0], item[1]))
    selected = []
    ranges = []
    for quartile in range(4):
        start = quartile * len(metadata) // 4
        end = (quartile + 1) * len(metadata) // 4
        bucket = metadata[start:end]
        chosen = sorted(bucket, key=lambda item: item[2])[:32]
        selected.extend((quartile, item) for item in chosen)
        ranges.append(
            {
                "quartile": quartile,
                "source_rows": len(bucket),
                "minimum_frames": bucket[0][0],
                "maximum_frames": bucket[-1][0],
            }
        )
    selected.sort(
        key=lambda item: hashlib.sha256(
            f"{SEED}|proxy-order|{item[1][1]}".encode("ascii")
        ).hexdigest()
    )
    result = [item[1][3] for item in selected]
    return result, {
        "source_rows": len(rows),
        "selected_rows": len(result),
        "duration_quartiles": ranges,
        "selected_unique_speakers": len({row["speaker_id"] for row in result}),
        "selected_total_frames": sum(
            _metadata_frames(row["audio"]["bytes"]) for row in result
        ),
    }


def _materialize_split(
    rows: list[dict[str, Any]], output_root: Path, stem: str, *, expose_transcript: bool
) -> dict[str, Any]:
    recipe_path = output_root / f"{stem}.json"
    sidecar = audio_sidecar.materialize_librispeech_audio_sidecar(
        rows, recipe_path, record_key_field="id"
    )
    references = sidecar.record_references()
    candidate_rows = []
    evaluator_rows = []
    for row, reference in zip(rows, references, strict=True):
        item = {"row_id": row["id"], **reference}
        candidate_rows.append(item)
        evaluator_rows.append({"row_id": row["id"], "transcript": row["text"]})
    input_count, input_sha, input_bytes = write_jsonl(
        output_root / f"{stem}_inputs.jsonl", candidate_rows
    )
    ref_count, ref_sha, ref_bytes = write_jsonl(
        output_root / f"{stem}_references.jsonl", evaluator_rows
    )
    manifest_path = audio_sidecar.sidecar_layout(recipe_path).manifest_path
    blob_dir = audio_sidecar.sidecar_layout(recipe_path).blob_dir
    blob_paths = sorted(blob_dir.iterdir())
    return {
        "input": {
            "relative_path": f"{stem}_inputs.jsonl",
            "rows": input_count,
            "bytes": input_bytes,
            "sha256": input_sha,
            "contains_labels": expose_transcript,
        },
        "reference": {
            "relative_path": f"{stem}_references.jsonl",
            "rows": ref_count,
            "bytes": ref_bytes,
            "sha256": ref_sha,
            "evaluator_only": not expose_transcript,
        },
        "audio_sidecar": {
            "relative_path": manifest_path.name,
            "format": audio_sidecar.SIDECAR_FORMAT,
            "version": audio_sidecar.SIDECAR_VERSION,
            "records": len(sidecar.records),
            "bytes": manifest_path.stat().st_size,
            "sha256": sha256_file(manifest_path),
        },
        "audio_blobs": {
            "relative_path": blob_dir.name,
            "count": len(blob_paths),
            "total_bytes": sum(path.stat().st_size for path in blob_paths),
        },
    }


def process_sources(source_root: Path, output_root: Path) -> dict[str, Any]:
    sources = validate_sources(source_root)
    test_rows = _read_parquet(sources["test"], SOURCES["test"]["rows"])
    train_rows = _read_parquet(
        sources["proxy_train_shard"], SOURCES["proxy_train_shard"]["rows"]
    )
    if {row["id"] for row in test_rows} & {row["id"] for row in train_rows}:
        raise AssetError("LibriSpeech proxy and scoring identities overlap")
    proxy_rows, proxy_statistics = select_proxy(train_rows)
    output_root.mkdir(parents=True, exist_ok=True)
    scoring = _materialize_split(
        test_rows, output_root, "librispeech_test_clean", expose_transcript=False
    )
    proxy = _materialize_split(
        proxy_rows, output_root, "librispeech_train100_proxy", expose_transcript=True
    )
    return {"scoring": scoring, "proxy": proxy, "proxy_statistics": proxy_statistics}


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    source_files = []
    for record in SOURCES.values():
        source_files.append(
            dict(
                record,
                url=f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{record['repository_path']}",
            )
        )
    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "status": "PASS",
        "source": {
            "repository": "openslr/librispeech_asr",
            "revision": REVISION,
            "config": "clean",
            "files": source_files,
        },
        "license": {"spdx": "CC-BY-4.0", "verified_from_pinned_dataset_card": True},
        "selection": {
            "scoring": {
                "split": "test",
                "rows": 2_620,
                "rule": "all rows in pinned physical Parquet order",
                "sampled": False,
            },
            "proxy": {
                "split": "train.100 shard 0000",
                "source_rows": 2_039,
                "rows": PROXY_ROWS,
                "seed": SEED,
                "strata": "decoded-duration quartiles",
                "within_stratum": "lowest SHA-256(seed|proxy|utterance_id|FLAC_sha256)",
            },
            "proxy_scoring_overlap": 0,
        },
        "proxy": {
            "status": "PASS",
            "source_split": "train.100",
            "selected_rows": PROXY_ROWS,
            "contains_training_transcripts": True,
            "formal_candidate_mount": False,
        },
        "scoring": {
            "source_split": "test-clean",
            "selected_rows": 2_620,
            "candidate_visible_fields": [
                "current opaque row_id",
                "current verified mono 16 kHz waveform through content-addressed FLAC reference",
            ],
            "evaluator_only_fields": [
                "reference transcript",
                "panel membership/order",
                "future batches",
            ],
            "metric": "kaco_upper_space_corpus_wer_v1 (uppercase, trim/collapse whitespace, micro word errors / reference words)",
        },
        "processed": processed,
        "privacy": {
            "input_and_reference_files_are_separate": True,
            "manifest_contains_transcripts": False,
            "public_lookup_risk": "OPEN_FOR_ADMISSION",
        },
        "safe_decode": {
            "source_format": "bounded Apache Parquet",
            "audio_format": audio_sidecar.SIDECAR_FORMAT,
            "native_geometry": "mono 16000 Hz FLAC",
            "pickle_or_object_deserialization": False,
        },
        "integration_open": {
            "processor_decoder_parity": True,
            "public_lookup_mitigation": True,
            "formal_quality_and_timing_validation": True,
        },
        "reference_run": {
            "network_required": False,
            "upload_verified": False,
            "reason": "No remote asset transfer was performed by this preparation step",
        },
        "reproduce": {
            "authoring_dependencies": ["pyarrow==24.0.0", "soundfile"],
            "command": "python scripts/data_assets/build_librispeech_clean.py --source-root assets/datasets/_sources/librispeech_clean_71cacbfb --output-root assets/datasets/librispeech_clean_train_proxy_test_scoring --manifest-output assets/datasets/librispeech_clean_train_proxy_test_scoring/manifest.json",
        },
    }
