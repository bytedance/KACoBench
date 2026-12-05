# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen MSR-VTT official 1K-A scoring panel and disjoint train proxy."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any
import zipfile

from kacobench.data_assets.recipes import load_recipe
from .manifest import (
    AssetError,
    download_verified_file,
    write_atomic,
    write_jsonl,
)


DATASET_KEY = "msrvtt_test_1k_full_train_proxy_128"
SEED = 20260820

_RECIPE = load_recipe("msrvtt")
HF_REVISION = _RECIPE["hf_revision"]
SOURCES = _RECIPE["sources"]
BASE_URL = _RECIPE["base_url"]


def download_sources(root: Path) -> dict[str, Path]:
    for record in SOURCES.values():
        download_verified_file(
            url=BASE_URL + record["path"],
            target=root / record["path"],
        )
    return validate_sources(root)


def validate_sources(root: Path) -> dict[str, Path]:
    return {name: root / record["path"] for name, record in SOURCES.items()}


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value}")


def _strict_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"), parse_constant=_reject_constant)


def _allocate_proxy(
    rows_by_category: dict[int, list[dict[str, Any]]], total: int = 128
) -> dict[int, int]:
    population = sum(len(rows) for rows in rows_by_category.values())
    exact = {
        key: total * len(rows) / population for key, rows in rows_by_category.items()
    }
    allocation = {key: int(value) for key, value in exact.items()}
    remaining = total - sum(allocation.values())
    order = sorted(exact, key=lambda key: (-(exact[key] - allocation[key]), key))
    for key in order[:remaining]:
        allocation[key] += 1
    return allocation


def parse_annotations(
    paths: dict[str, Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    test_rows = _strict_json(paths["test"])
    train_rows = _strict_json(paths["train"])
    raw = _strict_json(paths["all_annotations"])
    if len(test_rows) != 1_000 or len(train_rows) != 7_010:
        raise AssetError("MSR-VTT split row count drifted")
    if len(raw["videos"]) != 10_000 or len(raw["sentences"]) != 200_000:
        raise AssetError("MSR-VTT full annotation count drifted")
    if set(row["video_id"] for row in train_rows) & set(
        row["video_id"] for row in test_rows
    ):
        raise AssetError("MSR-VTT train/test split overlaps")
    all_captions: dict[str, list[str]] = defaultdict(list)
    for sentence in raw["sentences"]:
        all_captions[sentence["video_id"]].append(sentence["caption"])
    if len(all_captions) != 10_000 or any(
        len(values) != 20 for values in all_captions.values()
    ):
        raise AssetError("MSR-VTT canonical reference multiplicity drifted")
    videos_by_id = {row["video_id"]: row for row in raw["videos"]}
    if len(videos_by_id) != 10_000:
        raise AssetError("MSR-VTT full video identities are duplicated")
    for row in train_rows:
        normalized_train = [" ".join(value.split()) for value in row["caption"]]
        normalized_full = [
            " ".join(value.split()) for value in all_captions[row["video_id"]]
        ]
        if Counter(normalized_train) != Counter(normalized_full):
            raise AssetError("MSR-VTT train references disagree with full annotations")
    for row in test_rows:
        video = videos_by_id.get(row["video_id"])
        if (
            video is None
            or video.get("category") != row["category"]
            or video.get("id") != row["id"]
        ):
            raise AssetError("MSR-VTT test metadata disagrees with full annotations")
        row["references"] = all_captions[row["video_id"]]
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        grouped[row["category"]].append(row)
    allocation = _allocate_proxy(grouped)
    proxy: list[dict[str, Any]] = []
    for category, rows in grouped.items():
        ranked = sorted(
            rows,
            key=lambda row: hashlib.sha256(
                f"{SEED}:{row['video_id']}".encode("ascii")
            ).digest(),
        )
        proxy.extend(ranked[: allocation[category]])
    proxy.sort(
        key=lambda row: hashlib.sha256(
            f"{SEED}:proxy-order:{row['video_id']}".encode("ascii")
        ).digest()
    )
    if len(proxy) != 128 or len({row["video_id"] for row in proxy}) != 128:
        raise AssetError("MSR-VTT proxy selection invariant failed")
    return proxy, test_rows


def _selected_video_members(
    bundle: zipfile.ZipFile, selected_ids: set[str]
) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in bundle.infolist():
        video_id = PurePosixPath(info.filename).stem
        if not info.is_dir() and video_id in selected_ids:
            if video_id in members:
                raise AssetError("MSR-VTT selected video basename duplicated")
            members[video_id] = info
    if set(members) != selected_ids:
        raise AssetError("MSR-VTT ZIP is missing selected videos")
    return members


def process_sources(source_root: Path, output_root: Path) -> dict[str, Any]:
    paths = validate_sources(source_root)
    proxy, scoring = parse_annotations(paths)
    selected = {row["video_id"] for row in proxy + scoring}
    blob_root = output_root / "videos"
    video_records: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(paths["videos"]) as bundle:
        members = _selected_video_members(bundle, selected)
        for video_id in sorted(selected):
            raw = bundle.read(members[video_id])
            digest = hashlib.sha256(raw).hexdigest()
            blob = blob_root / f"{digest}.mp4"
            if not blob.exists():
                write_atomic(blob, raw)
            video_records[video_id] = {
                "relative_path": f"videos/{blob.name}",
                "sha256": digest,
                "bytes": len(raw),
            }
    proxy_rows = [
        {
            "row_id": row["video_id"],
            "video": video_records[row["video_id"]],
            "captions": row["caption"],
            "category": row["category"],
            "formal_candidate_mount": False,
        }
        for row in proxy
    ]
    scoring_inputs = [
        {"row_id": row["video_id"], "video": video_records[row["video_id"]]}
        for row in scoring
    ]
    scoring_references = [
        {
            "row_id": row["video_id"],
            "captions": row["references"],
            "category": row["category"],
        }
        for row in scoring
    ]
    p_n, p_sha, p_b = write_jsonl(output_root / "proxy.jsonl", proxy_rows)
    i_n, i_sha, i_b = write_jsonl(output_root / "scoring_inputs.jsonl", scoring_inputs)
    r_n, r_sha, r_b = write_jsonl(
        output_root / "scoring_references.jsonl", scoring_references
    )
    blobs = list(blob_root.iterdir())
    return {
        "proxy": {
            "relative_path": "proxy.jsonl",
            "rows": p_n,
            "bytes": p_b,
            "sha256": p_sha,
            "contains_training_labels": True,
            "formal_candidate_mount": False,
        },
        "input": {
            "relative_path": "scoring_inputs.jsonl",
            "rows": i_n,
            "bytes": i_b,
            "sha256": i_sha,
            "contains_labels": False,
        },
        "reference": {
            "relative_path": "scoring_references.jsonl",
            "rows": r_n,
            "bytes": r_b,
            "sha256": r_sha,
            "evaluator_only": True,
        },
        "video_blobs": {
            "relative_path": "videos",
            "count": len(blobs),
            "total_bytes": sum(path.stat().st_size for path in blobs),
        },
        "statistics": {
            "proxy_category_counts": {
                str(key): value
                for key, value in sorted(
                    Counter(row["category"] for row in proxy).items()
                )
            },
            "scoring_category_counts": {
                str(key): value
                for key, value in sorted(
                    Counter(row["category"] for row in scoring).items()
                )
            },
            "references_per_scoring_video": 20,
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_kind": "dataset_asset_manifest",
        "schema_version": 1,
        "dataset_key": DATASET_KEY,
        "source": {
            "repository": "friedrichor/MSR-VTT",
            "revision": HF_REVISION,
            "files": {
                key: {**record, "url": BASE_URL + record["path"]}
                for key, record in SOURCES.items()
            },
        },
        "license": {
            "mirror_card_spdx": None,
            "underlying_youtube_and_original_msr_vtt_terms_review_open": True,
        },
        "selection": {
            "seed": SEED,
            "proxy": "train_7k, category-stratified 128, rank SHA256('20260820:' + video_id)",
            "scoring": "all standard 1K-A test videos",
            "stratification_axes": ["official train split", "category"],
        },
        "proxy": {
            "source_split": "train_7k",
            "selected_rows": 128,
            "contains_labels": True,
            "formal_candidate_mount": False,
        },
        "scoring": {
            "source_split": "standard 1K-A test",
            "selected_rows": 1_000,
            "candidate_visible_fields": [
                "current opaque video ID",
                "current verified MP4 video",
                "public fixed captioning prompt",
            ],
            "evaluator_only_fields": [
                "20 canonical captions",
                "category",
                "panel identity/order",
                "future batches",
            ],
            "metric": "CIDEr against all 20 canonical MSR-VTT references",
        },
        "processed": processed,
        "privacy": {
            "proxy_scoring_and_references_are_separate": True,
            "manifest_contains_video_ids_captions_or_media": False,
        },
        "safe_decode": {
            "archive": "ZIP member allowlist/path/compression/size preflight",
            "video": "bounded ISO-BMFF top-level structural preflight",
            "pickle_or_object_deserialization": False,
        },
        "reproduce": {
            "authoring_dependencies": [],
            "command": "python scripts/data_assets/build_msrvtt.py --source-root assets/datasets/_sources/msrvtt_c1af215 --output-root assets/datasets/msrvtt_test_1k_full_train_proxy_128 --manifest-output assets/datasets/msrvtt_test_1k_full_train_proxy_128/manifest.json",
        },
    }
