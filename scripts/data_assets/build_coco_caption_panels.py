#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build frozen COCO caption panels for text-to-image and image captioning."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.coco2017 import (
    ANNOTATION_ARCHIVE,
    _strict_json,
    _opaque_id as val_opaque_id,
)  # noqa: E402
from kacobench.data_assets.coco2017_proxy import (
    _opaque_id as train_opaque_id,
    _parse_selected_train,
    _read_train_member,
)  # noqa: E402
from kacobench.data_assets.manifest import (
    AssetError,
    canonical_json_bytes,
    write_atomic,
    write_jsonl,
)  # noqa: E402

SEED = 20_260_820
CAPTION_MEMBERS = {
    "train": {
        "path": "annotations/captions_train2017.json",
        "bytes": 91_865_115,
        "sha256": "4b62086319480e0739ef390d04084515defb9c213ff13605a036061e33314317",
        "images": 118_287,
        "captions": 591_753,
    },
    "val": {
        "path": "annotations/captions_val2017.json",
        "bytes": 3_872_473,
        "sha256": "afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9",
        "images": 5_000,
        "captions": 25_014,
    },
}


def _read_member(archive_path: Path, split: str) -> dict[str, Any]:
    expected = CAPTION_MEMBERS[split]
    with zipfile.ZipFile(archive_path) as archive:
        root = _strict_json(archive.read(expected["path"]))
    if (
        len(root["images"]) != expected["images"]
        or len(root["annotations"]) != expected["captions"]
    ):
        raise AssetError("COCO caption row universe drifted")
    images: dict[int, dict[str, Any]] = {}
    for row in root["images"]:
        if row["id"] in images:
            raise AssetError("COCO caption image ids are not unique")
        images[row["id"]] = row
    captions: dict[int, list[dict[str, Any]]] = {image_id: [] for image_id in images}
    caption_ids = set()
    for row in root["annotations"]:
        if row["id"] in caption_ids:
            raise AssetError("COCO caption ids are not unique")
        caption_ids.add(row["id"])
        captions[row["image_id"]].append({"id": row["id"], "caption": row["caption"]})
    for values in captions.values():
        values.sort(key=lambda row: row["id"])
        if not values:
            raise AssetError("COCO caption image has no reference")
    return {"images": images, "captions": captions}


def _hash_key(canonical_sample_id: str) -> bytes:
    return hashlib.sha256(f"{SEED}:{canonical_sample_id}".encode("ascii")).digest()


def _quartiles(lengths: list[int]) -> tuple[int, int, int]:
    values = sorted(lengths)
    return tuple(values[(len(values) * numerator) // 4] for numerator in (1, 2, 3))


def _bin(length: int, cuts: tuple[int, int, int]) -> int:
    return sum(length > cut for cut in cuts)


def _select_t2i(
    captions: dict[int, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], tuple[int, int, int]]:
    flat = [row for rows in captions.values() for row in rows]
    cuts = _quartiles([len(row["caption"].split()) for row in flat])
    groups = {index: [] for index in range(4)}
    for row in flat:
        groups[_bin(len(row["caption"].split()), cuts)].append(row)
    selected = []
    for index in range(4):
        rows = sorted(
            groups[index],
            key=lambda row: (_hash_key(f"coco:val2017:caption:{row['id']}"), row["id"]),
        )
        selected.extend(rows[:64])
    return sorted(
        selected,
        key=lambda row: (_hash_key(f"coco:val2017:caption:{row['id']}"), row["id"]),
    ), cuts


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_bytes().splitlines():
        rows.append(json.loads(line))
    return rows


def build(output_root: Path) -> dict[str, Any]:
    raw = output_root / "_sources" / "coco2017"
    archive = raw / "annotations_trainval2017.zip"
    train = _read_member(archive, "train")
    val = _read_member(archive, "val")
    val_inputs_path = (
        output_root / "coco_val2017_instances" / "coco_val2017_inputs.jsonl"
    )
    val_inputs = {row["image_id"]: row for row in _load_jsonl(val_inputs_path)}
    train_proxy_ids = set(
        _parse_selected_train(_read_train_member(archive))["selected_ids"]
    )

    t2i_rows, cuts = _select_t2i(val["captions"])
    t2i_inputs = []
    t2i_references = []
    for row in t2i_rows:
        canonical = f"coco:val2017:caption:{row['id']}"
        sample_id = (
            "coco_t2i_" + hashlib.sha256(canonical.encode("ascii")).hexdigest()[:32]
        )
        generation_seed = int.from_bytes(
            hashlib.sha256(f"{SEED}:{canonical}:generation".encode("ascii")).digest()[
                :8
            ],
            "big",
        )
        t2i_inputs.append({"sample_id": sample_id, "prompt": row["caption"]})
        t2i_references.append(
            {
                "sample_id": sample_id,
                "generation_seed": generation_seed,
                "prompt_sha256": hashlib.sha256(
                    row["caption"].encode("utf-8")
                ).hexdigest(),
            }
        )
    train_caption_rows = [row for rows in train["captions"].values() for row in rows]
    t2i_proxy_rows = sorted(
        train_caption_rows,
        key=lambda row: (_hash_key(f"coco:train2017:caption:{row['id']}"), row["id"]),
    )[:128]
    t2i_proxy_inputs = []
    t2i_proxy_references = []
    for row in t2i_proxy_rows:
        canonical = f"coco:train2017:caption:{row['id']}"
        sample_id = (
            "coco_t2i_proxy_"
            + hashlib.sha256(canonical.encode("ascii")).hexdigest()[:32]
        )
        generation_seed = int.from_bytes(
            hashlib.sha256(f"{SEED}:{canonical}:generation".encode("ascii")).digest()[
                :8
            ],
            "big",
        )
        t2i_proxy_inputs.append({"sample_id": sample_id, "prompt": row["caption"]})
        t2i_proxy_references.append(
            {
                "sample_id": sample_id,
                "generation_seed": generation_seed,
                "prompt_sha256": hashlib.sha256(
                    row["caption"].encode("utf-8")
                ).hexdigest(),
            }
        )

    image_ids = sorted(
        val["images"],
        key=lambda image_id: (_hash_key(f"coco:val2017:image:{image_id}"), image_id),
    )[:1_000]
    caption_inputs = []
    caption_references = []
    for image_id in image_ids:
        opaque = val_opaque_id("image", str(image_id))
        source = val_inputs.get(opaque)
        if source is None:
            raise AssetError("COCO captioning selection lacks frozen image input")
        caption_inputs.append(dict(source))
        caption_references.append(
            {
                "image_id": opaque,
                "captions": [row["caption"] for row in val["captions"][image_id]],
            }
        )

    proxy_inputs = []
    proxy_references = []
    proxy_index = {
        row["image_id"]: row
        for row in _load_jsonl(
            output_root / "coco_train2017_proxy" / "coco_train2017_proxy_inputs.jsonl"
        )
    }
    for image_id in sorted(
        train_proxy_ids,
        key=lambda value: (_hash_key(f"coco:train2017:image:{value}"), value),
    ):
        opaque = train_opaque_id("image", image_id)
        proxy_inputs.append(proxy_index[opaque])
        proxy_references.append(
            {
                "image_id": opaque,
                "captions": [row["caption"] for row in train["captions"][image_id]],
            }
        )

    processed = output_root / "coco_caption_panels"
    receipts = {}
    for key, rows in (
        ("t2i_inputs", t2i_inputs),
        ("t2i_references", t2i_references),
        ("t2i_proxy_inputs", t2i_proxy_inputs),
        ("t2i_proxy_references", t2i_proxy_references),
        ("caption_inputs", caption_inputs),
        ("caption_references", caption_references),
        ("caption_proxy_inputs", proxy_inputs),
        ("caption_proxy_references", proxy_references),
    ):
        path = processed / f"{key}.jsonl"
        count, digest, size = write_jsonl(path, rows)
        receipts[key] = {
            "path": path.name,
            "rows": count,
            "bytes": size,
            "sha256": digest,
        }
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": "coco2017_caption_panels_v1",
        "status": "PASS_GATED",
        "source": {
            "repository": "https://cocodataset.org/#download",
            "revision": "COCO 2017 official annotation S3 object pinned by SHA-256",
            "annotation_archive": dict(ANNOTATION_ARCHIVE),
            "caption_members": CAPTION_MEMBERS,
        },
        "text_to_image": {
            "slot": "V5",
            "proxy": {
                "source_split": "train2017 captions",
                "selection": "SHA256(seed:canonical train caption id), tie by caption id; first 128",
                "selected_rows": 128,
                "candidate_visible_during_development": True,
                "formal_candidate_mount": False,
                "input": receipts["t2i_proxy_inputs"],
                "reference": receipts["t2i_proxy_references"],
            },
            "scoring": {
                "source_split": "val2017 captions",
                "selection": "four whitespace-token-length quartiles, 64 per quartile; SHA256(seed:canonical caption id), then canonical id tie-break",
                "length_quartile_cuts": list(cuts),
                "selected_rows": 256,
                "candidate_visible_fields": ["current prompt only"],
                "evaluator_only_fields": [
                    "sample identity",
                    "generation seed",
                    "future prompts",
                ],
                "metric": "CLIPScore mean",
                "input": receipts["t2i_inputs"],
                "reference": {**receipts["t2i_references"], "evaluator_only": True},
            },
        },
        "image_captioning": {
            "slot": "M1-2",
            "proxy": {
                "source_split": "train2017",
                "selection": "same category-first 80-image public proxy as the COCO detection asset",
                "selected_rows": 80,
                "formal_candidate_mount": False,
                "input": receipts["caption_proxy_inputs"],
                "reference": receipts["caption_proxy_references"],
            },
            "scoring": {
                "source_split": "val2017",
                "selection": "SHA256(seed:canonical image id), tie by image id; first 1000 images",
                "selected_rows": 1_000,
                "candidate_visible_fields": ["current decoded image tensor only"],
                "evaluator_only_fields": [
                    "all official captions sorted by caption id",
                    "sample identity",
                    "future images",
                ],
                "metric": "CIDEr",
                "input": receipts["caption_inputs"],
                "reference": {**receipts["caption_references"], "evaluator_only": True},
            },
        },
        "privacy": {
            "input_and_reference_files_separate": True,
            "manifest_contains_samples": False,
            "worker_receives_current_unlabeled_input_only": True,
            "private_generation_seed_evaluator_only": True,
        },
        "license": {
            "status": "MIXED_PER_IMAGE_LICENSE_MATRIX",
            "uniform_spdx": None,
            "license_review_open": True,
            "redistribution_of_samples_claimed": False,
        },
        "reproduce": {
            "command": "python scripts/data_assets/build_coco_caption_panels.py --output-root assets/datasets"
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    payload = canonical_json_bytes(build(args.output_root))
    if args.manifest_output:
        write_atomic(args.manifest_output, payload)
    write_atomic(args.output_root / "coco_caption_panels" / "manifest.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
