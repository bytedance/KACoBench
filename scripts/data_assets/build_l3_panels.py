#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build deterministic L3 evaluation panels from prepared source datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assets.asset_utils import install_asset
from kacobench.inputs.l3.public_panel import voxtral_public_examples

BASE_DATASETS = {
    "ocrbench_v1_full_1000",
    "coco_val2017_instances",
    "olmocr_bench_official_full_1403",
    "mmau_v05_15_25_test_mini_full",
    "fleurs_de_en_alignment",
    "msrvtt_test_1k_full_train_proxy_128",
    "coco_caption_panels",
    "coco_train2017_proxy",
}


def _runtime_files(data_root: Path, metadata: dict):
    """Yield supporting files in dependency order, using the existing case bindings."""
    for slot in ("V1", "M1-1", "A2", "VD1", "V2", "M1-2", "A3", "V5"):
        meta = metadata[slot]
        evaluation = meta["eval"]
        asset = evaluation["dataset_asset"]
        root = Path(asset["dataset_key"])
        fixture = evaluation["self_check_fixture"]
        public = Path(fixture["dataset_key"]) / fixture.get("source_subdir", "")
        for name in fixture.get("files", {}).values():
            yield public / name
        if slot == "V5":
            continue
        if slot == "M1-2":
            for role in ("input", "reference"):
                yield root / asset[role]["path"]
        name = asset["input"].get("relative_path") or asset["input"]["path"]
        rows = _read_jsonl(data_root / root / name)
        if slot == "V1":
            for row in rows:
                yield root / row["image"]["relative_path"]
        elif slot == "M1-1":
            for row in rows:
                yield root / row["pdf_path"]
        elif slot == "A2":
            for row in rows:
                yield root / row["audio"]["relative_path"]
            files = fixture["files"]
            inputs, references = _aligned(
                data_root / public, files["inputs"], files["references"], "row_id"
            )
            examples = voxtral_public_examples(
                public,
                zip(inputs, references, strict=True),
                {row["row_id"] for row in rows},
                fixture["max_examples"],
            )
            for row in examples:
                yield Path(row["_audio_path"])
        elif slot == "VD1":
            yield public / fixture["relative_path"]
            proxy = _read_jsonl(data_root / public / fixture["relative_path"])
            for row in rows + proxy[: fixture["max_examples"]]:
                yield root / row["video"]["relative_path"]
        elif slot in {"V2", "M1-2"}:
            if slot == "V2":
                for leaf in ("inputs", "references"):
                    yield public / f"coco_train2017_proxy_{leaf}.jsonl"
                train = _read_jsonl(
                    data_root / public / "coco_train2017_proxy_inputs.jsonl"
                )
                image_groups = [(public / "images", train), (root / "images", rows)]
            else:
                cap = evaluation["final_panel"]["loader_max_examples"]
                image_groups = [(Path(asset["image_root"]), rows[:cap])]
            for image_root, images in image_groups:
                for row in images:
                    digest = row["image_sha256"]
                    yield image_root / digest[:2] / (digest + ".jpg")
        elif slot == "A3":
            for row in rows:
                yield root / "scoring" / row["audio_path"]
            proxy = _read_jsonl(data_root / public / fixture["files"]["inputs"])
            for row in proxy[: fixture["max_examples"]]:
                yield public / row["audio_path"]


def _publish_runtime(source: Path, destination: Path, verify_only: bool):
    metadata = {}
    for path in (ROOT / "cases/l3").rglob("meta.json"):
        meta = json.loads(path.read_text())
        metadata[meta["slot"]] = meta
    for relative in _runtime_files(destination, metadata):
        if verify_only:
            path = destination / relative
            if not path.is_file():
                raise FileNotFoundError(f"missing independent evaluation file: {path}")
        else:
            install_asset(source, destination, relative)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(
        (json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )
    if path.exists() or path.is_symlink():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"CONFLICT existing panel differs: {path}; preserved")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    return {
        "relative_path": str(path),
        "rows": len(rows),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _aligned(root: Path, public_name: str, reference_name: str, id_key: str):
    public = _read_jsonl(root / public_name)
    reference = _read_jsonl(root / reference_name)
    if len(public) != len(reference):
        raise ValueError(f"unaligned row counts below {root}")
    for left, right in zip(public, reference, strict=True):
        if left.get(id_key) != right.get(id_key):
            raise ValueError(f"unaligned {id_key} below {root}")
    return public, reference


def _stratified_indices(
    rows: list[dict], key: Callable[[dict], str], quotas: dict[str, int]
):
    counts: Counter[str] = Counter()
    selected: list[int] = []
    for index, row in enumerate(rows):
        stratum = str(key(row))
        if stratum in quotas and counts[stratum] < quotas[stratum]:
            selected.append(index)
            counts[stratum] += 1
    if dict(counts) != quotas:
        raise ValueError(f"stratified selection incomplete: {dict(counts)} != {quotas}")
    return selected


def _emit_pair(
    data_root: Path,
    dataset_key: str,
    public: list[dict],
    reference: list[dict],
    output_public: str,
    output_reference: str,
    indices: list[int],
) -> dict:
    root = data_root / dataset_key
    selected_public = [public[index] for index in indices]
    selected_reference = [reference[index] for index in indices]
    input_identity = _write_jsonl(root / output_public, selected_public)
    reference_identity = _write_jsonl(root / output_reference, selected_reference)
    input_identity["relative_path"] = output_public
    reference_identity["relative_path"] = output_reference
    reference_identity["evaluator_only"] = True
    return {
        "dataset_key": dataset_key,
        "input": input_identity,
        "reference": reference_identity,
    }


def _panels_ready(data_root: Path) -> bool:
    """Read the current case bindings; a local preparation receipt is optional."""
    bindings = {}

    def visit(value, key=None):
        if isinstance(value, dict):
            key = value.get("dataset_key", key)
            name = value.get("relative_path")
            if (
                key
                and isinstance(name, str)
                and (
                    "scoring_panel" in Path(name).parts
                    or Path(name).parts[:2] == ("scoring", "panel")
                )
            ):
                bindings[(key, name)] = value.get("rows")
            for child in value.values():
                visit(child, key)
        elif isinstance(value, list):
            for child in value:
                visit(child, key)

    repo = Path(__file__).resolve().parents[2]
    for meta in (repo / "cases/l3").rglob("meta.json"):
        visit(json.loads(meta.read_text()))
    if not bindings:
        return False
    try:
        for (key, name), rows in bindings.items():
            path = data_root / key / name
            if not path.is_file() or path.stat().st_size == 0:
                return False
            if rows is not None and len(_read_jsonl(path)) != rows:
                return False
        rows = _read_jsonl(
            data_root / "fleurs_de_en_alignment/scoring/panel/inputs_320.jsonl"
        )
        audio = data_root / "fleurs_de_en_alignment/scoring/panel/audio"
        files = (audio / Path(row["audio_path"]).name for row in rows)
        return all(path.is_file() for path in files)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    source_root = (args.source_root or data_root).resolve()
    if _panels_ready(data_root):
        if source_root != data_root:
            _publish_runtime(source_root, data_root, args.verify_only)
        print("READY all six formal panel selections")
        return 0
    if args.verify_only:
        print("MISSING formal panel files; run prepare_assets.sh --only panels")
        return 1
    records: dict[str, dict] = {}

    root = source_root / "ocrbench_v1_full_1000"
    public, reference = _aligned(
        root, "ocrbench_inputs.jsonl", "ocrbench_references.jsonl", "row_id"
    )
    v1_quotas = {
        "Artistic Text Recognition": 10,
        "Digit String Recognition": 10,
        "Doc-oriented VQA": 40,
        "Handwriting Recognition": 10,
        "Handwritten Mathematical Expression Recognition": 20,
        "Irregular Text Recognition": 10,
        "Key Information Extraction": 40,
        "Non-Semantic Text Recognition": 10,
        "Regular Text Recognition": 10,
        "Scene Text-centric VQA": 40,
    }
    indices = _stratified_indices(
        reference, lambda row: row["question_type"], v1_quotas
    )
    records["V1"] = _emit_pair(
        data_root,
        "ocrbench_v1_full_1000",
        public,
        reference,
        "scoring_panel/inputs_200.jsonl",
        "scoring_panel/references_200.jsonl",
        indices,
    ) | {
        "selection": "source-order prefix within each official question type",
        "strata": v1_quotas,
    }

    root = source_root / "coco_val2017_instances"
    public, reference = _aligned(
        root, "coco_val2017_inputs.jsonl", "coco_val2017_references.jsonl", "image_id"
    )
    indices = sorted(
        range(len(public)),
        key=lambda index: hashlib.sha256(
            ("20260820:V2:" + public[index]["image_id"]).encode("utf-8")
        ).digest(),
    )[:1200]
    # Keep deterministic hash-rank order as the final panel order.
    selected_categories = {
        int(annotation["class_id"])
        for index in indices
        for annotation in reference[index]["annotations"]
    }
    all_categories = {
        int(annotation["class_id"])
        for row in reference
        for annotation in row["annotations"]
    }
    if selected_categories != all_categories:
        raise ValueError(
            "V2 stable-hash panel does not preserve all official categories"
        )
    records["V2"] = _emit_pair(
        data_root,
        "coco_val2017_instances",
        public,
        reference,
        "scoring_panel/inputs_1200.jsonl",
        "scoring_panel/references_1200.jsonl",
        indices,
    ) | {
        "selection": "lowest SHA256('20260820:V2:' + opaque image_id), in hash-rank order",
        "category_count": len(selected_categories),
        "empty_image_count": sum(
            not reference[index]["annotations"] for index in indices
        ),
    }

    root = source_root / "olmocr_bench_official_full_1403"
    public, reference = _aligned(
        root, "inputs.jsonl", "evaluator_only/fact_tests.jsonl", "sample_id"
    )
    categories = sorted({str(row["category"]) for row in reference})
    m1_1_positions = {0, 5, 11}
    m1_1_seen: Counter[str] = Counter()
    indices = []
    for index, row in enumerate(reference):
        category = str(row["category"])
        if m1_1_seen[category] in m1_1_positions:
            indices.append(index)
        m1_1_seen[category] += 1
    m1_1_quotas = {category: 3 for category in categories}
    if Counter(str(reference[index]["category"]) for index in indices) != m1_1_quotas:
        raise ValueError("M1-1 spaced category selection is incomplete")
    records["M1-1"] = _emit_pair(
        data_root,
        "olmocr_bench_official_full_1403",
        public,
        reference,
        "scoring_panel/inputs_21.jsonl",
        "scoring_panel/references_21.jsonl",
        indices,
    ) | {
        "selection": "source-order positions 1, 6, and 12 per official category",
        "strata": m1_1_quotas,
    }

    root = source_root / "mmau_v05_15_25_test_mini_full"
    public, reference = _aligned(
        root, "mmau_inputs.jsonl", "mmau_references.jsonl", "row_id"
    )
    a2_quotas = {"music": 90, "sound": 90, "speech": 90}
    indices = _stratified_indices(reference, lambda row: row["task"], a2_quotas)
    records["A2"] = _emit_pair(
        data_root,
        "mmau_v05_15_25_test_mini_full",
        public,
        reference,
        "scoring_panel/inputs_270.jsonl",
        "scoring_panel/references_270.jsonl",
        indices,
    ) | {
        "selection": "first 90 source-order rows per official task",
        "strata": a2_quotas,
    }

    public, reference = _aligned(
        source_root / "fleurs_de_en_alignment",
        "scoring/inputs.jsonl",
        "scoring/references.jsonl",
        "sample_id",
    )
    indices = list(range(320))
    records["A3"] = _emit_pair(
        data_root,
        "fleurs_de_en_alignment",
        public,
        reference,
        "scoring/panel/inputs_320.jsonl",
        "scoring/panel/references_320.jsonl",
        indices,
    ) | {"selection": "first 320 rows in the frozen scoring source order"}
    selected_a3_inputs = _read_jsonl(
        data_root / "fleurs_de_en_alignment/scoring/panel/inputs_320.jsonl"
    )
    source_audio = data_root / "fleurs_de_en_alignment/scoring/audio"
    selected_audio = data_root / "fleurs_de_en_alignment/scoring/panel/audio"
    selected_audio.mkdir(parents=True, exist_ok=True)
    for row in selected_a3_inputs:
        name = Path(row["audio_path"]).name
        source = source_audio / name
        if source_root != data_root:
            install_asset(source_root, data_root, source.relative_to(data_root))
        destination = selected_audio / name
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise ValueError(f"A3 selected audio link differs: {destination}")
        else:
            os.symlink(os.path.relpath(source, destination.parent), destination)
    audio_digest = hashlib.sha256()
    audio_bytes = 0
    audio_files = sorted(selected_audio.glob("*.wav"), key=lambda path: path.name)
    for path in audio_files:
        raw = path.read_bytes()
        file_sha = hashlib.sha256(raw).hexdigest()
        audio_digest.update(f"{path.name}\t{len(raw)}\t{file_sha}\n".encode("ascii"))
        audio_bytes += len(raw)
    records["A3"]["audio"] = {
        "directory": "audio",
        "files": len(audio_files),
        "bytes": audio_bytes,
        "canonical_filename_size_sha256_digest": audio_digest.hexdigest(),
    }

    root = source_root / "msrvtt_test_1k_full_train_proxy_128"
    public, reference = _aligned(
        root, "scoring_inputs.jsonl", "scoring_references.jsonl", "row_id"
    )
    category_counts = Counter(str(row["category"]) for row in reference)
    quotas = {category: 1 for category in sorted(category_counts, key=int)}
    remaining = 48 - len(quotas)
    ranked = sorted(
        category_counts,
        key=lambda category: (
            -(category_counts[category] * remaining % len(reference)),
            int(category),
        ),
    )
    floors = {
        category: category_counts[category] * remaining // len(reference)
        for category in quotas
    }
    for category, value in floors.items():
        quotas[category] += value
    for category in ranked[: remaining - sum(floors.values())]:
        quotas[category] += 1
    indices = _stratified_indices(reference, lambda row: row["category"], quotas)
    records["VD1"] = _emit_pair(
        data_root,
        "msrvtt_test_1k_full_train_proxy_128",
        public,
        reference,
        "scoring_panel/scoring_inputs_48.jsonl",
        "scoring_panel/scoring_references_48.jsonl",
        indices,
    ) | {
        "selection": "source-order prefix within all 20 categories using proportional largest-remainder quotas",
        "strata": quotas,
    }

    if source_root != data_root:
        _publish_runtime(source_root, data_root, False)
    receipt = {
        "artifact_kind": "l3_panel_freeze_payload_identities",
        "schema_version": 1,
        "records": records,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
