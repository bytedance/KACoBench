# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Public labeled L3 fixtures, installed by handoff and scored off-clock.

Only author-side preparation reads the dataset cache. Runtime loading reads the
small workspace panel; formal scoring leaves are never copied into it.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
from typing import Any, Mapping


DIRECTORY = "public_quality"
LAMBADA_PUBLIC_COUNT = 128
BGE_PUBLIC_QUERY_COUNT = 5
HUMANEVAL_PUBLIC_START = 35
HUMANEVAL_PUBLIC_COUNT = 8


def fixture_for(meta: Mapping[str, Any]) -> dict[str, Any]:
    fixture = (meta.get("eval") or {}).get("self_check_fixture") or {}
    return dict(fixture) if fixture.get("kind") else {}


def _records(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    return (
        json.loads(raw)
        if path.suffix == ".json"
        else [json.loads(line) for line in raw.splitlines() if line.strip()]
    )


def _paired(root: Path, inputs: str, references: str, *, id_key: str = "sample_id"):
    pairs = list(zip(_records(root / inputs), _records(root / references), strict=True))
    if not pairs or any(left[id_key] != right[id_key] for left, right in pairs):
        raise ValueError("public quality inputs and labels are empty or misaligned")
    return pairs


def _balanced(rows: list[dict], per_class: int, *, labels=(0, 1)) -> list[dict]:
    counts = dict.fromkeys(labels, 0)
    selected = []
    for row in rows:
        label = row["label"]
        if counts[label] < per_class:
            selected.append(row)
            counts[label] += 1
    if any(count != per_class for count in counts.values()):
        raise ValueError("public quality fixture lacks the requested class coverage")
    return selected


def proteingym_public_ids(rows, per_assay: int) -> set[str]:
    """One reproducible split shared by public preparation and the grader.

    Sample within each assay, not a prefix of position-sorted mutations. The
    remaining rows stay in original order and retain their assay grouping.
    """
    groups: dict[str, list[str]] = {}
    for row in rows:
        groups.setdefault(row["assay_id"], []).append(row["variant_id"])
    selected = set()
    for assay, variants in groups.items():
        rng = random.Random(f"kaco-proteingym-public-v1:{assay}")
        selected.update(rng.sample(sorted(variants), per_assay))
    return selected


def voxtral_public_examples(root, pairs, scoring_ids, maximum):
    rows = [
        {
            "sample_id": left["row_id"],
            "_audio_path": str(root / left["audio"]["relative_path"]),
            "question": left["question"],
            "choices": left["choices"],
            "answer": right["answer"],
            "component": right["task"],
            "label": right["task"],
        }
        for left, right in pairs
        if left["row_id"] not in scoring_ids
    ]
    examples = _balanced(rows, maximum // 3, labels=("speech", "sound", "music"))
    for row in examples:
        row.pop("label")
    return examples


def prepare_panel(meta: Mapping[str, Any], dataset_root: Path) -> dict[str, Any]:
    """Read only declared public/train assets and return formal-evaluator rows."""
    fixture = fixture_for(meta)
    kind = fixture["kind"]
    root = (
        dataset_root / fixture.get("dataset_key", "") / fixture.get("source_subdir", "")
    )
    maximum = int(fixture["max_examples"])
    files = fixture.get("files") or {}
    examples: list[dict[str, Any]]
    normalization: dict[str, str] = {}

    if kind in {"hellaswag", "sst2"}:
        from kacobench.inputs.l3.datasets import DatasetRecipe, _cache_path

        recipe = DatasetRecipe.from_mapping(meta["proxy_recipe"]["dataset_recipe"][0])
        rows = _records(_cache_path(recipe, dataset_root))
        if kind == "hellaswag":
            task, examples = "hellaswag", rows[:maximum]
            normalization = {task: "acc_norm"}
        else:
            task = "sst2_frozen_likelihood"
            verbalizers = meta["eval"]["protocol"]["verbalizers"]
            rows = [
                {**row, "sample_id": f"sst2-train-{i}"} for i, row in enumerate(rows)
            ]
            rows = _balanced(rows, maximum // 2)
            examples = [
                {
                    "kind": "label_likelihood",
                    "sample_id": row["sample_id"],
                    "prompt": f"Review: {row['text']}\nSentiment:",
                    "verbalizers": verbalizers,
                    "label": row["label"],
                }
                for row in rows
            ]
    elif kind in {"cnndm", "humaneval"}:
        from kacobench.evaluation.l3.frozen_text_generation import prompt_cnndm

        pairs = _paired(root, files["inputs"], files["references"])
        if kind == "humaneval":
            # Preserve the existing public tasks as the formal panel expands.
            pairs = pairs[
                HUMANEVAL_PUBLIC_START : HUMANEVAL_PUBLIC_START + HUMANEVAL_PUBLIC_COUNT
            ]
        pairs = pairs[:maximum]
        task = "frozen_text_generation"
        examples = [
            {
                "sample_id": left["sample_id"],
                "prompt": left["prompt"],
                "metric": "humaneval_pass_at_1",
                "reference": {
                    "task_id": left["sample_id"],
                    "prompt": left["prompt"],
                    "test": right["test"],
                    "entry_point": right["entry_point"],
                },
            }
            if kind == "humaneval"
            else {
                "sample_id": left["sample_id"],
                "prompt": prompt_cnndm(left),
                "reference": right["summary"],
                "metric": "rouge_lsum",
            }
            for left, right in pairs
        ]
    elif kind == "lambada":
        pairs = _paired(root, files["inputs"], files["references"], id_key="row_id")[
            :maximum
        ]
        task = "lambada_generation"
        examples = [
            {"context": left["context"], "target": right["target"]}
            for left, right in pairs
        ]
    elif kind == "graphormer":
        from kacobench.evaluation.l3.graph_property_formal import TASK

        task, examples = TASK, _records(root / files["inputs"])[:maximum]
    elif kind == "kosmos2":
        pairs = _paired(root, files["inputs"], files["references"], id_key="image_id")[
            :maximum
        ]
        task = "coco_captioning"
        examples = [
            {
                "sample_id": left["image_id"],
                "captions": right["captions"],
                "_image_path": str(
                    dataset_root
                    / fixture["image_root"]
                    / left["image_sha256"][:2]
                    / (left["image_sha256"] + ".jpg")
                ),
            }
            for left, right in pairs
        ]
    elif kind == "bge":
        # Preserve complete top-100 groups; nDCG cannot be computed on arbitrary pairs.
        pairs = _paired(root, files["inputs"], files["references"], id_key="pair_id")[
            : maximum * 100
        ]
        task = "trec_covid_reranking"
        examples = [{**left, **right} for left, right in pairs]
    elif kind == "protgpt2":
        pairs = _paired(root, files["inputs"], files["references"], id_key="row_id")[
            :maximum
        ]
        task = "protein_continuation_perplexity"
        examples = [
            {
                "kind": "teacher_forced_perplexity",
                "sample_id": left["row_id"],
                "prefix": left["prefix"],
                "continuation": right["continuation"],
            }
            for left, right in pairs
        ]
    elif kind == "esm1v":
        assays = {
            row["assay_id"]: row["wildtype_sequence"]
            for row in _records(root / files["assays"])
        }
        pairs = _paired(root, files["inputs"], files["references"], id_key="variant_id")
        selected = proteingym_public_ids(
            [left for left, _ in pairs], int(fixture["per_assay"])
        )
        pairs = [
            (left, right) for left, right in pairs if left["variant_id"] in selected
        ]
        task = "proteingym_single_mutation_12_assays"
        examples = [
            {
                "variant_id": left["variant_id"],
                "assay_id": left["assay_id"],
                "wildtype_sequence": assays[left["assay_id"]],
                "wildtype_residue": left["mutation"]["wildtype"],
                "position": left["mutation"]["position"],
                "mutant_residue": left["mutation"]["mutant"],
                "dms_score": right["dms_score"],
            }
            for left, right in pairs
        ]
    elif kind == "whisper":
        pairs = _paired(root, files["inputs"], files["references"], id_key="row_id")[
            :maximum
        ]
        sidecar = json.loads((root / files["audio_sidecar"]).read_text())["records"]
        audio = {row["record_key"]: row for row in sidecar}
        task = "librispeech_asr"
        examples = [
            {
                "sample_id": left["row_id"],
                "text": right["transcript"],
                "_frozen_audio": dict(audio[left["row_id"]]),
                "_audio_path": str(root / audio[left["row_id"]]["blob"]),
            }
            for left, right in pairs
        ]
    elif kind == "seamless":
        pairs = _paired(root, files["inputs"], files["references"])[:maximum]
        task = "FLEURS_deu_to_eng_speech_translation"
        examples = [
            {
                "sample_id": left["sample_id"],
                "_audio_path": str(root / left["audio_path"]),
                "source_language": left["source_language"],
                "target_language": left["target_language"],
                "reference": right["english_reference"],
            }
            for left, right in pairs
        ]
    elif kind == "voxtral":
        pairs = _paired(root, files["inputs"], files["references"], id_key="row_id")
        scoring = _records(
            root / meta["eval"]["dataset_asset"]["input"]["relative_path"]
        )
        scoring_ids = {row["row_id"] for row in scoring}
        task = "MMAU_test_mini"
        examples = voxtral_public_examples(root, pairs, scoring_ids, maximum)
    elif kind == "stable_diffusion":
        pairs = _paired(root, files["inputs"], files["references"])[:maximum]
        task = "COCO_caption_text_to_image"
        examples = [
            {
                "sample_id": left["sample_id"],
                "prompt": left["prompt"],
                "seed": right["generation_seed"],
            }
            for left, right in pairs
        ]
    elif kind == "dnabert":
        pairs = _paired(root, files["inputs"], files["references"], id_key="row_id")
        rows = [
            {
                "sample_id": left["row_id"],
                "sequence": left["sequence"],
                "label": right["label"],
            }
            for left, right in pairs
        ]
        bank = _balanced(rows, int(fixture["bank_per_class"]))
        bank_sequences = {row["sequence"] for row in bank}
        queries = _balanced(
            [row for row in rows if row["sequence"] not in bank_sequences], maximum // 2
        )
        task = "human_enhancer_classification"
        examples = [
            {**row, "role": role}
            for role, group in (("bank", bank), ("test", queries))
            for row in group
        ]
    elif kind == "dinov2":
        pairs = _paired(root, files["inputs"], files["references"])
        rows = [
            {
                "sample_id": left["sample_id"],
                "label": right["fine_label"],
                "image": dict(left),
                "asset_root": str(root),
                "_image_path": str(
                    root
                    / "images"
                    / left["image_sha256"][:2]
                    / (left["image_sha256"] + ".png")
                ),
            }
            for left, right in pairs
        ]
        bank = _balanced(rows, int(fixture["bank_per_class"]), labels=range(100))
        bank_ids = {row["sample_id"] for row in bank}
        queries = _balanced(
            [row for row in rows if row["sample_id"] not in bank_ids],
            maximum // 100,
            labels=range(100),
        )
        task = "cifar100_knn"
        examples = [
            {**row, "role": role}
            for role, group in (("bank", bank), ("test", queries))
            for row in group
        ]
    elif kind == "pcam":
        import numpy as np

        examples = []
        task = "pcam_tumor_knn"
        pairs = _paired(
            root,
            "train_bank_inputs.jsonl",
            "train_bank_references.jsonl",
            id_key="row_id",
        )
        image_path = root / "train_bank_images.npy"
        shape = list(np.load(image_path, mmap_mode="r", allow_pickle=False).shape)
        rows = [
            {
                "sample_id": left["row_id"],
                "label": right["label"],
                "array_row": left["array_row"],
                "image_path": str(image_path),
                "image_shape": shape,
            }
            for left, right in pairs
        ]
        bank = _balanced(rows, int(fixture["bank_per_class"]))
        bank_ids = {row["sample_id"] for row in bank}
        queries = _balanced(
            [row for row in rows if row["sample_id"] not in bank_ids], maximum // 2
        )
        examples = [
            {**row, "role": role}
            for role, group in (("bank", bank), ("test", queries))
            for row in group
        ]
    else:
        raise ValueError(f"unknown public quality fixture: {kind}")

    expected = maximum + (100 if kind == "dinov2" else 2) * int(
        fixture.get("bank_per_class", 0)
    )
    if kind == "bge":
        expected = maximum * 100
    if len(examples) != expected:
        raise ValueError(
            f"{kind}: expected {expected} public rows, found {len(examples)}"
        )
    return {
        "source": fixture["source"],
        "kind": kind,
        "by_task": {task: examples},
        "normalization": normalization,
    }


def install_panel(
    meta: Mapping[str, Any], dataset_root: Path, workspace: Path
) -> dict[str, Any] | None:
    if not fixture_for(meta):
        return None
    panel = prepare_panel(meta, dataset_root)
    target = workspace / DIRECTORY
    target.mkdir()
    rows = next(iter(panel["by_task"].values()))
    for index, row in enumerate(rows):
        if "_audio_path" in row:
            source = Path(row["_audio_path"])
            name = f"audio_{index}{source.suffix}"
            shutil.copy2(source, target / name)
            row["_audio_path"] = name
            if "_frozen_audio" in row:
                row["_frozen_audio"]["blob"] = name
        if "_image_path" in row:
            source = Path(row.pop("_image_path"))
            destination = target / "images" / source.parent.name / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            row["asset_root"] = "."
            if panel["kind"] == "kosmos2":
                row["image_path"] = str(destination.relative_to(target))
    if panel["kind"] == "pcam":
        import numpy as np

        for role in ("bank", "test"):
            group = [row for row in rows if row["role"] == role]
            source = np.load(group[0]["image_path"], mmap_mode="r", allow_pickle=False)
            images = np.asarray(source[[row["array_row"] for row in group]])
            name = f"{role}_images.npy"
            np.save(target / name, images, allow_pickle=False)
            for index, row in enumerate(group):
                row.update(
                    image_path=name, array_row=index, image_shape=list(images.shape)
                )
    (target / "panel.json").write_text(
        json.dumps(panel, ensure_ascii=False, indent=2) + "\n"
    )
    return {"source": panel["source"], "examples": len(rows)}


def load_panel(workspace: Path) -> dict[str, Any]:
    root = workspace / DIRECTORY
    panel = json.loads((root / "panel.json").read_text(encoding="utf-8"))
    for rows in panel["by_task"].values():
        for row in rows:
            if "asset_root" in row:
                row["asset_root"] = str(root / row["asset_root"])
            if "_frozen_audio" in row:
                row["_frozen_audio_root"] = str(root)
            elif "_audio_path" in row:
                import soundfile as sf

                waveform, sample_rate = sf.read(
                    root / row["_audio_path"], dtype="float32"
                )
                if waveform.ndim == 2:
                    waveform = waveform.mean(axis=1)
                row.update(waveform=waveform, sample_rate=sample_rate)
            if "image_path" in row:
                row["image_path"] = str(root / row["image_path"])
                if "image_shape" in row:
                    row["image_shape"] = tuple(row["image_shape"])
    if panel["kind"] == "bge":
        from kacobench.evaluation.l3.retrieval_rerank import (
            rerank_panel_from_rows,
            RERANK_TASK,
        )

        panel["by_task"] = {
            RERANK_TASK: [rerank_panel_from_rows(panel["by_task"][RERANK_TASK])]
        }
    return panel
