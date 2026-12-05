# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Contains a modified OCRBench answer-matching implementation (official_match).
# Copyright (c) 2023 Yuliang Liu.
# Source: qywh2023/OCRbench, revision c07fedbb47dfcaef2e03b642718d4c2205625fbf.
# MIT: see THIRD_PARTY_LICENSES/OCRBench.txt and THIRD_PARTY_NOTICES.md.

"""Frozen OCRBench loader, generated-text carrier, and official trusted reducer."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenOCRBenchError(ValueError):
    pass


@dataclass(frozen=True)
class PublicOCRInput:
    sample_id: str
    image: Any
    question: str


@dataclass(frozen=True)
class TrustedOCRReferences:
    sample_ids: tuple[str, ...]
    answers: tuple[tuple[str, ...], ...]
    datasets: tuple[str, ...]
    question_types: tuple[str, ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenOCRBenchError("frozen OCRBench leaf row/schema differs"),
    )


def prepare_ocrbench(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
) -> tuple[tuple[PublicOCRInput, ...], TrustedOCRReferences]:
    from PIL import Image

    root = Path(root)
    inputs = _jsonl(root / input_binding["relative_path"], input_binding)
    refs = _jsonl(root / reference_binding["relative_path"], reference_binding)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenOCRBenchError("max_examples is outside frozen OCRBench")
    public, ids, answers, datasets, question_types = [], [], [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("row_id")
        accepted = ref.get("answers")
        if sample_id != ref.get("row_id") or type(sample_id) is not str:
            raise FrozenOCRBenchError("OCRBench input/reference ids differ")
        if (
            type(accepted) is not list
            or not accepted
            or any(type(answer) is not str or not answer for answer in accepted)
        ):
            raise FrozenOCRBenchError("OCRBench trusted answers differ")
        if (
            type(ref.get("dataset")) is not str
            or type(ref.get("question_type")) is not str
        ):
            raise FrozenOCRBenchError("OCRBench trusted routing differs")
        if index >= cap:
            continue
        image_binding = item.get("image")
        if type(image_binding) is not dict:
            raise FrozenOCRBenchError("OCRBench image binding differs")
        path = root / image_binding.get("relative_path", "")
        with Image.open(path) as image:
            decoded = image.convert("RGB")
            if decoded.size != (
                image_binding.get("width"),
                image_binding.get("height"),
            ):
                raise FrozenOCRBenchError("selected OCRBench image dimensions differ")
            image_copy = decoded.copy()
        question = item.get("question")
        if type(question) is not str or not question:
            raise FrozenOCRBenchError("OCRBench question differs")
        public.append(PublicOCRInput(sample_id, image_copy, question))
        ids.append(sample_id)
        answers.append(tuple(accepted))
        datasets.append(ref["dataset"])
        question_types.append(ref["question_type"])
    return tuple(public), TrustedOCRReferences(
        tuple(ids), tuple(answers), tuple(datasets), tuple(question_types)
    )


def deepseek_vl_conversation(
    item: PublicOCRInput,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {
            "role": "User",
            "content": "<image_placeholder>" + item.question,
            "images": ["current.jpg"],
        },
        {"role": "Assistant", "content": ""},
    )


def official_match(answers: Sequence[str], prediction: str, dataset: str) -> bool:
    if dataset == "HME100k":
        normalized_prediction = prediction.strip().replace("\n", " ").replace(" ", "")
        return any(
            answer.strip().replace("\n", " ").replace(" ", "") in normalized_prediction
            for answer in answers
        )
    normalized_prediction = prediction.lower().strip().replace("\n", " ")
    return any(
        answer.lower().strip().replace("\n", " ") in normalized_prediction
        for answer in answers
    )


def trusted_score(state: TrustedOCRReferences, payload: bytes) -> dict[str, Any]:
    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenOCRBenchError("OCRBench carrier cardinality differs")
    by_type: dict[str, list[int]] = {}
    correct = 0
    for sample_id, answers, dataset, question_type, row in zip(
        state.sample_ids,
        state.answers,
        state.datasets,
        state.question_types,
        rows,
        strict=True,
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "text"}
            or row["sample_id"] != sample_id
            or type(row["text"]) is not str
        ):
            raise FrozenOCRBenchError("OCRBench carrier schema/identity differs")
        matched = official_match(answers, row["text"], dataset)
        correct += int(matched)
        values = by_type.setdefault(question_type, [0, 0])
        values[0] += int(matched)
        values[1] += 1
    return {
        "metric": "ocrbench_total",
        "score": correct / 1000.0,
        "total_points": correct,
        "count": len(rows),
        "components": {name: values[0] for name, values in sorted(by_type.items())},
    }


__all__ = [
    "FrozenOCRBenchError",
    "PublicOCRInput",
    "TrustedOCRReferences",
    "prepare_ocrbench",
    "deepseek_vl_conversation",
    "official_match",
    "trusted_score",
]
