# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Trusted split runtime for frozen image-captioning panels."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenCaptionError(ValueError):
    pass


@dataclass(frozen=True)
class PublicCaptionInput:
    sample_id: str
    model_input: Any


@dataclass(frozen=True)
class TrustedCaptions:
    sample_ids: tuple[str, ...]
    captions: tuple[tuple[str, ...], ...]


def _jsonl(path: Path, *, rows: int) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        rows,
        FrozenCaptionError("caption leaf row count/schema differs"),
    )


def prepare_coco_captioning(
    panel_root: Path,
    image_root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    process: Callable[[Any, str], Any],
    prompt: str,
    max_examples: int | None = None,
) -> tuple[tuple[PublicCaptionInput, ...], TrustedCaptions]:
    from PIL import Image

    inputs = _jsonl(
        Path(panel_root) / input_binding["path"],
        rows=input_binding["rows"],
    )
    refs = _jsonl(
        Path(panel_root) / reference_binding["path"],
        rows=reference_binding["rows"],
    )
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenCaptionError("max_examples is outside caption panel")
    public, ids, captions = [], [], []
    for index, (item, reference) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("image_id")
        if sample_id != reference.get("image_id") or type(sample_id) is not str:
            raise FrozenCaptionError("caption input/reference ids differ")
        refs_for_image = reference.get("captions")
        if (
            type(refs_for_image) is not list
            or not refs_for_image
            or any(type(x) is not str or not x for x in refs_for_image)
        ):
            raise FrozenCaptionError("trusted caption list differs")
        if index >= cap:
            continue
        digest = item.get("image_sha256")
        blob = Path(image_root) / digest[:2] / (digest + ".jpg")
        with Image.open(blob) as image:
            if image.size != (item.get("width"), item.get("height")):
                raise FrozenCaptionError("selected caption image dimensions differ")
            model_input = process(image.convert("RGB").copy(), prompt)
        public.append(PublicCaptionInput(sample_id, model_input))
        ids.append(sample_id)
        captions.append(tuple(refs_for_image))
    return tuple(public), TrustedCaptions(tuple(ids), tuple(captions))


def run_captioning(
    public: Sequence[PublicCaptionInput],
    generate: Callable[[Any, Mapping[str, Any]], str],
    generation: Mapping[str, Any],
) -> bytes:
    rows = []
    for item in public:
        text = generate(item.model_input, generation)
        if type(text) is not str or not text or len(text.encode()) > 1_000_000:
            raise FrozenCaptionError("caption worker output differs")
        rows.append({"sample_id": item.sample_id, "text": text})
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()


def trusted_cider(state: TrustedCaptions, carrier: bytes) -> dict[str, Any]:
    from pycocoevalcap.cider.cider import Cider

    rows = json.loads(carrier)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenCaptionError("caption carrier cardinality differs")
    hypotheses = {}
    references = {}
    for index, (sample_id, refs, row) in enumerate(
        zip(state.sample_ids, state.captions, rows, strict=True)
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "text"}
            or row["sample_id"] != sample_id
            or type(row["text"]) is not str
        ):
            raise FrozenCaptionError("caption carrier schema/identity differs")
        hypotheses[index] = [row["text"]]
        references[index] = list(refs)
    score, _ = Cider().compute_score(references, hypotheses)
    return {"metric": "CIDEr", "score": float(score), "count": len(rows)}


__all__ = [
    "FrozenCaptionError",
    "PublicCaptionInput",
    "TrustedCaptions",
    "prepare_coco_captioning",
    "run_captioning",
    "trusted_cider",
]
