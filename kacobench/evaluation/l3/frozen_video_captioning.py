# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen video captioning loader, primitive carrier, and trusted CIDEr reducer."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenVideoCaptionError(ValueError):
    pass


@dataclass(frozen=True)
class PublicVideoInput:
    sample_id: str
    frames: tuple[Any, ...]
    prompt: str


@dataclass(frozen=True)
class TrustedVideoCaptions:
    sample_ids: tuple[str, ...]
    captions: tuple[tuple[str, ...], ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenVideoCaptionError("frozen video-caption leaf row/schema differs"),
    )


def decode_uniform_frames(path: Path, *, frame_count: int = 256) -> tuple[Any, ...]:
    import av
    import numpy as np

    if type(frame_count) is not int or frame_count <= 0:
        raise FrozenVideoCaptionError("video frame_count differs")
    with av.open(str(path), mode="r") as container:
        decoded = [
            frame.to_image().convert("RGB") for frame in container.decode(video=0)
        ]
    if not decoded:
        raise FrozenVideoCaptionError("video contains no decodable frame")
    indices = np.rint(np.linspace(0, len(decoded) - 1, frame_count)).astype(int)
    return tuple(decoded[int(index)] for index in indices)


def prepare_video_caption_panel(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
    frame_count: int = 256,
) -> tuple[tuple[PublicVideoInput, ...], TrustedVideoCaptions]:
    root = Path(root)
    inputs = _jsonl(root / input_binding["relative_path"], input_binding)
    refs = _jsonl(root / reference_binding["relative_path"], reference_binding)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenVideoCaptionError(
            "max_examples is outside frozen video-caption panel"
        )
    public, ids, captions = [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("row_id")
        accepted = ref.get("captions")
        if sample_id != ref.get("row_id") or type(sample_id) is not str:
            raise FrozenVideoCaptionError("video-caption input/reference ids differ")
        if (
            type(accepted) is not list
            or len(accepted) != 20
            or any(type(text) is not str or not text for text in accepted)
        ):
            raise FrozenVideoCaptionError("video-caption trusted captions differ")
        if index >= cap:
            continue
        video = item.get("video")
        if type(video) is not dict:
            raise FrozenVideoCaptionError("video-caption blob binding differs")
        path = root / video.get("relative_path", "")
        public.append(
            PublicVideoInput(
                sample_id,
                decode_uniform_frames(path, frame_count=frame_count),
                "Describe the video in one concise sentence.",
            )
        )
        ids.append(sample_id)
        captions.append(tuple(accepted))
    return tuple(public), TrustedVideoCaptions(tuple(ids), tuple(captions))


def run_video_captioning(
    public: Sequence[PublicVideoInput], generate: Callable[[PublicVideoInput], str]
) -> bytes:
    rows = []
    for item in public:
        text = generate(item)
        if type(text) is not str or len(text.encode("utf-8")) > 4096:
            raise FrozenVideoCaptionError("video-caption worker output differs")
        rows.append({"sample_id": item.sample_id, "text": text})
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()


def trusted_cider(state: TrustedVideoCaptions, payload: bytes) -> dict[str, Any]:
    from pycocoevalcap.cider.cider import Cider

    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenVideoCaptionError("video-caption carrier cardinality differs")
    predictions: dict[int, list[str]] = {}
    references: dict[int, list[str]] = {}
    for index, (sample_id, accepted, row) in enumerate(
        zip(state.sample_ids, state.captions, rows, strict=True)
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "text"}
            or row["sample_id"] != sample_id
            or type(row["text"]) is not str
        ):
            raise FrozenVideoCaptionError(
                "video-caption carrier schema/identity differs"
            )
        predictions[index] = [row["text"]]
        references[index] = list(accepted)
    score, _ = Cider().compute_score(references, predictions)
    return {
        "metric": "CIDEr",
        "score": float(score),
        "count": len(rows),
        "references_per_video": 20,
    }


__all__ = [
    "FrozenVideoCaptionError",
    "PublicVideoInput",
    "TrustedVideoCaptions",
    "decode_uniform_frames",
    "prepare_video_caption_panel",
    "run_video_captioning",
    "trusted_cider",
]
