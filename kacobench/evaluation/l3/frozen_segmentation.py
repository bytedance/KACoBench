# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen semantic-segmentation loader, primitive RLE carrier, and trusted mIoU."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenSegmentationError(ValueError):
    pass


@dataclass(frozen=True)
class PublicSegmentationInput:
    sample_id: str
    image: Any
    size: tuple[int, int]


@dataclass(frozen=True)
class TrustedSegmentation:
    sample_ids: tuple[str, ...]
    masks: tuple[Any, ...]
    sizes: tuple[tuple[int, int], ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenSegmentationError("frozen segmentation leaf row/schema differs"),
    )


def prepare_segmentation_panel(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
) -> tuple[tuple[PublicSegmentationInput, ...], TrustedSegmentation]:
    import numpy as np
    from PIL import Image

    root = Path(root)
    inputs = _jsonl(root / input_binding["path"], input_binding)
    refs = _jsonl(root / reference_binding["path"], reference_binding)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenSegmentationError(
            "max_examples is outside frozen segmentation panel"
        )
    public, ids, masks, sizes = [], [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("sample_id")
        if (
            sample_id != ref.get("sample_id")
            or type(sample_id) is not str
            or item.get("height") != ref.get("height")
            or item.get("width") != ref.get("width")
        ):
            raise FrozenSegmentationError(
                "segmentation input/reference identity differs"
            )
        if index >= cap:
            continue
        image_digest, mask_digest = item.get("image_sha256"), ref.get("mask_sha256")
        image_path = root / "images" / image_digest[:2] / f"{image_digest}.jpg"
        mask_path = root / "masks" / mask_digest[:2] / f"{mask_digest}.png"
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            decoded_image, decoded_mask = (
                image.convert("RGB"),
                np.asarray(mask, dtype=np.uint8).copy(),
            )
        size = (item["height"], item["width"])
        if (
            decoded_image.size != (size[1], size[0])
            or decoded_mask.shape != size
            or decoded_mask.max(initial=0) > 150
        ):
            raise FrozenSegmentationError(
                "selected segmentation geometry/classes differ"
            )
        public.append(PublicSegmentationInput(sample_id, decoded_image, size))
        ids.append(sample_id)
        masks.append(decoded_mask)
        sizes.append(size)
    return tuple(public), TrustedSegmentation(tuple(ids), tuple(masks), tuple(sizes))


def _encode_rle(values: Any) -> list[list[int]]:
    import numpy as np

    flat = np.asarray(values).reshape(-1)
    if flat.size == 0:
        raise FrozenSegmentationError("empty segmentation map")
    runs: list[list[int]] = []
    previous, count = int(flat[0]), 1
    for raw in flat[1:]:
        value = int(raw)
        if value == previous:
            count += 1
        else:
            runs.append([previous, count])
            previous, count = value, 1
    runs.append([previous, count])
    return runs


def run_segmentation(
    public: Sequence[PublicSegmentationInput],
    infer: Callable[[PublicSegmentationInput], Any],
) -> bytes:
    import numpy as np

    rows = []
    for item in public:
        prediction = np.asarray(infer(item))
        if (
            prediction.shape != item.size
            or not np.issubdtype(prediction.dtype, np.integer)
            or prediction.min(initial=0) < 0
            or prediction.max(initial=0) >= 150
        ):
            raise FrozenSegmentationError("segmentation worker map differs")
        rows.append(
            {
                "sample_id": item.sample_id,
                "height": item.size[0],
                "width": item.size[1],
                "rle": _encode_rle(prediction),
            }
        )
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()


def trusted_miou(state: TrustedSegmentation, payload: bytes) -> dict[str, Any]:
    import numpy as np

    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenSegmentationError("segmentation carrier cardinality differs")
    intersections = np.zeros(150, dtype=np.int64)
    unions = np.zeros(150, dtype=np.int64)
    for sample_id, size, gold_raw, row in zip(
        state.sample_ids, state.sizes, state.masks, rows, strict=True
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "height", "width", "rle"}
            or row["sample_id"] != sample_id
            or (row["height"], row["width"]) != size
        ):
            raise FrozenSegmentationError(
                "segmentation carrier schema/identity differs"
            )
        flat = []
        for run in row["rle"]:
            if (
                type(run) is not list
                or len(run) != 2
                or type(run[0]) is not int
                or not 0 <= run[0] < 150
                or type(run[1]) is not int
                or run[1] <= 0
            ):
                raise FrozenSegmentationError("segmentation RLE differs")
            flat.extend([run[0]] * run[1])
        if len(flat) != size[0] * size[1]:
            raise FrozenSegmentationError("segmentation RLE cardinality differs")
        prediction = np.asarray(flat, dtype=np.uint8).reshape(size)
        valid = gold_raw != 0
        gold = gold_raw.astype(np.int16) - 1
        for label in range(150):
            predicted, target = prediction == label, (gold == label) & valid
            intersections[label] += int(np.logical_and(predicted, target).sum())
            unions[label] += int(np.logical_or(predicted & valid, target).sum())
    present = unions > 0
    score = (
        float(np.mean(intersections[present] / unions[present]))
        if present.any()
        else 0.0
    )
    return {
        "metric": "mIoU",
        "score": score,
        "count": len(rows),
        "classes": 150,
        "present_classes": int(present.sum()),
    }


__all__ = [
    "FrozenSegmentationError",
    "PublicSegmentationInput",
    "TrustedSegmentation",
    "prepare_segmentation_panel",
    "run_segmentation",
    "trusted_miou",
]
