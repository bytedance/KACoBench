# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen YOLOX/COCO loader, primitive detection carrier, and official COCOeval reducer."""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


COCO_CATEGORY_IDS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
)


class FrozenYOLOXError(ValueError):
    pass


@dataclass(frozen=True)
class PublicDetectionInput:
    sample_id: str
    pixel_values: Any
    scale: float
    original_size: tuple[int, int]


@dataclass(frozen=True)
class TrustedDetectionPanel:
    sample_ids: tuple[str, ...]
    sizes: tuple[tuple[int, int], ...]
    annotations: tuple[tuple[Mapping[str, Any], ...], ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenYOLOXError("frozen detection leaf row/schema differs"),
    )


def yolox_letterbox(image: Any, *, size: int = 640) -> tuple[Any, float]:
    import cv2
    import numpy as np
    import torch

    rgb = image.convert("RGB")
    ratio = min(size / rgb.height, size / rgb.width)
    # Match the official evaluation default, ValTransform(legacy=False): keep
    # BGR order, letterbox with 114, convert HWC to CHW, and use FP32 without
    # the legacy RGB swap, /255, or ImageNet normalization.
    bgr = np.asarray(rgb, dtype=np.uint8)[:, :, ::-1]
    resized = cv2.resize(
        bgr,
        (int(rgb.width * ratio), int(rgb.height * ratio)),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    canvas = np.ones((size, size, 3), dtype=np.float32) * 114.0
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    tensor = torch.from_numpy(canvas.transpose(2, 0, 1).copy()).float().unsqueeze(0)
    return tensor, ratio


def prepare_yolox_panel(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
) -> tuple[tuple[PublicDetectionInput, ...], TrustedDetectionPanel]:
    from PIL import Image

    root = Path(root)
    inputs = _jsonl(root / input_binding["relative_path"], input_binding)
    refs = _jsonl(root / reference_binding["relative_path"], reference_binding)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenYOLOXError("max_examples is outside frozen detection panel")
    public, ids, sizes, annotations = [], [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("image_id")
        if (
            sample_id != ref.get("image_id")
            or type(sample_id) is not str
            or type(ref.get("annotations")) is not list
        ):
            raise FrozenYOLOXError("detection input/reference identity differs")
        if index >= cap:
            continue
        digest = item.get("image_sha256")
        path = root / "images" / digest[:2] / f"{digest}.jpg"
        with Image.open(path) as image:
            decoded = image.convert("RGB")
            if decoded.size != (item.get("width"), item.get("height")):
                raise FrozenYOLOXError("selected detection image dimensions differ")
            pixels, ratio = yolox_letterbox(decoded)
        public.append(
            PublicDetectionInput(
                sample_id, pixels, ratio, (item["height"], item["width"])
            )
        )
        ids.append(sample_id)
        sizes.append((item["height"], item["width"]))
        annotations.append(tuple(dict(value) for value in ref["annotations"]))
    return tuple(public), TrustedDetectionPanel(
        tuple(ids), tuple(sizes), tuple(annotations)
    )


def run_yolox(
    public: Sequence[PublicDetectionInput],
    infer: Callable[[PublicDetectionInput], Sequence[Mapping[str, Any]]],
) -> bytes:
    rows = []
    for item in public:
        detections = infer(item)
        if type(detections) not in {list, tuple} or len(detections) > 100:
            raise FrozenYOLOXError("YOLOX worker detection count differs")
        clean = []
        for detection in detections:
            if type(detection) is not dict or set(detection) != {
                "box_xyxy",
                "score",
                "class_index",
            }:
                raise FrozenYOLOXError("YOLOX worker detection schema differs")
            box, score, class_index = (
                detection["box_xyxy"],
                detection["score"],
                detection["class_index"],
            )
            if (
                type(box) not in {list, tuple}
                or len(box) != 4
                or any(
                    type(v) not in {int, float} or not math.isfinite(float(v))
                    for v in box
                )
            ):
                raise FrozenYOLOXError("YOLOX worker box differs")
            values = [float(v) for v in box]
            if not (
                0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1
            ):
                raise FrozenYOLOXError("YOLOX normalized box differs")
            if (
                type(score) not in {int, float}
                or not math.isfinite(float(score))
                or not 0 <= float(score) <= 1
                or type(class_index) is not int
                or not 0 <= class_index < 80
            ):
                raise FrozenYOLOXError("YOLOX score/class differs")
            clean.append(
                {"box_xyxy": values, "score": float(score), "class_index": class_index}
            )
        rows.append({"sample_id": item.sample_id, "detections": clean})
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()


def trusted_coco_map(state: TrustedDetectionPanel, payload: bytes) -> dict[str, Any]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenYOLOXError("YOLOX carrier cardinality differs")
    image_index = {
        sample_id: index + 1 for index, sample_id in enumerate(state.sample_ids)
    }
    gold, ann_id = [], 1
    for sample_id, anns in zip(state.sample_ids, state.annotations, strict=True):
        for ann in anns:
            x1, y1, x2, y2 = ann["box_xyxy"]
            gold.append(
                {
                    "id": ann_id,
                    "image_id": image_index[sample_id],
                    "category_id": ann["class_id"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": ann["area"],
                    "iscrowd": int(ann["iscrowd"]),
                    "ignore": int(ann["ignore"]),
                }
            )
            ann_id += 1
    predictions = []
    for sample_id, (height, width), row in zip(
        state.sample_ids, state.sizes, rows, strict=True
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "detections"}
            or row["sample_id"] != sample_id
            or type(row["detections"]) is not list
        ):
            raise FrozenYOLOXError("YOLOX carrier schema/identity differs")
        for detection in row["detections"]:
            x1, y1, x2, y2 = detection["box_xyxy"]
            predictions.append(
                {
                    "image_id": image_index[sample_id],
                    "category_id": COCO_CATEGORY_IDS[detection["class_index"]],
                    "bbox": [
                        x1 * width,
                        y1 * height,
                        (x2 - x1) * width,
                        (y2 - y1) * height,
                    ],
                    "score": detection["score"],
                }
            )
    gt = COCO()
    gt.dataset = {
        "info": {},
        "licenses": [],
        "images": [{"id": value} for value in image_index.values()],
        "categories": [
            {"id": value, "name": str(value)} for value in COCO_CATEGORY_IDS
        ],
        "annotations": gold,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {
                "info": {},
                "licenses": [],
                "images": gt.dataset["images"],
                "categories": gt.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = list(image_index.values())
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    value = float(evaluator.stats[0])
    return {
        "metric": "COCO_bbox_mAP_50_95",
        "score": max(0.0, value),
        "count": len(rows),
        "max_detections": 100,
    }


__all__ = [
    "COCO_CATEGORY_IDS",
    "FrozenYOLOXError",
    "PublicDetectionInput",
    "TrustedDetectionPanel",
    "yolox_letterbox",
    "prepare_yolox_panel",
    "run_yolox",
    "trusted_coco_map",
]
