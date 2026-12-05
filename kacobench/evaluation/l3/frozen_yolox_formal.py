# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal YOLOX-X COCO forward/postprocess production family."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import torch

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe
from kacobench.evaluation.l3 import frozen_yolox


FAMILY = "frozen_yolox"
TASK = "coco_val2017_yolox"
MODEL_ID = "Megvii-BaseDetection/YOLOX:yolox_x.pth@0.1.1rc0"
REVISION = "e1052df71842031413f6030723c3607b839c80ce"
EXPERIMENT_RELATIVE = "exps/default/yolox_x.py"
DATASET_KEY = "coco_val2017_instances"
PUBLIC_PROXY_DATASET_KEY = "coco_train2017_proxy"
PUBLIC_PROXY_ROWS = 80
PUBLIC_PROXY_INPUT = {
    "relative_path": "coco_train2017_proxy_inputs.jsonl",
    "rows": 80,
}
PUBLIC_PROXY_REFERENCE = {
    "relative_path": "coco_train2017_proxy_references.jsonl",
    "rows": 80,
}
NUM_CLASSES = 80
CONFIDENCE = 0.01
NMS = 0.65
MAX_DETECTIONS = 100


def _source_root() -> Path:
    source_cache = asset_paths.source_cache()
    root = source_cache / "yolox-0.1.1rc0"
    experiment = root / EXPERIMENT_RELATIVE
    if not experiment.is_file() or experiment.stat().st_size == 0:
        raise ValueError("YOLOX experiment file is missing or empty")
    return root


def load_frozen_yolox_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
) -> None:
    del recipe, allow_download
    _source_root()
    return None


def _box_iou(one: torch.Tensor, many: torch.Tensor) -> torch.Tensor:
    top_left = torch.maximum(one[:2], many[:, :2])
    bottom_right = torch.minimum(one[2:], many[:, 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    intersection = wh[:, 0] * wh[:, 1]
    one_area = (one[2] - one[0]).clamp(min=0) * (one[3] - one[1]).clamp(min=0)
    many_area = (many[:, 2] - many[:, 0]).clamp(min=0) * (
        many[:, 3] - many[:, 1]
    ).clamp(min=0)
    return intersection / (one_area + many_area - intersection).clamp(min=1e-12)


def _classwise_nms(
    boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    kept: list[torch.Tensor] = []
    for class_id in labels.unique(sorted=True):
        indices = torch.nonzero(labels == class_id, as_tuple=False).reshape(-1)
        indices = indices[torch.argsort(scores[indices], descending=True, stable=True)]
        while int(indices.numel()):
            current = indices[0]
            kept.append(current)
            if int(indices.numel()) == 1:
                break
            remaining = indices[1:]
            indices = remaining[_box_iou(boxes[current], boxes[remaining]) <= NMS]
    if not kept:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)
    out = torch.stack(kept)
    return out[torch.argsort(scores[out], descending=True, stable=True)]


class YOLOXForwardPostprocess(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        pixel_values: torch.Tensor,
        scale: torch.Tensor,
        original_size: torch.Tensor,
    ):
        raw = self.model(pixel_values)
        if type(raw) is not torch.Tensor or tuple(raw.shape) != (1, 8400, 85):
            raise ValueError("YOLOX-X raw output must be [1,8400,85]")
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("YOLOX-X raw output is non-finite")
        prediction = raw[0]
        half = prediction[:, 2:4] / 2
        boxes = torch.cat((prediction[:, :2] - half, prediction[:, :2] + half), dim=1)
        class_confidence, labels = prediction[:, 5:].max(dim=1)
        scores = prediction[:, 4] * class_confidence
        selected = scores >= CONFIDENCE
        boxes, scores, labels = boxes[selected], scores[selected], labels[selected]
        if int(boxes.shape[0]):
            keep = _classwise_nms(boxes, scores, labels)[:MAX_DETECTIONS]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        height, width = (int(value) for value in original_size[0].tolist())
        ratio = float(scale[0].item())
        boxes = boxes / ratio
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        if int(boxes.shape[0]):
            boxes = boxes / boxes.new_tensor([width, height, width, height])
            wire = torch.cat(
                (boxes, scores[:, None], labels[:, None].to(boxes.dtype)), dim=1
            )
        else:
            wire = torch.empty((0, 6), dtype=torch.float32, device=pixel_values.device)
        return wire.to(torch.float32).unsqueeze(0).contiguous()


def build_frozen_yolox_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    from PIL import Image, ImageDraw

    source = _source_root()
    checkpoint_cache = asset_paths.checkpoint_cache()
    checkpoint = (
        checkpoint_cache / "Megvii-BaseDetection--YOLOX" / REVISION / "yolox_x.pth"
    )
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError(f"YOLOX checkpoint is missing or empty: {checkpoint}")
    sys.path.insert(0, str(source))
    try:
        from yolox.exp import get_exp

        experiment = get_exp(str(source / EXPERIMENT_RELATIVE), None)
        model = experiment.get_model()
    finally:
        if sys.path and sys.path[0] == str(source):
            sys.path.pop(0)
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = artifact.get("model", artifact)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError("strict YOLOX checkpoint load differs")
    module = YOLOXForwardPostprocess(
        model.eval().to(device=device, dtype=torch.float32)
    )
    image = Image.new("RGB", (800, 480), (104, 148, 188))
    draw = ImageDraw.Draw(image)
    draw.rectangle((90, 150, 350, 410), fill=(210, 86, 62))
    draw.ellipse((470, 70, 690, 290), fill=(238, 202, 74))
    pixels, ratio = frozen_yolox.yolox_letterbox(image)
    return {
        "pixel_values": pixels.to(device=device, dtype=torch.float32).contiguous(),
        "scale": torch.tensor([ratio], dtype=torch.float32, device=device),
        "original_size": torch.tensor([[480, 800]], dtype=torch.int64, device=device),
        "module": module,
        "num_classes": NUM_CLASSES,
        "model_kind": "yolox_x_forward_postprocess",
        "_dtype": torch.float32,
    }


def frozen_yolox_baseline(case_input: Mapping[str, Any]) -> Any:
    return case_input["module"](
        case_input["pixel_values"], case_input["scale"], case_input["original_size"]
    )


def make_frozen_yolox_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return frozen_yolox_baseline


def load_frozen_yolox_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != DATASET_KEY or not asset.get("reference", {}).get(
        "evaluator_only"
    ):
        raise ValueError("frozen YOLOX dataset binding differs")
    root = asset_paths.dataset_cache() / DATASET_KEY
    public, trusted = frozen_yolox.prepare_yolox_panel(
        root,
        input_binding=asset["input"],
        reference_binding=asset["reference"],
        max_examples=max_examples,
    )
    return {
        TASK: [
            {
                "public": item,
                "annotations": annotations,
            }
            for item, annotations in zip(public, trusted.annotations, strict=True)
        ]
    }


def load_public_yolox_self_check_examples(
    root: str | Path,
    *,
    max_examples: int = PUBLIC_PROXY_ROWS,
) -> dict[str, list[dict[str, Any]]]:
    public, trusted = frozen_yolox.prepare_yolox_panel(
        Path(root),
        input_binding=PUBLIC_PROXY_INPUT,
        reference_binding=PUBLIC_PROXY_REFERENCE,
        max_examples=max_examples,
    )
    return {
        TASK: [
            {
                "public": item,
                "annotations": annotations,
            }
            for item, annotations in zip(public, trusted.annotations, strict=True)
        ]
    }


def yolox_input_tensors(example: Mapping[str, Any], *, device: str) -> dict[str, Any]:
    public = example["public"]
    return {
        "pixel_values": public.pixel_values.to(
            device=device, dtype=torch.float32
        ).contiguous(),
        "scale": torch.tensor([public.scale], dtype=torch.float32, device=device),
        "original_size": torch.tensor(
            [public.original_size], dtype=torch.int64, device=device
        ),
    }


def _wire_rows(output: Any) -> list[dict[str, Any]]:
    if (
        type(output) is not torch.Tensor
        or output.dtype is not torch.float32
        or output.dim() != 3
        or output.shape[0] != 1
        or output.shape[2] != 6
    ):
        raise ValueError("YOLOX carrier tensor must be float32 [1,Q,6]")
    clean = output.detach().to("cpu")
    return [
        {
            "box_xyxy": row[:4].tolist(),
            "score": float(row[4]),
            "class_index": int(row[5]),
        }
        for row in clean[0]
    ]


def _retain_timed_output(output: Any) -> torch.Tensor:
    """Validate and retain one variable-length detection carrier off the timing clock."""
    if (
        type(output) is not torch.Tensor
        or output.dtype is not torch.float32
        or output.layout is not torch.strided
        or output.dim() != 3
        or output.shape[0] != 1
        or output.shape[2] != 6
        or not 0 <= output.shape[1] <= MAX_DETECTIONS
        or not bool(torch.isfinite(output).all())
    ):
        raise ValueError("YOLOX timed output must be finite float32 [1,Q<=100,6]")
    clean = output.detach().to("cpu").clone().contiguous()
    boxes, scores, labels = clean[..., :4], clean[..., 4], clean[..., 5]
    if bool((boxes < 0).any()) or bool((boxes > 1).any()):
        raise ValueError("YOLOX timed boxes lie outside [0,1]")
    if int(boxes.shape[1]) and bool(((boxes[..., 2:] - boxes[..., :2]) <= 0).any()):
        raise ValueError("YOLOX timed boxes require positive extent")
    if bool((scores < 0).any()) or bool((scores > 1).any()):
        raise ValueError("YOLOX timed scores lie outside [0,1]")
    if (
        not torch.equal(labels, labels.round())
        or bool((labels < 0).any())
        or bool((labels >= NUM_CLASSES).any())
    ):
        raise ValueError("YOLOX timed class indices must be integers in [0,80)")
    return clean


def validate_frozen_yolox_output(output: Any) -> None:
    _retain_timed_output(output)


def _trusted_score(
    examples: Sequence[Mapping[str, Any]], outputs: Sequence[Any]
) -> dict[str, Any]:
    public = tuple(row["public"] for row in examples)
    state = frozen_yolox.TrustedDetectionPanel(
        tuple(item.sample_id for item in public),
        tuple(item.original_size for item in public),
        tuple(tuple(row["annotations"]) for row in examples),
    )
    wires = {
        item.sample_id: _wire_rows(output)
        for item, output in zip(public, outputs, strict=True)
    }
    payload = frozen_yolox.run_yolox(public, lambda item: wires[item.sample_id])
    return frozen_yolox.trusted_coco_map(state, payload)


def eval_frozen_yolox_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del helper, normalization_by_task
    examples = by_task.get(TASK) if set(by_task) == {TASK} else None
    if not examples:
        raise ValueError("frozen YOLOX requires its exact non-empty COCO task")
    outputs = []
    for example in examples:
        ci = dict(case_input)
        ci.update(yolox_input_tensors(example, device=device))
        # Accuracy is inference-only; without no_grad, retaining all panel
        # outputs also retains every forward's autograd graph and activations.
        with torch.no_grad():
            outputs.append(forward_fn(ci))
    result = _trusted_score(examples, outputs)
    return float(result["score"]), [
        {"task": TASK, "acc": result["score"], "n": result["count"], **result}
    ]


def isolated_frozen_yolox_accuracy(
    proxy: Any, examples: Sequence[Mapping[str, Any]], *, device: str
):
    outputs = [
        proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=yolox_input_tensors(example, device=device),
            rows=[{"expected_batch": 1}],
        )
        for example in examples
    ]
    result = _trusted_score(examples, outputs)
    return float(result["score"]), [
        {"task": TASK, "acc": result["score"], "n": result["count"], **result}
    ]


def prepare_frozen_yolox_timing(
    *,
    scored_by_task,
    helper,
    case_input,
    params,
    ref_dtype,
    baseline_fn,
    device,
    timed_input_seed=None,
    n_prompts=None,
):
    del helper, params, ref_dtype, baseline_fn, n_prompts
    examples = scored_by_task.get(TASK) or []
    if not examples:
        raise ValueError("frozen YOLOX timing requires a COCO image")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int):
        ci = dict(case_input)
        ci.update(
            yolox_input_tensors(
                examples[(offset + int(index)) % len(examples)], device=device
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "forward_postprocess"


__all__ = [
    "FAMILY",
    "TASK",
    "build_frozen_yolox_case_input",
    "load_frozen_yolox_helper",
    "load_frozen_yolox_examples",
    "frozen_yolox_baseline",
    "make_frozen_yolox_baseline_fn",
    "eval_frozen_yolox_accuracy",
    "isolated_frozen_yolox_accuracy",
    "prepare_frozen_yolox_timing",
    "yolox_input_tensors",
    "PUBLIC_PROXY_DATASET_KEY",
    "PUBLIC_PROXY_ROWS",
    "load_public_yolox_self_check_examples",
    "validate_frozen_yolox_output",
]
