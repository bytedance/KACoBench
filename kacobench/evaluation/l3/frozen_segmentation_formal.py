# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal InternImage-T ADE20K forward/postprocess path.

The candidate receives one current, label-free preprocessed image.  ADE20K masks
remain in the trusted evaluator, which converts the bounded label-map output to
the frozen RLE carrier and computes dataset-level mIoU.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Sequence

import torch

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe
from kacobench.evaluation.l3 import frozen_segmentation


FAMILY = "frozen_segmentation"
TASK = "ade20k_frozen_segmentation"
MODEL_ID = "OpenGVLab/InternImage:upernet_internimage_t_512_160k_ade20k.pth"
MODEL_REVISION = (
    "code=31c962dc6c1ceb23e580772f7daaa6944694fbe6;"
    "weights=e605869a3b119d8a815830455c47b16f64387cd3"
)
DATASET_KEY = "ade20k_segmentation"
PUBLIC_PROXY_ROWS = 16
PUBLIC_PROXY_INPUT = {
    "path": "ade20k_train_proxy_inputs.jsonl",
    "rows": 128,
}
PUBLIC_PROXY_REFERENCE = {
    "path": "ade20k_train_proxy_references.jsonl",
    "rows": 128,
}
CONFIG_RELATIVE = "segmentation/configs/ade20k/upernet_internimage_t_512_160k_ade20k.py"
BACKBONE_RELATIVE = "segmentation/mmseg_custom/models/backbones/intern_image.py"
NUM_CLASSES = 150
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
MAX_SCALE = (2048, 512)
SIZE_DIVISOR = 32


def _source_paths() -> tuple[Path, Path, Path]:
    source_cache = asset_paths.source_cache()
    root = source_cache / "internimage-31c962d"
    config, backbone = root / CONFIG_RELATIVE, root / BACKBONE_RELATIVE
    if any(
        not path.is_file() or path.stat().st_size == 0 for path in (config, backbone)
    ):
        raise ValueError("InternImage config/backbone source is missing or empty")
    return root, config, backbone


def _install_source_import_path(root: Path) -> None:
    """Expose the pinned source tree's package root to its official imports."""
    for path in (root / "segmentation", root / "segmentation" / "ops_dcnv3"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


class InternImageADE20KProcessor:
    """Deterministic equivalent of the pinned MMSeg test pipeline.

    The selected config performs keep-ratio resize to ``(2048, 512)``, a
    ``ResizeToMultiple(32)``, ImageNet RGB normalization, then CHW conversion.
    OpenCV is pinned by the runtime environment so interpolation and rounding are
    fixed without requiring the model-only MMCV CUDA extension on the evaluator.
    """

    def __call__(self, image: Any, *, device: str = "cpu") -> dict[str, Any]:
        import cv2
        import numpy as np
        import torch

        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        height, width = map(int, array.shape[:2])
        scale = min(
            MAX_SCALE[0] / max(width, height), MAX_SCALE[1] / min(width, height)
        )
        resized_w = max(1, int(width * scale + 0.5))
        resized_h = max(1, int(height * scale + 0.5))
        resized = cv2.resize(
            array, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
        )
        aligned_w = int(math.ceil(resized_w / SIZE_DIVISOR) * SIZE_DIVISOR)
        aligned_h = int(math.ceil(resized_h / SIZE_DIVISOR) * SIZE_DIVISOR)
        if (aligned_w, aligned_h) != (resized_w, resized_h):
            resized = cv2.resize(
                resized, (aligned_w, aligned_h), interpolation=cv2.INTER_LINEAR
            )
        normalized = resized.astype(np.float32) - np.asarray(MEAN, dtype=np.float32)
        normalized /= np.asarray(STD, dtype=np.float32)
        pixels = (
            torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).contiguous()
        )
        return {
            "pixel_values": pixels.to(device=device, dtype=torch.float32),
            "original_size": torch.tensor(
                [[height, width]], dtype=torch.int64, device=device
            ),
        }


def load_frozen_segmentation_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
) -> InternImageADE20KProcessor:
    del recipe, allow_download
    _source_paths()
    return InternImageADE20KProcessor()


def _install_unused_mmcv_guards(mmcv_module: Any) -> list[str]:
    calls: list[str] = []

    def unavailable(name: str):
        def guarded(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            calls.append(name)
            raise RuntimeError(
                f"unexpected execution of unused optional MMCV op: {name}"
            )

        return guarded

    class GuardedCrissCrossAttention:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            unavailable("CrissCrossAttention")(*args, **kwargs)

    class GuardedPSAMask:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            unavailable("PSAMask")(*args, **kwargs)

    guarded = types.ModuleType("mmcv.ops")
    guarded.sigmoid_focal_loss = unavailable("sigmoid_focal_loss")
    guarded.point_sample = unavailable("point_sample")
    guarded.CrissCrossAttention = GuardedCrissCrossAttention
    guarded.PSAMask = GuardedPSAMask
    sys.modules["mmcv.ops"] = guarded
    mmcv_module.ops = guarded
    return calls


class _ForwardPostprocess(torch.nn.Module):
    def __init__(self, module: Any, guarded_calls: list[str]):
        super().__init__()
        self.module = module
        self.guarded_calls = guarded_calls

    def forward(self, pixel_values: Any, original_size: Any) -> Any:
        import torch.nn.functional as F

        height, width = (int(value) for value in original_size[0].tolist())
        input_height, input_width = map(int, pixel_values.shape[-2:])
        metadata = [
            {
                "ori_shape": (height, width, 3),
                "img_shape": (input_height, input_width, 3),
                "pad_shape": (input_height, input_width, 3),
                "scale_factor": 1.0,
                "flip": False,
            }
        ]
        logits = self.module.encode_decode(pixel_values, metadata)
        if self.guarded_calls:
            raise RuntimeError("InternImage executed a guarded optional MMCV op")
        if tuple(logits.shape[:2]) != (1, NUM_CLASSES) or not bool(
            torch.isfinite(logits).all()
        ):
            raise ValueError("InternImage ADE20K logits geometry/value differs")
        if tuple(logits.shape[-2:]) != (height, width):
            logits = F.interpolate(
                logits.to(torch.float32),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        return logits.argmax(dim=1).to(torch.int32)


def build_frozen_segmentation_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    from PIL import Image, ImageDraw
    import mmcv

    guarded_calls = _install_unused_mmcv_guards(mmcv)
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmseg.models import build_segmentor

    source, config_path, backbone_path = _source_paths()
    _install_source_import_path(source)
    checkpoint_cache = asset_paths.checkpoint_cache()
    checkpoint = (
        checkpoint_cache
        / "OpenGVLab--InternImage"
        / "e605869a3b119d8a815830455c47b16f64387cd3"
        / "upernet_internimage_t_512_160k_ade20k.pth"
    )
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError(f"InternImage-T checkpoint is missing or empty: {checkpoint}")

    module_name = "kaco_internimage_backbone"
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, backbone_path)
        if spec is None or spec.loader is None:
            raise ValueError("cannot load the pinned InternImage backbone module")
        backbone = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = backbone
        # InternImage 31c962d imports the pre-1.0 compatibility path
        # ``timm.models.layers``.  Timm 1.0.23 still ships that package but its
        # re-export module is internally inconsistent; the canonical
        # ``timm.layers`` API provides the same official DropPath/trunc_normal_
        # symbols.  Alias it only while executing the frozen backbone source so
        # other models keep the shared runtime unchanged.
        import timm.layers as timm_layers

        legacy_name = "timm.models.layers"
        previous_legacy = sys.modules.get(legacy_name)
        timm_models = sys.modules.get("timm.models")
        missing = object()
        previous_attribute = (
            getattr(timm_models, "layers", missing)
            if timm_models is not None
            else missing
        )
        sys.modules[legacy_name] = timm_layers
        if timm_models is not None:
            timm_models.layers = timm_layers
        try:
            spec.loader.exec_module(backbone)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        finally:
            if previous_legacy is None:
                sys.modules.pop(legacy_name, None)
            else:
                sys.modules[legacy_name] = previous_legacy
            if timm_models is not None:
                if previous_attribute is missing:
                    delattr(timm_models, "layers")
                else:
                    timm_models.layers = previous_attribute
    config = Config.fromfile(str(config_path))
    config.model.pretrained = None
    config.model.train_cfg = None
    module = build_segmentor(config.model, test_cfg=config.get("test_cfg"))
    load_checkpoint(module, str(checkpoint), map_location="cpu", strict=True)
    module.eval().to(device=device, dtype=torch.float32)
    image = Image.new("RGB", (768, 512), (92, 142, 188))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 310, 768, 512), fill=(98, 126, 72))
    draw.polygon(((110, 310), (260, 120), (420, 310)), fill=(180, 174, 154))
    public_tensors = InternImageADE20KProcessor()(image, device=device)
    return {
        **public_tensors,
        "module": _ForwardPostprocess(module, guarded_calls),
        "num_classes": NUM_CLASSES,
        "model_kind": "internimage_upernet_forward_postprocess",
        "_dtype": torch.float32,
    }


def frozen_segmentation_baseline(case_input: Mapping[str, Any]) -> Any:
    return case_input["module"](case_input["pixel_values"], case_input["original_size"])


def make_frozen_segmentation_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return frozen_segmentation_baseline


def load_frozen_segmentation_examples(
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
        raise ValueError("frozen ADE20K dataset/evaluator-only binding differs")
    root = asset_paths.dataset_cache() / DATASET_KEY
    public, trusted = frozen_segmentation.prepare_segmentation_panel(
        root,
        input_binding=asset["input"],
        reference_binding=asset["reference"],
        max_examples=max_examples,
    )
    return {
        TASK: [
            {
                "sample_id": item.sample_id,
                "image": item.image,
                "size": item.size,
                "gold_mask": mask,
            }
            for item, mask in zip(public, trusted.masks, strict=True)
        ]
    }


def load_public_frozen_segmentation_self_check_examples(
    root: str | Path,
    *,
    max_examples: int = PUBLIC_PROXY_ROWS,
) -> dict[str, list[dict[str, Any]]]:
    public, trusted = frozen_segmentation.prepare_segmentation_panel(
        Path(root),
        input_binding=PUBLIC_PROXY_INPUT,
        reference_binding=PUBLIC_PROXY_REFERENCE,
        max_examples=max_examples,
    )
    return {
        TASK: [
            {
                "sample_id": item.sample_id,
                "image": item.image,
                "size": item.size,
                "gold_mask": mask,
            }
            for item, mask in zip(public, trusted.masks, strict=True)
        ]
    }


def segmentation_input_tensors(
    example: Mapping[str, Any], processor: Any, *, device: str
) -> dict[str, Any]:
    return processor(example["image"], device=device)


def public_frozen_segmentation_self_check_inputs(
    case_input: Mapping[str, Any],
    examples,
    *,
    device: str,
) -> list[dict[str, Any]]:
    """Prepare the first three public ADE20K train images for timing."""

    processor = InternImageADE20KProcessor()
    rows = []
    for example in examples[:3]:
        prepared = dict(case_input)
        prepared.update(segmentation_input_tensors(example, processor, device=device))
        rows.append(prepared)
    return rows


def validate_frozen_segmentation_output(
    output: Any, case_input: Mapping[str, Any]
) -> None:
    size = tuple(int(value) for value in case_input["original_size"][0].tolist())
    _label_map(output, size)


def _label_map(output: Any, size: tuple[int, int]) -> Any:
    import torch

    if (
        type(output) is not torch.Tensor
        or output.layout is not torch.strided
        or output.dtype not in {torch.int32, torch.int64, torch.uint8}
        or tuple(output.shape) != (1, *size)
        or not output.is_contiguous()
        or bool((output < 0).any())
        or bool((output >= NUM_CLASSES).any())
    ):
        raise ValueError(
            "InternImage output must be a dense integer [1,H,W] ADE20K label map"
        )
    return output.detach().to(device="cpu", dtype=torch.int32)[0]


def _trusted_score(
    examples: Sequence[Mapping[str, Any]], maps: Sequence[Any]
) -> dict[str, Any]:
    public = tuple(
        frozen_segmentation.PublicSegmentationInput(
            str(row["sample_id"]), None, tuple(row["size"])
        )
        for row in examples
    )
    trusted = frozen_segmentation.TrustedSegmentation(
        tuple(str(row["sample_id"]) for row in examples),
        tuple(row["gold_mask"] for row in examples),
        tuple(tuple(row["size"]) for row in examples),
    )
    by_id = {row["sample_id"]: value for row, value in zip(examples, maps, strict=True)}
    carrier = frozen_segmentation.run_segmentation(
        public, lambda item: by_id[item.sample_id]
    )
    return frozen_segmentation.trusted_miou(trusted, carrier)


def eval_frozen_segmentation_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError("frozen segmentation requires its exact non-empty ADE20K task")
    maps = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(segmentation_input_tensors(example, helper, device=device))
        maps.append(_label_map(forward_fn(ci), tuple(example["size"])))
    result = _trusted_score(by_task[TASK], maps)
    return float(result["score"]), [
        {"task": TASK, "acc": result["score"], "n": result["count"], **result}
    ]


def isolated_frozen_segmentation_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    processor: Any,
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    maps = []
    for example in examples:
        height, width = map(int, example["size"])
        output = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=segmentation_input_tensors(
                example, processor, device=device
            ),
            rows=[
                {
                    "expected_batch": 1,
                    "target_size": [height, width],
                    "num_classes": NUM_CLASSES,
                }
            ],
        )
        maps.append(_label_map(output, (height, width)))
    result = _trusted_score(examples, maps)
    return float(result["score"]), [
        {"task": TASK, "acc": result["score"], "n": result["count"], **result}
    ]


def prepare_frozen_segmentation_timing(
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
    del params, ref_dtype, baseline_fn, timed_input_seed, n_prompts
    examples = scored_by_task.get(TASK) or []
    if not examples:
        raise ValueError("frozen segmentation timing requires one ADE20K image")

    def input_for(index: int):
        ci = dict(case_input)
        ci.update(
            segmentation_input_tensors(
                examples[int(index) % len(examples)], helper, device=device
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "forward_postprocess"


__all__ = [
    "FAMILY",
    "TASK",
    "NUM_CLASSES",
    "DATASET_KEY",
    "PUBLIC_PROXY_ROWS",
    "PUBLIC_PROXY_INPUT",
    "PUBLIC_PROXY_REFERENCE",
    "InternImageADE20KProcessor",
    "build_frozen_segmentation_case_input",
    "load_frozen_segmentation_helper",
    "load_frozen_segmentation_examples",
    "load_public_frozen_segmentation_self_check_examples",
    "segmentation_input_tensors",
    "public_frozen_segmentation_self_check_inputs",
    "validate_frozen_segmentation_output",
    "frozen_segmentation_baseline",
    "make_frozen_segmentation_baseline_fn",
    "eval_frozen_segmentation_accuracy",
    "isolated_frozen_segmentation_accuracy",
    "prepare_frozen_segmentation_timing",
]
