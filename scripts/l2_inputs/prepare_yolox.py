#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare three YOLOX-X L2 packages from one reference forward.

Model loading, image preprocessing and execution use the L3 implementation.
Weights and activations are captured together from that forward.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_manifest import (  # noqa: E402
    load_capture_template,
    write_package,
)
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    select_materialization_item,
    selected_depth_roles,
    selected_eligible_ranks,
)

from scripts.l2_inputs.yolox_capture_helpers import (  # noqa: E402
    _baseconv,
    _csp_weights,
    csp_contract,
)
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    run_capture_cli,
    similarity as _similarity,
)


REVISION = "e1052df71842031413f6030723c3607b839c80ce"


@dataclass(frozen=True)
class DepthSpec:
    role: str
    module_path: str
    projection_path: str | None = None


@dataclass(frozen=True)
class PanelSpec:
    package_id: str
    case_id: str
    input_id: str
    depths: tuple[DepthSpec, ...]


SPECS = (
    PanelSpec(
        "yolox_split_transform_merge_block_four_bottleneck_stage_fp32_v1_panel_v1",
        "split_transform_merge_block",
        "four_bottleneck_stage",
        (DepthSpec("shallow", "backbone.backbone.dark2.1"),),
    ),
    PanelSpec(
        "yolox_split_transform_merge_block_twelve_bottleneck_stage_fp32_v1_panel_v1",
        "split_transform_merge_block",
        "twelve_bottleneck_stage",
        (
            DepthSpec("shallow", "backbone.backbone.dark3.1"),
            DepthSpec("deep", "backbone.backbone.dark4.1"),
        ),
    ),
    PanelSpec(
        "yolox_upsample_concat_fusion_four_bottleneck_pyramid_fp32_v1_panel_v1",
        "upsample_concat_fusion",
        "four_bottleneck_pyramid",
        (
            DepthSpec("shallow", "backbone.C3_p4", "backbone.lateral_conv0"),
            DepthSpec("deep", "backbone.C3_p3", "backbone.reduce_conv1"),
        ),
    ),
)


def _selected_depths(spec: PanelSpec) -> tuple[DepthSpec, ...]:
    ranks = selected_eligible_ranks(len(spec.depths))
    if selected_depth_roles(len(spec.depths)) == ("self_check",):
        chosen = spec.depths[ranks[0]]
        return (DepthSpec("self_check", chosen.module_path, chosen.projection_path),)
    return tuple(spec.depths[rank] for rank in ranks)


def _all_module_paths() -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(depth.module_path for spec in SPECS for depth in spec.depths)
    )


def _capture_once(
    case_input: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor]]:
    """Capture every V2 boundary around one call to the final L3 reference."""
    from kacobench.evaluation.l3.frozen_yolox_formal import frozen_yolox_baseline

    wrapped = case_input["module"]
    model = wrapped.model
    modules = dict(model.named_modules())
    missing = sorted(set(_all_module_paths()) - set(modules))
    if missing:
        raise RuntimeError(f"final YOLOX module paths changed: {missing}")
    parameter_dtypes = sorted(
        {str(value.dtype).removeprefix("torch.") for value in model.parameters()}
    )
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(
            f"final YOLOX parameter precision changed: {parameter_dtypes}"
        )

    captures = {path: {} for path in _all_module_paths()}
    execution_order: list[str] = []
    handles = []
    for path in _all_module_paths():
        handles.append(
            modules[path].register_forward_pre_hook(
                lambda _module, _args, key=path: execution_order.append(key)
            )
        )
    for path in (
        "backbone.backbone.dark2.1",
        "backbone.backbone.dark3.1",
        "backbone.backbone.dark4.1",
    ):
        module = modules[path]

        def split_pre(_module, args, *, key=path):
            captures[key]["lateral"] = args[0].detach().clone()

        def split_out(_module, _args, output, *, key=path):
            captures[key]["official"] = output.detach().clone()

        handles.extend(
            (
                module.register_forward_pre_hook(split_pre),
                module.register_forward_hook(split_out),
            )
        )
    for depth in SPECS[2].depths:
        assert depth.projection_path is not None
        projection = modules[depth.projection_path]
        csp = modules[depth.module_path]

        def projection_pre(_module, args, *, key=depth.module_path):
            captures[key]["upper"] = args[0].detach().clone()

        def projection_out(_module, _args, output, *, key=depth.module_path):
            captures[key]["upper_projected"] = output.detach().clone()

        def csp_pre(_module, args, *, key=depth.module_path, csp_module=csp):
            combined = args[0].detach().clone()
            channels = int(csp_module.conv3.conv.out_channels)
            captures[key]["combined"] = combined
            captures[key]["lateral"] = combined[:, channels:].contiguous()

        def csp_out(_module, _args, output, *, key=depth.module_path):
            captures[key]["official"] = output.detach().clone()

        handles.extend(
            (
                projection.register_forward_pre_hook(projection_pre),
                projection.register_forward_hook(projection_out),
                csp.register_forward_pre_hook(csp_pre),
                csp.register_forward_hook(csp_out),
            )
        )

    actual = dict(case_input)
    actual.update(tensors)
    entered_autocast = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            wire = frozen_yolox_baseline(actual)
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast:
        raise RuntimeError(
            "final YOLOX execution unexpectedly entered with autocast enabled"
        )
    if execution_order != list(_all_module_paths()):
        raise RuntimeError(
            f"final YOLOX eligible execution order changed: {execution_order}"
        )
    if wire.dtype != torch.float32 or not bool(torch.isfinite(wire).all()):
        raise RuntimeError("final YOLOX result is not finite FP32")
    for path, values in captures.items():
        expected = {"lateral", "official"}
        if path in {"backbone.C3_p4", "backbone.C3_p3"}:
            expected |= {"upper", "upper_projected", "combined"}
            reconstructed = F.interpolate(
                values["upper_projected"],
                size=values["lateral"].shape[-2:],
                mode="nearest",
            )
            if not torch.equal(
                reconstructed,
                values["combined"][:, : reconstructed.shape[1]],
            ):
                raise RuntimeError(f"final YOLOX fusion trajectory differs at {path}")
        if set(values) != expected:
            raise RuntimeError(f"V2 capture incomplete at {path}: {sorted(values)}")
        if any(value.dtype != torch.float32 for value in values.values()):
            raise RuntimeError(f"V2 boundary precision differs at {path}")
    return captures


def _weights_and_activations(
    modules: Mapping[str, Any],
    capture: Mapping[str, Mapping[str, torch.Tensor]],
    depth: DepthSpec,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    weights = _csp_weights(modules[depth.module_path])
    activations = {"lateral": capture[depth.module_path]["lateral"]}
    if depth.projection_path is not None:
        _baseconv(weights, "upper_projection", modules[depth.projection_path])
        weights["upper_projection"] = weights.pop("upper_projection_weight")
        activations["upper"] = capture[depth.module_path]["upper"]
    return weights, activations


def _build_direct_package(
    package: Path,
    *,
    spec: PanelSpec,
    modules: Mapping[str, Any],
    capture: Mapping[str, Mapping[str, torch.Tensor]],
) -> None:
    """Build a panel from the current forward; never open an old panel."""
    template = load_capture_template(ROOT, spec.package_id)
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    semantic_scalars = None
    selected_depths = _selected_depths(spec)
    for depth in selected_depths:
        weights, activations = _weights_and_activations(modules, capture, depth)
        weights_by_depth[depth.role] = {
            name: value.detach().cpu().contiguous() for name, value in weights.items()
        }
        activations_by_depth[depth.role] = {
            name: value.detach().cpu().contiguous()
            for name, value in activations.items()
        }
        contract = csp_contract(modules[depth.module_path])
        scalars = {
            "bottleneck_count": int(contract["bottleneck_count"]),
            "bottleneck_shortcut": bool(contract["bottleneck_shortcut"]),
            "bn_eps": float(contract["bn_eps"]),
            "operation": spec.case_id,
        }
        if semantic_scalars is None:
            semantic_scalars = scalars
        elif semantic_scalars != scalars:
            raise RuntimeError(
                f"V2 depth scalar contract differs within {spec.package_id}"
            )
        # Captures originate inside the official inference-only YOLOX forward.
        # Keep parity inference-only so autograd does not attempt to save
        # inference tensors for backward.
        with torch.inference_mode():
            predicted = structural_output(
                {"operation": spec.case_id},
                {**weights, **activations, **scalars},
                torch.float32,
            )
        parity = _similarity(predicted, capture[depth.module_path]["official"])
        if not parity["pass"]:
            raise RuntimeError(
                f"V2 {spec.case_id}/{depth.role} parity failed: {parity}"
            )
    assert semantic_scalars is not None
    write_package(
        package,
        package_id=spec.package_id,
        source_id=template["source_id"],
        family=template["family"],
        case_id=spec.case_id,
        input_id=spec.input_id,
        operation=spec.case_id,
        semantic_scalars=semantic_scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts={
            depth.role: template["precision_context"] for depth in selected_depths
        },
    )


def conform(
    *,
    repo_root: Path,
    meta: Path,
    source_root: Path,
    checkpoint: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("V2 L2 panel capture requires CUDA")
    from kacobench import asset_paths

    asset_paths.pin_source_cache(source_root, "yolox-0.1.1rc0")
    asset_paths.pin_checkpoint_cache(
        checkpoint, f"Megvii-BaseDetection--YOLOX/{REVISION}/yolox_x.pth"
    )
    os.environ["KACO_DATASET_CACHE"] = str(data_root)

    from kacobench.evaluation.l3.frozen_yolox_formal import (
        TASK,
        build_frozen_yolox_case_input,
        load_frozen_yolox_examples,
        yolox_input_tensors,
    )

    meta_record = json.loads(meta.read_text(encoding="utf-8"))
    case_input = build_frozen_yolox_case_input(
        meta_record,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    by_task = load_frozen_yolox_examples(
        meta_record, max_examples=None, allow_download=False
    )
    examples = by_task.get(TASK)
    if not isinstance(examples, list) or not examples:
        raise RuntimeError("final V2 loader returned no frozen COCO examples")
    _row_selection_index, example = select_materialization_item(examples)
    tensors = yolox_input_tensors(example, device="cuda")
    captures = _capture_once(case_input, tensors)
    modules = dict(case_input["module"].model.named_modules())
    for spec in SPECS:
        _build_direct_package(
            asset_root / spec.package_id,
            spec=spec,
            modules=modules,
            capture=captures,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        repo_root=ROOT,
        meta=ROOT / "cases/l3/vision/yolox_x_coco/full/meta.json",
        source_root=None,
        checkpoint=None,
        data_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
