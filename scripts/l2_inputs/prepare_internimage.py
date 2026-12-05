#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare InternImage FFN and pyramid-pooling L2 inputs.

The final L3 helper, workload loader, case builder, preprocessor and baseline
own every part of model execution.  This script only attaches read-only hooks
to that exact execution and serializes bindings whose frozen L2 implementation
is source-faithful.
"""

from __future__ import annotations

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

from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_clone as _cpu,
    dtype_name as _dtype,
    run_capture_cli,
)


SLOT = "V3"
CHECKPOINT_ID = "OpenGVLab/InternImage:upernet_internimage_t_512_160k_ade20k.pth"
REVISION = (
    "code=31c962dc6c1ceb23e580772f7daaa6944694fbe6;"
    "weights=e605869a3b119d8a815830455c47b16f64387cd3"
)
WORKLOAD = "ADE20K validation semantic segmentation"
PHASE = "forward_postprocess"
EXPECTED_BLOCKS = 30
SELECTED_BLOCKS = tuple(selected_eligible_ranks(EXPECTED_BLOCKS))
DEPTH_ROLES = selected_depth_roles(EXPECTED_BLOCKS)
META_PATH = ROOT / "cases/l3/vision/internimage_t_ade20k/full/meta.json"
CONFIG_RELATIVE = "segmentation/configs/ade20k/upernet_internimage_t_512_160k_ade20k.py"
BACKBONE_RELATIVE = "segmentation/mmseg_custom/models/backbones/intern_image.py"
DCNV3_RELATIVE = "segmentation/ops_dcnv3/modules/dcnv3.py"

FFN_PACKAGE_ID = "internimage_v3_gelu_feed_forward_exact_gelu_fp32_v1_panel_v1"
PPM_PACKAGE_ID = (
    "internimage_v3_pyramid_pooling_fusion_compact_multiscale_fp32_v1_panel_v1"
)
FFN_SOURCE_ID = f"{SLOT}:InternImage-T:gelu_feed_forward:exact_gelu"
PPM_SOURCE_ID = f"{SLOT}:InternImage-T:pyramid_pooling_fusion:compact_multiscale"


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1).cpu()
    right = expected.detach().float().reshape(-1).cpu()
    if left.shape != right.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "pass": False,
        }
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    max_abs = float(delta.abs().max())
    return {
        "shape_match": True,
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": max_abs,
        "pass": bool(relative_l2 <= 2e-5 and cosine >= 0.999999),
    }


def _validate_source_assets(checkpoint: Path, source_root: Path) -> None:
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError("V3 checkpoint is missing or empty")
    for relative in (CONFIG_RELATIVE, BACKBONE_RELATIVE, DCNV3_RELATIVE):
        path = source_root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"V3 source file is missing or empty: {relative}")


def _blocks(model: Any) -> list[tuple[int, int, Any]]:
    blocks = [
        (stage_index, block_index, block)
        for stage_index, stage in enumerate(model.backbone.levels)
        for block_index, block in enumerate(stage.blocks)
    ]
    if len(blocks) != EXPECTED_BLOCKS:
        raise RuntimeError(f"V3 eligible block count changed: {len(blocks)}")
    return blocks


def _capture_final_l3(
    case_input: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach hooks and invoke the final L3 baseline exactly once."""
    from kacobench.evaluation.l3.frozen_segmentation_formal import (
        frozen_segmentation_baseline,
    )

    wrapper = case_input["module"]
    model = wrapper.module
    blocks = _blocks(model)
    selected = set(SELECTED_BLOCKS)
    dcn_order: list[int] = []
    mlp_order: list[int] = []
    captures: dict[str, Any] = {
        "dcn": {rank: {} for rank in SELECTED_BLOCKS},
        "ffn": {rank: {} for rank in SELECTED_BLOCKS},
        "ppm": {},
    }
    handles = []
    for rank, (_stage_index, _block_index, block) in enumerate(blocks):

        def dcn_pre(_module, args, *, index=rank):
            dcn_order.append(index)
            if index in selected:
                captures["dcn"][index]["x"] = _cpu(args[0])

        def dcn_post(_module, _args, output, *, index=rank):
            if index in selected:
                captures["dcn"][index]["official_output"] = _cpu(output)

        def mlp_pre(_module, args, *, index=rank):
            mlp_order.append(index)
            if index in selected:
                captures["ffn"][index]["x"] = _cpu(args[0])

        def mlp_post(_module, _args, output, *, index=rank):
            if index in selected:
                captures["ffn"][index]["official_output"] = _cpu(output)

        handles.extend(
            (
                block.dcn.register_forward_pre_hook(dcn_pre),
                block.dcn.register_forward_hook(dcn_post),
                block.mlp.register_forward_pre_hook(mlp_pre),
                block.mlp.register_forward_hook(mlp_post),
            )
        )

    ppm = model.decode_head.psp_modules
    bottleneck = model.decode_head.bottleneck
    ppm_calls = 0
    bottleneck_calls = 0

    def ppm_pre(_module, args):
        nonlocal ppm_calls
        ppm_calls += 1
        captures["ppm"]["x"] = _cpu(args[0])

    def ppm_post(_module, _args, output):
        captures["ppm"]["branch_outputs"] = [_cpu(value) for value in output]

    def bottleneck_pre(_module, args):
        nonlocal bottleneck_calls
        bottleneck_calls += 1
        captures["ppm"]["concat"] = _cpu(args[0])

    def bottleneck_post(_module, _args, output):
        captures["ppm"]["official_output"] = _cpu(output)

    handles.extend(
        (
            ppm.register_forward_pre_hook(ppm_pre),
            ppm.register_forward_hook(ppm_post),
            bottleneck.register_forward_pre_hook(bottleneck_pre),
            bottleneck.register_forward_hook(bottleneck_post),
        )
    )
    entered_autocast = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            frozen_segmentation_baseline(case_input)
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast or torch.is_autocast_enabled():
        raise RuntimeError("V3 final L3 forward unexpectedly used ambient autocast")
    expected_order = list(range(EXPECTED_BLOCKS))
    if dcn_order != expected_order or mlp_order != expected_order:
        raise RuntimeError(
            f"V3 final execution order changed: dcn={dcn_order}, mlp={mlp_order}"
        )
    if (ppm_calls, bottleneck_calls) != (1, 1):
        raise RuntimeError("V3 PPM/bottleneck did not execute exactly once")
    if wrapper.guarded_calls:
        raise RuntimeError(
            f"V3 final L3 used guarded optional ops: {wrapper.guarded_calls}"
        )
    for rank in SELECTED_BLOCKS:
        if set(captures["dcn"][rank]) != {"x", "official_output"}:
            raise RuntimeError(f"V3 DCNv3 capture incomplete at rank {rank}")
        if set(captures["ffn"][rank]) != {"x", "official_output"}:
            raise RuntimeError(f"V3 FFN capture incomplete at rank {rank}")
    if set(captures["ppm"]) != {"x", "branch_outputs", "concat", "official_output"}:
        raise RuntimeError("V3 PPM capture incomplete")
    parameter_dtypes = sorted({_dtype(parameter) for parameter in model.parameters()})
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(f"V3 final parameter dtypes changed: {parameter_dtypes}")
    captured_dtypes = sorted(
        {
            _dtype(value)
            for group in (captures["dcn"], captures["ffn"])
            for row in group.values()
            for value in row.values()
        }
        | {
            _dtype(value)
            for name, value in captures["ppm"].items()
            if name != "branch_outputs"
        }
        | {_dtype(value) for value in captures["ppm"]["branch_outputs"]}
    )
    if captured_dtypes != ["float32"]:
        raise RuntimeError(f"V3 final boundary dtypes changed: {captured_dtypes}")
    return captures


def _ffn_weights(block: Any) -> dict[str, torch.Tensor]:
    return {
        "in_weight": _cpu(block.mlp.fc1.weight),
        "in_bias": _cpu(block.mlp.fc1.bias),
        "out_weight": _cpu(block.mlp.fc2.weight),
        "out_bias": _cpu(block.mlp.fc2.bias),
    }


def _conv_norm(module: Any) -> tuple[Any, Any]:
    conv = module.conv
    norm = module.norm
    if conv.bias is not None:
        raise RuntimeError("V3 UPerNet ConvModule unexpectedly has convolution bias")
    if norm is None or not hasattr(norm, "running_mean"):
        raise RuntimeError("V3 UPerNet ConvModule norm contract changed")
    return conv, norm


def _ppm_weights(model: Any) -> dict[str, torch.Tensor]:
    ppm = model.decode_head.psp_modules
    branches = [_conv_norm(branch[1]) for branch in ppm]
    fusion_conv, fusion_norm = _conv_norm(model.decode_head.bottleneck)
    return {
        "pool_weights": torch.stack([_cpu(conv.weight) for conv, _norm in branches]),
        "pool_bn_weight": torch.stack([_cpu(norm.weight) for _conv, norm in branches]),
        "pool_bn_bias": torch.stack([_cpu(norm.bias) for _conv, norm in branches]),
        "pool_bn_mean": torch.stack(
            [_cpu(norm.running_mean) for _conv, norm in branches]
        ),
        "pool_bn_var": torch.stack(
            [_cpu(norm.running_var) for _conv, norm in branches]
        ),
        "fusion_weight": _cpu(fusion_conv.weight),
        "fusion_bn_weight": _cpu(fusion_norm.weight),
        "fusion_bn_bias": _cpu(fusion_norm.bias),
        "fusion_bn_mean": _cpu(fusion_norm.running_mean),
        "fusion_bn_var": _cpu(fusion_norm.running_var),
    }


def _precision(
    role_maps: Mapping[str, Mapping[str, torch.Tensor]],
) -> dict[str, Any]:
    value = build_phase_precision_context(
        role_maps,
        slot=SLOT,
        checkpoint=CHECKPOINT_ID,
        revision=REVISION,
        workload=WORKLOAD,
        phase=PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    activations = role_maps["activations"]
    value["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: _dtype(tensor) for name, tensor in sorted(activations.items())
            },
        },
    }
    return value


def _ffn_package(
    *,
    package: Path,
    blocks: list[tuple[int, int, Any]],
    captures: Mapping[int, Any],
) -> None:
    weights_by_depth = {}
    activations_by_depth = {}
    precision_contexts = {}
    for role, rank in zip(DEPTH_ROLES, SELECTED_BLOCKS, strict=True):
        weights = _ffn_weights(blocks[rank][2])
        activations = {"x": captures[rank]["x"]}
        actual = {
            **weights,
            **activations,
            "activation_variant": "exact",
            "operation": "gelu_feed_forward",
        }
        predicted = positionwise_output(
            {"operation": "gelu_feed_forward"},
            {
                name: value.to("cuda") if isinstance(value, torch.Tensor) else value
                for name, value in actual.items()
            },
            torch.float32,
        )
        metrics = _similarity(predicted, captures[rank]["official_output"])
        if not metrics["pass"]:
            raise RuntimeError(
                f"V3 exact GELU FFN parity failed at rank {rank}: {metrics}"
            )
        weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        precision_contexts[role] = _precision(
            {"weights": weights, "activations": activations}
        )
    write_package(
        package,
        package_id=FFN_PACKAGE_ID,
        source_id=FFN_SOURCE_ID,
        family="positionwise_channel_transform",
        case_id="gelu_feed_forward",
        input_id="exact_gelu",
        operation="gelu_feed_forward",
        semantic_scalars={
            "activation_variant": "exact",
            "operation": "gelu_feed_forward",
        },
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def _ppm_package(
    *,
    package: Path,
    model: Any,
    capture: Mapping[str, Any],
) -> None:
    role = selected_depth_roles(1)[0]
    ppm = model.decode_head.psp_modules
    weights = _ppm_weights(model)
    activations = {
        "x": capture["x"],
        # Panel-v1 semantic metadata intentionally accepts JSON scalars only.
        # The four-level geometry is a real integer boundary input, so retain
        # it as an immutable tensor rather than hiding it in a tuple-valued
        # manifest extension.
        "levels": torch.tensor(
            tuple(int(value) for value in ppm.pool_scales), dtype=torch.int64
        ),
    }
    _fusion_conv, fusion_norm = _conv_norm(model.decode_head.bottleneck)
    scalars = {
        "bn_eps": float(fusion_norm.eps),
        "operation": "pyramid_pooling_fusion",
    }
    branch_eps = {float(_conv_norm(branch[1])[1].eps) for branch in ppm}
    if branch_eps != {scalars["bn_eps"]}:
        raise RuntimeError("V3 PPM branch and bottleneck BN eps differ")
    actual = {**weights, **activations, **scalars}
    predicted = structural_output(
        {"operation": "pyramid_pooling_fusion"},
        {
            name: value.to("cuda") if isinstance(value, torch.Tensor) else value
            for name, value in actual.items()
        },
        torch.float32,
    )
    metrics = _similarity(predicted, capture["official_output"])
    if not metrics["pass"]:
        raise RuntimeError(f"V3 pyramid pooling fusion parity failed: {metrics}")
    write_package(
        package,
        package_id=PPM_PACKAGE_ID,
        source_id=PPM_SOURCE_ID,
        family="composite_blocks",
        case_id="pyramid_pooling_fusion",
        input_id="compact_multiscale",
        operation="pyramid_pooling_fusion",
        semantic_scalars=scalars,
        weights={role: weights},
        activations={role: activations},
        precision_contexts={
            role: _precision({"weights": weights, "activations": activations})
        },
    )


def capture(
    *,
    repo_root: Path,
    data_root: Path,
    checkpoint: Path,
    source_root: Path,
) -> tuple[Any, list[tuple[int, int, Any]], dict[str, Any]]:
    """Run the final L3 forward once; return model, blocks and hook captures."""
    if not torch.cuda.is_available():
        raise SystemExit("V3 L2 panel capture requires CUDA")
    _validate_source_assets(checkpoint, source_root)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    from kacobench import asset_paths

    asset_paths.pin_checkpoint_cache(
        checkpoint,
        "OpenGVLab--InternImage/e605869a3b119d8a815830455c47b16f64387cd3/"
        "upernet_internimage_t_512_160k_ade20k.pth",
    )
    asset_paths.pin_source_cache(source_root, "internimage-31c962d")
    # The pinned InternImage backbone imports ``ops_dcnv3`` as a top-level
    # package.  Final L3 keeps that package (and its reviewed compiled
    # extension) under the official ``segmentation`` tree, so reproduce that
    # exact source layout instead of relying on an ambient PYTHONPATH.
    segmentation_root = source_root / "segmentation"
    # The extension wrapper imports both ``ops_dcnv3`` and the compiled
    # ``DCNv3`` module by their official top-level names.
    for import_root in (segmentation_root, segmentation_root / "ops_dcnv3"):
        value = str(import_root)
        if value not in sys.path:
            sys.path.insert(0, value)
    from kacobench.evaluation.l3.frozen_segmentation_formal import (
        TASK,
        build_frozen_segmentation_case_input,
        load_frozen_segmentation_examples,
        load_frozen_segmentation_helper,
        segmentation_input_tensors,
    )

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta.get("slot") != SLOT or meta.get("reference_dtype") != "fp32":
        raise RuntimeError("V3 final L3 meta identity/precision differs")
    helper = load_frozen_segmentation_helper(meta["model_recipe"], allow_download=False)
    case_input = build_frozen_segmentation_case_input(
        meta,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    examples = load_frozen_segmentation_examples(
        meta, max_examples=2, allow_download=False
    )
    _row_selection_index, example = select_materialization_item(examples[TASK])
    actual = dict(case_input)
    actual.update(segmentation_input_tensors(example, helper, device="cuda"))
    captures = _capture_final_l3(actual)
    model = case_input["module"].module
    return model, _blocks(model), captures


def conform(
    *,
    repo_root: Path,
    data_root: Path,
    checkpoint: Path,
    source_root: Path,
    asset_root: Path,
) -> None:
    model, blocks, captures = capture(
        repo_root=repo_root,
        data_root=data_root,
        checkpoint=checkpoint,
        source_root=source_root,
    )
    _ffn_package(
        package=asset_root / FFN_PACKAGE_ID, blocks=blocks, captures=captures["ffn"]
    )
    _ppm_package(
        package=asset_root / PPM_PACKAGE_ID, model=model, capture=captures["ppm"]
    )


def main() -> int:
    return run_capture_cli(
        conform,
        repo_root=ROOT,
        data_root=None,
        checkpoint=None,
        source_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
