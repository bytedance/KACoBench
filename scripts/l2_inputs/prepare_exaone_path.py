#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare four EXAONE-Path L2 packages from one reference forward.

The final L3 case owns checkpoint loading, PCam workload selection, image
preparation, BF16 autocast and model execution.  This tool only attaches hooks
to that exact execution, captures four L2 boundaries at the depths selected
for grader or self-check preparation, and emits panel-v1 packages.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402


SLOT = "H1"
CHECKPOINT = "LGAI-EXAONE/EXAONE-Path-2.0"
REVISION = "dfa9c5f85e193bdee4429115fd96b55fe5d5ae7a"
WORKLOAD = "PCam frozen pathology-embedding kNN inference"
PHASE = "embedding_forward"
EXPECTED_BLOCKS = 12
SELECTED_LAYERS = tuple(selected_eligible_ranks(12))
DEPTH_ROLES = selected_depth_roles(EXPECTED_BLOCKS)
HEADS = 12
NORM_EPS = 1e-5


@dataclass(frozen=True)
class PanelSpec:
    package_id: str
    family: str
    case_id: str
    input_id: str
    operation: str
    source_id: str
    output_key: str
    output_dtype: torch.dtype
    tensor_builder: Callable[
        [Any, Mapping[str, torch.Tensor]],
        tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor]],
    ]
    operator: Callable[[dict[str, Any], dict[str, Any], torch.dtype], torch.Tensor]
    semantic_scalars: Mapping[str, Any]


def _weights_mha(block: Any) -> dict[str, torch.Tensor]:
    return {
        "norm_weight": block.norm1.weight,
        "norm_bias": block.norm1.bias,
        "qkv_weight": block.attn.qkv.weight,
        "qkv_bias": block.attn.qkv.bias,
        "out_weight": block.attn.proj.weight,
        "out_bias": block.attn.proj.bias,
    }


def _weights_ffn(block: Any) -> dict[str, torch.Tensor]:
    return {
        "in_weight": block.mlp.fc1.weight,
        "in_bias": block.mlp.fc1.bias,
        "out_weight": block.mlp.fc2.weight,
        "out_bias": block.mlp.fc2.bias,
    }


def _weights_block(block: Any) -> dict[str, torch.Tensor]:
    return {
        "norm_weights": torch.stack([block.norm1.weight, block.norm2.weight]),
        "norm_biases": torch.stack([block.norm1.bias, block.norm2.bias]),
        "qkv_weight": block.attn.qkv.weight,
        "qkv_bias": block.attn.qkv.bias,
        "attn_out": block.attn.proj.weight,
        "attn_out_bias": block.attn.proj.bias,
        "ff_in": block.mlp.fc1.weight,
        "ff_in_bias": block.mlp.fc1.bias,
        "ff_out": block.mlp.fc2.weight,
        "ff_out_bias": block.mlp.fc2.bias,
    }


def _zero_bias(capture: Mapping[str, torch.Tensor]) -> torch.Tensor:
    sequence = int(capture["q"].shape[-2])
    return torch.zeros(
        1,
        1,
        1,
        sequence,
        dtype=capture["q"].dtype,
        device=capture["q"].device,
    )


def _core_tensors(
    _block: Any,
    capture: Mapping[str, torch.Tensor],
) -> tuple[None, dict[str, torch.Tensor]]:
    return None, {
        "q": capture["q"],
        "k": capture["k"],
        "v": capture["v"],
        "additive_bias": _zero_bias(capture),
    }


def _mha_tensors(
    block: Any,
    capture: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return _weights_mha(block), {
        "hidden": capture["block_input"],
        "additive_bias": _zero_bias(capture),
    }


def _ffn_tensors(
    block: Any,
    capture: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return _weights_ffn(block), {"x": capture["ffn_input"]}


def _block_tensors(
    block: Any,
    capture: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return _weights_block(block), {
        "x": capture["block_input"],
        "additive_bias": _zero_bias(capture),
    }


SPECS = (
    PanelSpec(
        "exaone_path_bidirectional_core_fp32_v1_panel_v1",
        "pairwise_interaction",
        "bidirectional_self_attention",
        "plain_encode",
        "bidirectional_self_attention",
        "H1:EXAONE-Path-2.0:bidirectional_self_attention:fused_qkv",
        "official_context",
        torch.bfloat16,
        _core_tensors,
        pairwise_output,
        {"heads": HEADS, "operation": "bidirectional_self_attention"},
    ),
    PanelSpec(
        "exaone_path_h1_gelu_feed_forward_exact_gelu_fp32_v1_panel_v1",
        "positionwise_channel_transform",
        "gelu_feed_forward",
        "exact_gelu",
        "gelu_feed_forward",
        "H1:EXAONE-Path-2.0:gelu_feed_forward:exact_gelu",
        "official_ffn",
        torch.bfloat16,
        _ffn_tensors,
        positionwise_output,
        {"activation_variant": "exact", "operation": "gelu_feed_forward"},
    ),
    PanelSpec(
        "exaone_path_h1_prenorm_fused_qkv_mha_fp32_v1_panel_v1",
        "pairwise_interaction",
        "prenorm_bidirectional_mha",
        "fused_qkv_bias_aware",
        "prenorm_bidirectional_mha_fused_qkv_bias_aware",
        "H1:EXAONE-Path-2.0:prenorm_bidirectional_mha:fused_qkv_bias_aware",
        "official_mha",
        torch.bfloat16,
        _mha_tensors,
        pairwise_output,
        {
            "heads": HEADS,
            "norm_eps": NORM_EPS,
            "operation": "prenorm_bidirectional_mha_fused_qkv_bias_aware",
        },
    ),
    PanelSpec(
        "exaone_path_h1_prenorm_gelu_encoder_fused_qkv_fp32_v1_panel_v1",
        "composite_blocks",
        "prenorm_gelu_encoder_layer",
        "fused_qkv_bias_aware",
        "prenorm_gelu_encoder_layer_fused_qkv_bias_aware",
        "H1:EXAONE-Path-2.0:prenorm_gelu_encoder_layer:fused_qkv_bias_aware",
        "official_block",
        torch.float32,
        _block_tensors,
        structural_output,
        {
            "heads": HEADS,
            "norm_eps": NORM_EPS,
            "operation": "prenorm_gelu_encoder_layer_fused_qkv_bias_aware",
        },
    ),
)


def _cpu(values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().to("cpu").contiguous() for name, value in values.items()
    }


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    maximum_absolute = float((left - right).abs().max())
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "maximum_absolute": maximum_absolute,
        "thresholds": {"relative_l2": 0.05, "cosine": 0.999},
        "pass": bool(relative_l2 <= 0.05 and cosine >= 0.999),
    }


def _capture_once(
    case_input: Mapping[str, Any],
    pixels: torch.Tensor,
) -> dict[int, dict[str, torch.Tensor]]:
    """Call the final L3 baseline once while observing every H1 boundary."""
    from kacobench.evaluation.l3.frozen_image_knn_formal import (
        frozen_pathology_knn_baseline,
    )

    model = case_input["module"]
    blocks = model.model_first_stg.blocks
    if len(blocks) != EXPECTED_BLOCKS:
        raise RuntimeError(f"final H1 stage-1 block count changed: {len(blocks)}")
    parameter_dtypes = sorted(
        {str(value.dtype).removeprefix("torch.") for value in model.parameters()}
    )
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(f"final H1 parameter dtypes changed: {parameter_dtypes}")

    captures: dict[int, dict[str, torch.Tensor]] = {
        index: {} for index in SELECTED_LAYERS
    }
    execution_order: list[int] = []
    handles = []
    for index, block in enumerate(blocks):
        handles.append(
            block.register_forward_pre_hook(
                lambda _module, _args, layer=index: execution_order.append(layer)
            )
        )
    for index in SELECTED_LAYERS:
        block = blocks[index]

        def block_pre(_module, args, *, layer=index):
            captures[layer]["block_input"] = args[0].detach().clone()

        def qkv_out(_module, _args, output, *, layer=index):
            batch, sequence, packed = output.shape
            head_dim = packed // (3 * HEADS)
            qkv = output.reshape(batch, sequence, 3, HEADS, head_dim).permute(
                2, 0, 3, 1, 4
            )
            captures[layer]["q"] = qkv[0].detach().clone()
            captures[layer]["k"] = qkv[1].detach().clone()
            captures[layer]["v"] = qkv[2].detach().clone()

        def projection_pre(_module, args, *, layer=index):
            merged = args[0]
            batch, sequence, hidden = merged.shape
            captures[layer]["official_context"] = (
                merged.reshape(batch, sequence, HEADS, hidden // HEADS)
                .transpose(1, 2)
                .detach()
                .clone()
            )

        def attention_out(_module, _args, output, *, layer=index):
            captures[layer]["official_mha"] = output.detach().clone()

        def ffn_pre(_module, args, *, layer=index):
            captures[layer]["ffn_input"] = args[0].detach().clone()

        def ffn_out(_module, _args, output, *, layer=index):
            captures[layer]["official_ffn"] = output.detach().clone()

        def block_out(_module, _args, output, *, layer=index):
            captures[layer]["official_block"] = output.detach().clone()

        handles.extend(
            (
                block.register_forward_pre_hook(block_pre),
                block.attn.qkv.register_forward_hook(qkv_out),
                block.attn.proj.register_forward_pre_hook(projection_pre),
                block.attn.register_forward_hook(attention_out),
                block.mlp.register_forward_pre_hook(ffn_pre),
                block.mlp.register_forward_hook(ffn_out),
                block.register_forward_hook(block_out),
            )
        )

    actual = dict(case_input)
    actual["pixel_values"] = pixels
    if torch.is_autocast_enabled():
        raise RuntimeError(
            "H1 final L3 call entered under an unexpected outer autocast"
        )
    try:
        with torch.inference_mode():
            embedding = frozen_pathology_knn_baseline(actual)
    finally:
        for handle in handles:
            handle.remove()
    if execution_order != list(range(EXPECTED_BLOCKS)):
        raise RuntimeError(f"final H1 execution order changed: {execution_order}")
    required = {
        "block_input",
        "q",
        "k",
        "v",
        "official_context",
        "official_mha",
        "ffn_input",
        "official_ffn",
        "official_block",
    }
    for index, captured in captures.items():
        if set(captured) != required:
            raise RuntimeError(
                f"H1 block {index} capture incomplete: {sorted(captured)}"
            )
        expected_dtypes = {
            "block_input": torch.float32,
            "q": torch.bfloat16,
            "k": torch.bfloat16,
            "v": torch.bfloat16,
            "official_context": torch.bfloat16,
            "official_mha": torch.bfloat16,
            "ffn_input": torch.float32,
            "official_ffn": torch.bfloat16,
            "official_block": torch.float32,
        }
        actual_dtypes = {name: value.dtype for name, value in captured.items()}
        if actual_dtypes != expected_dtypes:
            raise RuntimeError(
                f"H1 block {index} boundary dtypes changed: {actual_dtypes}"
            )
    if embedding.dtype != torch.float32 or not bool(torch.isfinite(embedding).all()):
        raise RuntimeError("final H1 embedding is not finite FP32")
    return captures


def _predict(
    spec: PanelSpec,
    weights: Mapping[str, torch.Tensor] | None,
    activations: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    case_input: dict[str, Any] = dict(activations)
    if weights is not None:
        case_input.update(weights)
    case_input.update(spec.semantic_scalars)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return spec.operator(
            {"operation": spec.operation},
            case_input,
            spec.output_dtype,
        )


def _build_package(
    spec: PanelSpec,
    *,
    model: Any,
    captures: Mapping[int, Mapping[str, torch.Tensor]],
    package: Path,
) -> None:
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    precision_contexts: dict[str, Any] = {}
    for role, layer_index in zip(DEPTH_ROLES, SELECTED_LAYERS, strict=True):
        block = model.model_first_stg.blocks[layer_index]
        weights, activations = spec.tensor_builder(block, captures[layer_index])
        weights_cpu = _cpu(weights) if weights is not None else None
        activations_cpu = _cpu(activations)
        if weights_cpu is not None:
            weights_by_depth[role] = weights_cpu
        activations_by_depth[role] = activations_cpu

        device_weights = (
            {name: value.to("cuda") for name, value in weights_cpu.items()}
            if weights_cpu is not None
            else None
        )
        device_activations = {
            name: value.to("cuda") for name, value in activations_cpu.items()
        }
        predicted = _predict(spec, device_weights, device_activations)
        expected = captures[layer_index][spec.output_key]
        parity = _similarity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"H1 {spec.case_id} {role} official parity failed: {parity}"
            )
        role_maps: dict[str, Mapping[str, torch.Tensor]] = {
            "activations": activations_cpu
        }
        if weights_cpu is not None:
            role_maps["weights"] = weights_cpu
        precision = build_phase_precision_context(
            role_maps,
            slot=SLOT,
            checkpoint=CHECKPOINT,
            revision=REVISION,
            workload=WORKLOAD,
            phase=PHASE,
            autocast_enabled=True,
            autocast_device_type="cuda",
            autocast_dtype="bfloat16",
            explicit_casts=(),
        )
        precision["activation_directions"] = {
            "boundary_inputs": {
                "tensor_dtypes": {
                    name: str(value.dtype).removeprefix("torch.")
                    for name, value in sorted(activations_cpu.items())
                },
            },
        }
        precision_contexts[role] = precision

    write_package(
        package,
        package_id=spec.package_id,
        source_id=spec.source_id,
        family=spec.family,
        case_id=spec.case_id,
        input_id=spec.input_id,
        operation=spec.operation,
        semantic_scalars=spec.semantic_scalars,
        weights=weights_by_depth or None,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def conform(
    *,
    repo_root: Path,
    meta: Path,
    checkpoint_root: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("H1 L2 panel capture requires CUDA")
    from kacobench import asset_paths

    asset_paths.pin_hf_snapshot(checkpoint_root, CHECKPOINT, REVISION)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)

    from kacobench.evaluation.checkpoint import ModelRecipe
    from kacobench.evaluation.l3.frozen_image_knn_formal import (
        PATH_TASK,
        _path_pixels,
        build_frozen_pathology_knn_case_input,
        load_frozen_pathology_knn_examples,
        load_frozen_pathology_knn_helper,
    )

    meta_value = json.loads(meta.read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(dict(meta_value["model_recipe"]))
    case_input = build_frozen_pathology_knn_case_input(
        meta_value,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    helper = load_frozen_pathology_knn_helper(recipe, allow_download=False)
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    by_task = load_frozen_pathology_knn_examples(
        meta_value,
        max_examples=2,
        allow_download=False,
    )
    examples = by_task.get(PATH_TASK)
    if not isinstance(examples, list) or not examples:
        raise RuntimeError("final H1 loader returned no PCam examples")
    test_rows = [row for row in examples if row.get("role") == "test"]
    if not test_rows:
        raise RuntimeError("final H1 loader returned no test-scoring row")
    _row_selection_index, row = select_materialization_item(test_rows)
    pixels = _path_pixels(
        row,
        helper,
        device="cuda",
        dtype=case_input["_dtype"],
    )
    captures = _capture_once(case_input, pixels)
    for spec in SPECS:
        _build_package(
            spec,
            model=case_input["module"],
            captures=captures,
            package=asset_root / spec.package_id,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        repo_root=ROOT,
        meta=ROOT / "cases/l3/health_pathology/exaone_path_pcam/full/meta.json",
        checkpoint_root=None,
        data_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
