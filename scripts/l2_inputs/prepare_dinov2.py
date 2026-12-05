#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare four DINOv2 L2 packages from one reference forward.

Model loading, preprocessing and execution use the L3 implementation. Hooks
capture the four boundaries at layers 0/20/39 for grading or layer 1 for public
self-check, then write tensor packages after numerical parity checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_manifest import (  # noqa: E402
    load_capture_template,
    write_package,
)
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    run_capture_cli,
    similarity as _similarity,
)

EXPECTED_LAYERS = 40
SELECTED_LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))

DEPTH_ROLES = selected_depth_roles(EXPECTED_LAYERS)
HEADS = 24


@dataclass(frozen=True)
class PanelSpec:
    package_id: str
    case_id: str
    input_id: str
    output_key: str
    tensor_builder: Callable[[Any, Mapping[str, torch.Tensor]], dict[str, Any]]
    operator: Callable[[Mapping[str, Any]], torch.Tensor]


def _layer_scale_parameter(module: Any) -> torch.Tensor:
    parameters = list(module.named_parameters(recurse=False))
    if len(parameters) != 1:
        raise RuntimeError(
            f"DINOv2 LayerScale parameter set changed: {[name for name, _ in parameters]}"
        )
    return parameters[0][1]


def _weight_roles(layer: Any) -> dict[str, dict[str, torch.Tensor]]:
    attention = layer.attention
    self_attention = attention.attention
    qkv_weight = torch.cat(
        [
            self_attention.query.weight,
            self_attention.key.weight,
            self_attention.value.weight,
        ],
        dim=0,
    )
    qkv_bias = torch.cat(
        [
            self_attention.query.bias,
            self_attention.key.bias,
            self_attention.value.bias,
        ],
        dim=0,
    )
    scale1 = _layer_scale_parameter(layer.layer_scale1)
    scale2 = _layer_scale_parameter(layer.layer_scale2)
    return {
        "attention": {
            "norm_weight": layer.norm1.weight,
            "norm_bias": layer.norm1.bias,
            "qkv_weight": qkv_weight,
            "qkv_bias": qkv_bias,
            "out_weight": attention.output.dense.weight,
            "out_bias": attention.output.dense.bias,
            "branch_scale": scale1,
        },
        "block": {
            "norm_weights": torch.stack([layer.norm1.weight, layer.norm2.weight]),
            "norm_biases": torch.stack([layer.norm1.bias, layer.norm2.bias]),
            "qkv_weight": qkv_weight,
            "qkv_bias": qkv_bias,
            "attn_out": attention.output.dense.weight,
            "attn_out_bias": attention.output.dense.bias,
            "ff_in": layer.mlp.weights_in.weight,
            "ff_in_bias": layer.mlp.weights_in.bias,
            "ff_out": layer.mlp.weights_out.weight,
            "ff_out_bias": layer.mlp.weights_out.bias,
            "branch_scales": torch.stack([scale1, scale2]),
        },
        "ffn": {
            "fused_weight": layer.mlp.weights_in.weight,
            "fused_bias": layer.mlp.weights_in.bias,
            "out_weight": layer.mlp.weights_out.weight,
            "out_bias": layer.mlp.weights_out.bias,
        },
    }


def _core_tensors(
    _layer: Any,
    capture: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    sequence = int(capture["q"].shape[-2])
    return {
        "q": capture["q"],
        "k": capture["k"],
        "v": capture["v"],
        "additive_bias": torch.zeros(
            1,
            1,
            sequence,
            sequence,
            dtype=capture["q"].dtype,
            device=capture["q"].device,
        ),
    }


def _attention_module_tensors(
    layer: Any,
    capture: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    sequence = int(capture["q"].shape[-2])
    return {
        **_weight_roles(layer)["attention"],
        "hidden": capture["x"],
        "additive_bias": torch.zeros(
            1,
            1,
            sequence,
            sequence,
            dtype=capture["q"].dtype,
            device=capture["q"].device,
        ),
    }


def _block_tensors(
    layer: Any,
    capture: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    return {**_weight_roles(layer)["block"], "x": capture["x"]}


def _ffn_tensors(
    layer: Any,
    capture: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    return {**_weight_roles(layer)["ffn"], "x": capture["ffn_x"]}


def _pairwise(meta: Mapping[str, Any]) -> torch.Tensor:
    return pairwise_output(
        {"operation": str(meta["operation"])}, dict(meta), torch.float32
    )


def _positionwise(meta: Mapping[str, Any]) -> torch.Tensor:
    return positionwise_output(
        {"operation": str(meta["operation"])},
        dict(meta),
        torch.float32,
    )


def _structural(meta: Mapping[str, Any]) -> torch.Tensor:
    return structural_output(
        {"operation": str(meta["operation"])}, dict(meta), torch.float32
    )


SPECS = (
    PanelSpec(
        "dinov2_v4_bidirectional_self_attention_plain_encode_fp32_v1_panel_v1",
        "bidirectional_self_attention",
        "plain_encode",
        "official_context",
        _core_tensors,
        _pairwise,
    ),
    PanelSpec(
        "dinov2_v4_prenorm_bidirectional_mha_layerscale_vision_encoder_hidden_fp32_v1_panel_v1",
        "prenorm_bidirectional_mha_layerscale",
        "vision_encoder_hidden",
        "official_scaled_attention",
        _attention_module_tensors,
        _pairwise,
    ),
    PanelSpec(
        "dinov2_v4_layerscale_swiglu_encoder_block_vision_sequence_fp32_v1_panel_v1",
        "layerscale_swiglu_encoder_block",
        "vision_sequence",
        "official_block",
        _block_tensors,
        _structural,
    ),
    PanelSpec(
        "dinov2_v4_swiglu_feed_forward_fused_biased_fp32_v1_panel_v1",
        "swiglu_feed_forward",
        "fused_biased",
        "official_ffn",
        _ffn_tensors,
        _positionwise,
    ),
)


def _capture_once(
    case_input: Mapping[str, Any],
    pixel_values: torch.Tensor,
) -> dict[int, dict[str, torch.Tensor]]:
    """Attach every V4 boundary hook and call the final L3 reference once."""
    from kacobench.evaluation.l3.frozen_image_knn_formal import (
        frozen_image_knn_baseline,
    )

    model = case_input["module"]
    layers = model.encoder.layer
    if len(layers) != EXPECTED_LAYERS:
        raise RuntimeError(f"final DINOv2 eligible layer count changed: {len(layers)}")
    parameter_dtypes = sorted(
        {str(value.dtype).removeprefix("torch.") for value in model.parameters()}
    )
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(
            f"final DINOv2 parameter precision changed: {parameter_dtypes}"
        )

    captures = {index: {} for index in SELECTED_LAYERS}
    execution_order: list[int] = []
    handles = []
    for layer_index, layer in enumerate(layers):
        handles.append(
            layer.register_forward_pre_hook(
                lambda _module, _args, index=layer_index: execution_order.append(index)
            )
        )
    for layer_index in SELECTED_LAYERS:
        layer = layers[layer_index]
        self_attention = layer.attention.attention

        def layer_pre(_module, args, *, index=layer_index):
            captures[index]["x"] = args[0].detach().clone()

        def projection_out(_module, _args, output, *, index=layer_index, name="q"):
            batch, sequence, hidden = output.shape
            captures[index][name] = (
                output.view(batch, sequence, HEADS, hidden // HEADS)
                .transpose(1, 2)
                .detach()
                .clone()
            )

        def self_out(_module, _args, output, *, index=layer_index):
            context = output[0] if isinstance(output, tuple) else output
            batch, sequence, hidden = context.shape
            captures[index]["official_context"] = (
                context.view(batch, sequence, HEADS, hidden // HEADS)
                .transpose(1, 2)
                .detach()
                .clone()
            )

        def scaled_attention_out(_module, _args, output, *, index=layer_index):
            captures[index]["official_scaled_attention"] = output.detach().clone()

        def norm2_out(_module, _args, output, *, index=layer_index):
            captures[index]["ffn_x"] = output.detach().clone()

        def ffn_out(_module, _args, output, *, index=layer_index):
            captures[index]["official_ffn"] = output.detach().clone()

        def layer_out(_module, _args, output, *, index=layer_index):
            value = output[0] if isinstance(output, tuple) else output
            captures[index]["official_block"] = value.detach().clone()

        handles.append(layer.register_forward_pre_hook(layer_pre))
        for name, projection in (
            ("q", self_attention.query),
            ("k", self_attention.key),
            ("v", self_attention.value),
        ):
            handles.append(
                projection.register_forward_hook(
                    lambda module, args, output, index=layer_index, key=name: (
                        projection_out(module, args, output, index=index, name=key)
                    )
                )
            )
        handles.extend(
            (
                self_attention.register_forward_hook(self_out),
                layer.layer_scale1.register_forward_hook(scaled_attention_out),
                layer.norm2.register_forward_hook(norm2_out),
                layer.mlp.register_forward_hook(ffn_out),
                layer.register_forward_hook(layer_out),
            )
        )

    actual = dict(case_input)
    actual["pixel_values"] = pixel_values
    entered_autocast = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            embedding = frozen_image_knn_baseline(actual)
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast:
        raise RuntimeError(
            "final DINOv2 execution unexpectedly entered with autocast enabled"
        )
    if execution_order != list(range(EXPECTED_LAYERS)):
        raise RuntimeError(
            f"final DINOv2 layer execution order changed: {execution_order}"
        )
    if not bool(torch.isfinite(embedding).all()):
        raise RuntimeError("final DINOv2 reference returned non-finite embedding")
    required = {
        "x",
        "q",
        "k",
        "v",
        "official_context",
        "official_scaled_attention",
        "ffn_x",
        "official_ffn",
        "official_block",
    }
    for index, captured in captures.items():
        if set(captured) != required:
            raise RuntimeError(
                f"V4 layer {index} joint capture incomplete: {sorted(captured)}"
            )
        if any(value.dtype != torch.float32 for value in captured.values()):
            raise RuntimeError(f"V4 layer {index} boundary precision is not FP32")
    return captures


def _semantic_scalars(spec: PanelSpec) -> dict[str, Any]:
    if spec.case_id == "bidirectional_self_attention":
        return {"operation": spec.case_id}
    if spec.case_id == "prenorm_bidirectional_mha_layerscale":
        return {"heads": HEADS, "norm_eps": 1e-6, "operation": spec.case_id}
    if spec.case_id == "layerscale_swiglu_encoder_block":
        return {"heads": HEADS, "norm_eps": 1e-6, "operation": spec.case_id}
    return {"operation": "swiglu_feed_forward_fused_biased"}


def _split_roles(spec: PanelSpec, values: Mapping[str, Any]):
    activation_names = {
        "bidirectional_self_attention": {"q", "k", "v", "additive_bias"},
        "prenorm_bidirectional_mha_layerscale": {"hidden", "additive_bias"},
        "layerscale_swiglu_encoder_block": {"x"},
        "swiglu_feed_forward": {"x"},
    }[spec.case_id]
    activations = {
        name: value.detach().cpu().contiguous()
        for name, value in values.items()
        if name in activation_names
    }
    weights = {
        name: value.detach().cpu().contiguous()
        for name, value in values.items()
        if name not in activation_names
    }
    return (weights or None), activations


def _build_direct_package(
    package: Path,
    *,
    repo_root: Path,
    spec: PanelSpec,
    model: Any,
    captures: Mapping[int, Mapping[str, torch.Tensor]],
) -> None:
    template = load_capture_template(repo_root, spec.package_id)
    weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    scalars = _semantic_scalars(spec)
    for role, layer_index in zip(DEPTH_ROLES, SELECTED_LAYERS, strict=True):
        captured = captures[layer_index]
        combined = spec.tensor_builder(model.encoder.layer[layer_index], captured)
        weights, activations = _split_roles(spec, combined)
        activations_by_depth[role] = activations
        if weights is None:
            weights_by_depth = None
        else:
            assert weights_by_depth is not None
            weights_by_depth[role] = weights
        runtime = {**combined, **scalars}
        # Hooked values are inference tensors from the one official L3
        # forward.  Validate them under the same inference-only execution
        # contract so autograd does not attempt to save those tensors.
        with torch.inference_mode():
            predicted = spec.operator(
                {
                    name: value.to("cuda") if isinstance(value, torch.Tensor) else value
                    for name, value in runtime.items()
                }
            )
        parity = _similarity(predicted, captured[spec.output_key])
        if not parity["pass"]:
            raise RuntimeError(
                f"V4 {spec.case_id}/{role} official parity failed: {parity}"
            )
    write_package(
        package,
        package_id=spec.package_id,
        source_id=template["source_id"],
        family=template["family"],
        case_id=spec.case_id,
        input_id=spec.input_id,
        operation=str(scalars["operation"]),
        semantic_scalars=scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts={
            role: template["precision_context"] for role in DEPTH_ROLES
        },
    )


def conform(
    *,
    repo_root: Path,
    meta: Path,
    checkpoint_cache: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("V4 L2 panel capture requires CUDA")
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)

    from kacobench.evaluation.checkpoint import ModelRecipe
    from kacobench.evaluation.l3.frozen_image_knn_formal import (
        TASK,
        _pixel_values,
        build_frozen_image_knn_case_input,
        load_frozen_image_knn_examples,
        load_frozen_image_knn_helper,
    )

    meta_record = json.loads(meta.read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(dict(meta_record["model_recipe"]))
    case_input = build_frozen_image_knn_case_input(
        meta_record,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    helper = load_frozen_image_knn_helper(recipe, allow_download=False)
    by_task = load_frozen_image_knn_examples(
        meta_record, max_examples=None, allow_download=False
    )
    examples = by_task.get(TASK)
    if not isinstance(examples, list) or not examples:
        raise RuntimeError("final V4 loader returned no frozen CIFAR-100 examples")
    bank_rows = [row for row in examples if row.get("role") == "bank"]
    if not bank_rows:
        raise RuntimeError("final V4 loader returned no reference-bank row")
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    _row_index, row = select_materialization_item(bank_rows)
    pixel_values = _pixel_values(row, helper, device="cuda")
    captures = _capture_once(case_input, pixel_values)
    for spec in SPECS:
        _build_direct_package(
            asset_root / spec.package_id,
            repo_root=repo_root,
            spec=spec,
            model=case_input["module"],
            captures=captures,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        repo_root=ROOT,
        meta=ROOT / "cases/l3/vision/dinov2_cifar100_knn/full/meta.json",
        checkpoint_cache=None,
        data_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
