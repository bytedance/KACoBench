#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare four Graphormer L2 packages from one reference forward."""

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

from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402


HEADS = 32

HEAD_DIM = 24


def _reshape_projection(value: torch.Tensor) -> torch.Tensor:
    # Official projection layout is [sequence,batch,hidden].
    sequence, batch, hidden = value.shape
    if hidden != HEADS * HEAD_DIM:
        raise RuntimeError("Graphormer attention geometry differs")
    return value.view(sequence, batch, HEADS, HEAD_DIM).permute(1, 2, 0, 3).contiguous()


def _fp32(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=torch.float32).contiguous()


def _ffn_weight_roles(layer: Any) -> dict[str, dict[str, torch.Tensor]]:
    # fc1/fc2 are native nn.Linear stored [out, in] -- exactly the F.linear ABI.
    return {
        "weights": {
            "in_weight": _fp32(layer.fc1.weight),
            "in_bias": _fp32(layer.fc1.bias),
            "out_weight": _fp32(layer.fc2.weight),
            "out_bias": _fp32(layer.fc2.bias),
        }
    }


def _layer_weight_roles(layer: Any) -> dict[str, dict[str, torch.Tensor]]:
    attention = layer.self_attn
    return {
        "weights": {
            "norm_weights": torch.stack(
                [
                    _fp32(layer.self_attn_layer_norm.weight),
                    _fp32(layer.final_layer_norm.weight),
                ]
            ),
            "norm_biases": torch.stack(
                [
                    _fp32(layer.self_attn_layer_norm.bias),
                    _fp32(layer.final_layer_norm.bias),
                ]
            ),
            "q_weight": _fp32(attention.q_proj.weight),
            "q_bias": _fp32(attention.q_proj.bias),
            "k_weight": _fp32(attention.k_proj.weight),
            "k_bias": _fp32(attention.k_proj.bias),
            "v_weight": _fp32(attention.v_proj.weight),
            "v_bias": _fp32(attention.v_proj.bias),
            "attn_out": _fp32(attention.out_proj.weight),
            "attn_out_bias": _fp32(attention.out_proj.bias),
            "ff_in": _fp32(layer.fc1.weight),
            "ff_in_bias": _fp32(layer.fc1.bias),
            "ff_out": _fp32(layer.fc2.weight),
            "ff_out_bias": _fp32(layer.fc2.bias),
        }
    }


SLOT = "C1"
CHECKPOINT = "microsoft/Graphormer:checkpoint_best_pcqm4mv2.pt"
REVISION = "b8ef0317f45714ab41d6089b5f8d7fc48ed45242"
WORKLOAD = "PCQM4Mv2 frozen 4096-row graph-property regression forward"
LAYERS = tuple(selected_eligible_ranks(12))
from kacobench.inputs.l2.materialized_l2 import selected_depth_roles

DEPTH_ROLES = selected_depth_roles(12)
BIAS_ROLES = selected_depth_roles(1)
LAYER_COUNT = 12
SPECS = {
    "bias": {
        "package_id": "graphormer_structural_bias_real_graph_fp32_v1_panel_v1",
        "family": "pairwise_interaction",
        "case_id": "graph_structural_attention_bias",
        "input_id": "multi_hop_edge_sequence",
        "operation": "graph_structural_attention_bias",
        "roles": BIAS_ROLES,
        "source_id": "C1:Graphormer:graph_structural_attention_bias:real_pcqm4mv2",
    },
    "core": {
        "package_id": "graphormer_bidirectional_core_fp32_v1_panel_v1",
        "family": "pairwise_interaction",
        "case_id": "bidirectional_self_attention",
        "input_id": "graph_structural_bias",
        "operation": "bidirectional_self_attention",
        "roles": DEPTH_ROLES,
        "source_id": "C1:Graphormer:bidirectional_self_attention:graph_structural_bias",
    },
    "ffn": {
        "package_id": "graphormer_c1_gelu_feed_forward_exact_fp32_v1_panel_v1",
        "family": "positionwise_channel_transform",
        "case_id": "gelu_feed_forward",
        "input_id": "exact_gelu",
        "operation": "gelu_feed_forward",
        "roles": DEPTH_ROLES,
        "source_id": "C1:Graphormer:gelu_feed_forward:exact_gelu",
    },
    "layer": {
        "package_id": "graphormer_c1_postnorm_encoder_fp32_v1_panel_v1",
        "family": "composite_blocks",
        "case_id": "postnorm_gelu_encoder_layer",
        "input_id": "graph_biased_separate_qkv",
        "operation": "postnorm_gelu_encoder_layer_separate_qkv_all_bias",
        "roles": DEPTH_ROLES,
        "source_id": "C1:Graphormer:postnorm_gelu_encoder_layer:graph_biased_separate_qkv",
    },
}


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left, right = (
        actual.detach().float().reshape(-1),
        expected.detach().float().reshape(-1),
    )
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    maximum = float((left - right).abs().max())
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": maximum,
        "pass": bool(relative_l2 <= 0.01 and cosine >= 0.999),
    }


def _capture(
    model: Any, batch: Mapping[str, torch.Tensor]
) -> tuple[torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
    graph_encoder = model.encoder.graph_encoder
    if len(graph_encoder.layers) != LAYER_COUNT:
        raise RuntimeError("final Graphormer layer count changed")
    parameter_dtypes = sorted(
        {str(value.dtype).removeprefix("torch.") for value in model.parameters()}
    )
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(
            f"final Graphormer parameter precision changed: {parameter_dtypes}"
        )
    captures: dict[int, dict[str, torch.Tensor]] = {index: {} for index in LAYERS}
    bias: dict[str, torch.Tensor] = {}
    execution_order: list[int] = []
    handles = []
    for index, layer in enumerate(graph_encoder.layers):
        handles.append(
            layer.register_forward_pre_hook(
                lambda _module, _args, layer_index=index: execution_order.append(
                    layer_index
                )
            )
        )

    def bias_out(_module, _args, output):
        bias["output"] = output.detach().clone()

    handles.append(graph_encoder.graph_attn_bias.register_forward_hook(bias_out))
    for index in LAYERS:
        layer = graph_encoder.layers[index]

        def layer_pre(_module, args, *, layer_index=index):
            captures[layer_index]["layer_input"] = args[0].detach().clone()

        def layer_out(_module, _args, output, *, layer_index=index):
            captures[layer_index]["official_layer"] = output.detach().clone()

        def attention_pre(_module, args, *, layer_index=index):
            captures[layer_index]["attn_bias"] = args[1].detach().clone()

        def attention_out(_module, _args, output, *, layer_index=index):
            captures[layer_index]["official_attention"] = output.detach().clone()

        def ffn_in(_module, args, *, layer_index=index):
            captures[layer_index]["ffn_input"] = args[0].detach().clone()

        def ffn_out(_module, _args, output, *, layer_index=index):
            captures[layer_index]["official_ffn"] = output.detach().clone()

        handles.extend(
            (
                layer.register_forward_pre_hook(layer_pre),
                layer.register_forward_hook(layer_out),
                layer.self_attn.register_forward_pre_hook(attention_pre),
                layer.self_attn.register_forward_hook(attention_out),
                layer.fc1.register_forward_pre_hook(ffn_in),
                layer.fc2.register_forward_hook(ffn_out),
            )
        )
        for projection_name in ("q_proj", "k_proj", "v_proj"):
            projection = getattr(layer.self_attn, projection_name)

            def projection_out(
                _module,
                _args,
                output,
                *,
                layer_index=index,
                name=projection_name,
            ):
                captures[layer_index][name.removesuffix("_proj")] = (
                    output.detach().clone()
                )

            handles.append(projection.register_forward_hook(projection_out))
    entered_autocast = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            output = model(dict(batch))
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast:
        raise RuntimeError(
            "final Graphormer phase unexpectedly entered with autocast enabled"
        )
    if execution_order != list(range(LAYER_COUNT)):
        raise RuntimeError(
            f"final Graphormer eligible execution order changed: {execution_order}"
        )
    if "output" not in bias or not torch.isfinite(output).all():
        raise RuntimeError(
            "final Graphormer forward capture is incomplete or non-finite"
        )
    needed = {
        "layer_input",
        "official_layer",
        "attn_bias",
        "official_attention",
        "ffn_input",
        "official_ffn",
        "q",
        "k",
        "v",
    }
    for index, values in captures.items():
        if set(values) != needed:
            raise RuntimeError(
                f"Graphormer layer {index} capture differs: {sorted(values)}"
            )
        floating = list(values.values())
        if any(value.dtype != torch.float32 for value in floating):
            raise RuntimeError(f"Graphormer layer {index} boundary precision changed")
    return bias["output"], captures


def _bias_weights(
    model: Any, batch: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    module = model.encoder.graph_encoder.graph_attn_bias
    max_hop = int(batch["edge_input"].shape[-2])
    return {
        "distance_table": module.spatial_pos_encoder.weight.T.detach(),
        "edge_table": module.edge_encoder.weight.detach(),
        "edge_distance_transform": module.edge_dis_encoder.weight.reshape(
            -1, HEADS, HEADS
        )[:max_hop].detach(),
        "graph_token_bias": module.graph_token_virtual_distance.weight[0].detach(),
    }


def _weights(
    kind: str, model: Any, batch: Mapping[str, torch.Tensor], layer: int | None
) -> dict[str, torch.Tensor] | None:
    if kind == "bias":
        return _bias_weights(model, batch)
    if kind == "core":
        return None
    assert layer is not None
    module = model.encoder.graph_encoder.layers[layer]
    roles = _ffn_weight_roles(module) if kind == "ffn" else _layer_weight_roles(module)
    return roles["weights"]


def _activations_and_expected(
    kind: str,
    *,
    batch: Mapping[str, torch.Tensor],
    bias: torch.Tensor,
    capture: Mapping[str, torch.Tensor] | None,
    model: Any,
    layer: int | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    if kind == "bias":
        return {
            "shortest_path": batch["spatial_pos"][0],
            "edge_input": batch["edge_input"][0],
        }, bias
    assert capture is not None and layer is not None
    if kind == "core":
        activations = {
            "q": _reshape_projection(capture["q"]),
            "k": _reshape_projection(capture["k"]),
            "v": _reshape_projection(capture["v"]),
            "additive_bias": bias,
        }
        return activations, capture["official_attention"]
    if kind == "ffn":
        return {"x": capture["ffn_input"]}, capture["official_ffn"]
    return {
        "x": capture["layer_input"].transpose(0, 1).contiguous(),
        "additive_bias": capture["attn_bias"],
    }, capture["official_layer"].transpose(0, 1).contiguous()


def _scalars(kind: str) -> dict[str, Any]:
    if kind == "bias":
        return {"heads": HEADS, "operation": SPECS[kind]["operation"]}
    if kind == "core":
        return {"heads": HEADS, "operation": SPECS[kind]["operation"]}
    if kind == "ffn":
        return {"activation_variant": "exact", "operation": SPECS[kind]["operation"]}
    return {"heads": HEADS, "norm_eps": 1e-5, "operation": SPECS[kind]["operation"]}


def _oracle(
    kind: str,
    tensors: Mapping[str, Any],
    expected: torch.Tensor,
    model: Any,
    layer: int | None,
) -> dict[str, Any]:
    operation = str(SPECS[kind]["operation"])
    runtime_tensors = {
        name: value.to(expected.device) if isinstance(value, torch.Tensor) else value
        for name, value in tensors.items()
    }
    if kind == "bias":
        actual = pairwise_output(
            {"operation": operation}, runtime_tensors, torch.float32
        ).unsqueeze(0)
        return _similarity(actual, expected)
    if kind == "core":
        context = pairwise_output(
            {"operation": operation}, runtime_tensors, torch.float32
        )
        merged = (
            context.transpose(1, 2)
            .reshape(context.shape[0], context.shape[2], -1)
            .transpose(0, 1)
        )
        assert layer is not None
        attention = model.encoder.graph_encoder.layers[layer].self_attn
        projected = F.linear(merged, attention.out_proj.weight, attention.out_proj.bias)
        return _similarity(projected, expected)
    if kind == "ffn":
        actual = positionwise_output(
            {"operation": operation}, runtime_tensors, torch.float32
        )
    else:
        actual = structural_output(
            {"operation": operation}, runtime_tensors, torch.float32
        )
    return _similarity(actual, expected)


def _refresh_package(
    package: Path,
    *,
    kind: str,
    model: Any,
    batch: Mapping[str, torch.Tensor],
    bias: torch.Tensor,
    captures: Mapping[int, Mapping[str, torch.Tensor]],
) -> None:
    spec = SPECS[kind]
    roles = tuple(spec["roles"])
    layers = (None,) if kind == "bias" else LAYERS
    weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if kind != "core" else None
    )
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    for role, layer in zip(roles, layers, strict=True):
        weights = _weights(kind, model, batch, layer)
        scalars = _scalars(kind)
        activation, expected = _activations_and_expected(
            kind,
            batch=batch,
            bias=bias,
            capture=None if layer is None else captures[layer],
            model=model,
            layer=layer,
        )
        activations_by_depth[role] = {
            name: value.detach().cpu().contiguous()
            for name, value in activation.items()
        }
        if weights_by_depth is not None:
            assert weights is not None
            weights_by_depth[role] = {
                name: value.detach().cpu().contiguous()
                for name, value in weights.items()
            }
        case_input: dict[str, Any] = {**activation, **scalars}
        if weights is not None:
            case_input.update(weights)
        parity = _oracle(kind, case_input, expected, model, layer)
        if not parity["pass"]:
            raise RuntimeError(f"C1 {kind}/{role} final-source parity failed: {parity}")

    precision_contexts: dict[str, Any] = {}
    for role in roles:
        precision_roles: dict[str, Mapping[str, torch.Tensor]] = {
            "activations": activations_by_depth[role],
        }
        if weights_by_depth is not None:
            precision_roles["weights"] = weights_by_depth[role]
        precision = build_phase_precision_context(
            precision_roles,
            slot=SLOT,
            checkpoint=CHECKPOINT,
            revision=REVISION,
            workload=WORKLOAD,
            phase="graph_property_regression_forward",
            autocast_enabled=False,
            autocast_device_type="cuda",
            autocast_dtype=None,
        )
        precision["activation_directions"] = {
            "boundary_inputs": {
                "tensor_dtypes": {
                    name: str(value.dtype).removeprefix("torch.")
                    for name, value in activations_by_depth[role].items()
                },
            },
        }
        precision_contexts[role] = precision
    write_package(
        package,
        package_id=str(spec["package_id"]),
        source_id=str(spec["source_id"]),
        family=str(spec["family"]),
        case_id=str(spec["case_id"]),
        input_id=str(spec["input_id"]),
        operation=str(spec["operation"]),
        semantic_scalars=_scalars(kind),
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def conform(
    *,
    meta: Path,
    data_root: Path,
    checkpoint_cache: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("C1 L2 panel capture requires CUDA")
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    from kacobench.evaluation.l3.graph_property_formal import (
        build_graph_property_case_input,
        graph_batch,
        load_graph_property_examples,
    )

    meta_value = json.loads(meta.read_text(encoding="utf-8"))
    case_input = build_graph_property_case_input(
        meta_value,
        data_root,
        device="cuda",
        allow_download=False,
    )
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    examples = load_graph_property_examples(
        meta_value, max_examples=2, allow_download=False
    )
    rows = examples["pcqm4mv2_valid_hash_panel_4096"]
    _row_selection_index, row = select_materialization_item(rows)
    batch = graph_batch([row], device="cuda")
    model = case_input["module"]
    bias, captures = _capture(model, batch)
    for kind, spec in SPECS.items():
        _refresh_package(
            asset_root / str(spec["package_id"]),
            kind=kind,
            model=model,
            batch=batch,
            bias=bias,
            captures=captures,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        meta=ROOT / "cases/l3/chemistry_materials/graphormer_pcqm4mv2/full/meta.json",
        data_root=None,
        checkpoint_cache=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
