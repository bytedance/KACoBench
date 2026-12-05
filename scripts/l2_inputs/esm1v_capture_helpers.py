# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Group specs and package writer for the current ESM-1v B2 materializer."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402


CHECKPOINT_ID = "esm1v_t33_650M_UR90S_1"
REVISION = "0b59d87ebef95948c735b1f7aad463dc6dfa991b"
EXPECTED_LAYERS = 33
HEADS = 20
NORM_EPS = 1e-5
INPUT_ID = "separate_qkv_all_bias"
SLOT = "B2"
PHASE = "masked_marginal_forward"
WORKLOAD = "ProteinGym 12-assay masked-marginal wild-type forward"
SELECTED_LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))
DEPTH_ROLES = selected_depth_roles(EXPECTED_LAYERS)


@dataclass(frozen=True)
class _GroupSpec:
    """Static description of one of the two frozen ESM-1v B2 panel groups."""

    encoder: bool
    case_id: str
    family: str
    operation: str
    source_id: str
    package_id: str
    input_name: str
    capture_key: str
    operator: Callable[[dict[str, Any], dict[str, Any], torch.dtype], torch.Tensor]

    def semantic_scalars(self) -> dict[str, Any]:
        return {"heads": HEADS, "norm_eps": NORM_EPS, "operation": self.operation}


GROUPS: tuple[_GroupSpec, ...] = (
    _GroupSpec(
        encoder=False,
        case_id="prenorm_bidirectional_mha",
        family="pairwise_interaction",
        operation="prenorm_bidirectional_mha_separate_qkv_all_bias",
        source_id=f"B2:{CHECKPOINT_ID}:prenorm_bidirectional_mha:{INPUT_ID}",
        package_id="esm1v_b2_prenorm_bidirectional_mha_separate_qkv_all_bias_panel_v1",
        input_name="hidden",
        capture_key="attention",
        operator=pairwise_output,
    ),
    _GroupSpec(
        encoder=True,
        case_id="prenorm_gelu_encoder_layer",
        family="composite_blocks",
        operation="prenorm_gelu_encoder_layer_separate_qkv_all_bias",
        source_id=f"B2:{CHECKPOINT_ID}:prenorm_gelu_encoder_layer:{INPUT_ID}",
        package_id="esm1v_b2_prenorm_gelu_encoder_layer_separate_qkv_all_bias_panel_v1",
        input_name="x",
        capture_key="layer",
        operator=structural_output,
    ),
)


def _weights(layer: Any, *, encoder: bool) -> dict[str, torch.Tensor]:
    attention = layer.self_attn
    if not encoder:
        return {
            "norm_weight": layer.self_attn_layer_norm.weight,
            "norm_bias": layer.self_attn_layer_norm.bias,
            "q_weight": attention.q_proj.weight,
            "q_bias": attention.q_proj.bias,
            "k_weight": attention.k_proj.weight,
            "k_bias": attention.k_proj.bias,
            "v_weight": attention.v_proj.weight,
            "v_bias": attention.v_proj.bias,
            "out_weight": attention.out_proj.weight,
            "out_bias": attention.out_proj.bias,
        }
    return {
        "norm_weights": torch.stack(
            (layer.self_attn_layer_norm.weight, layer.final_layer_norm.weight)
        ),
        "norm_biases": torch.stack(
            (layer.self_attn_layer_norm.bias, layer.final_layer_norm.bias)
        ),
        "q_weight": attention.q_proj.weight,
        "q_bias": attention.q_proj.bias,
        "k_weight": attention.k_proj.weight,
        "k_bias": attention.k_proj.bias,
        "v_weight": attention.v_proj.weight,
        "v_bias": attention.v_proj.bias,
        "attn_out": attention.out_proj.weight,
        "attn_out_bias": attention.out_proj.bias,
        "ff_in": layer.fc1.weight,
        "ff_in_bias": layer.fc1.bias,
        "ff_out": layer.fc2.weight,
        "ff_out_bias": layer.fc2.bias,
    }


def _parity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left, right = actual.float().reshape(-1), expected.float().reshape(-1)
    rel = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
    return {
        "relative_l2": rel,
        "cosine": cos,
        "pass": bool(rel <= 0.02 and cos >= 0.999),
    }


def _predict(
    spec: _GroupSpec,
    weights: Mapping[str, torch.Tensor],
    activation: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    ci: dict[str, Any] = {name: value for name, value in weights.items()}
    ci.update({name: value for name, value in activation.items()})
    ci.update({"heads": HEADS, "norm_eps": NORM_EPS, "operation": spec.operation})
    with torch.no_grad():
        return spec.operator({"operation": spec.operation}, ci, torch.float32)


def build_group_package(
    spec: _GroupSpec,
    *,
    model: Any,
    capture: Mapping[int, Mapping[str, torch.Tensor]],
    asset_root: Path,
) -> None:
    """Parity-check the captured depths and write one package."""
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    precision_contexts: dict[str, dict[str, Any]] = {}
    for role, layer_index in zip(DEPTH_ROLES, SELECTED_LAYERS, strict=True):
        layer = model.layers[layer_index]
        weights = {
            name: value.detach().to("cpu", torch.float32).contiguous()
            for name, value in _weights(layer, encoder=spec.encoder).items()
        }
        recorded = capture[layer_index]
        hidden = recorded["hidden"].detach().to("cpu", torch.float32).contiguous()
        additive_bias = torch.zeros(
            1,
            HEADS,
            hidden.shape[1],
            hidden.shape[1],
            dtype=torch.float32,
        )
        activation = {spec.input_name: hidden, "additive_bias": additive_bias}
        expected = (
            recorded[spec.capture_key].detach().to("cpu", torch.float32).contiguous()
        )

        predicted = _predict(spec, weights, activation)
        parity = _parity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"ESM B2 {spec.case_id} depth {role} (layer {layer_index}) parity failed: {parity}"
            )
        precision = build_phase_precision_context(
            {"weights": weights, "activations": activation},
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
        precision["activation_directions"] = {
            "boundary_inputs": {
                "tensor_dtypes": {
                    name: str(value.dtype).removeprefix("torch.")
                    for name, value in sorted(activation.items())
                },
            },
        }
        weights_by_depth[role] = weights
        activations_by_depth[role] = activation
        precision_contexts[role] = precision

    write_package(
        asset_root / spec.package_id,
        package_id=spec.package_id,
        source_id=spec.source_id,
        family=spec.family,
        case_id=spec.case_id,
        input_id=INPUT_ID,
        operation=spec.operation,
        semantic_scalars=spec.semantic_scalars(),
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )
