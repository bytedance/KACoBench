#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare three ProtGPT2 L2 packages from a teacher-forced forward.

Use a paired Swiss-Prot prefix/continuation row and eligible layers 0/18/35.
Capture the GELU feed-forward branch, prepared-Q/K/V attention core and
checkpoint-native packed-QKV projected attention branch. Each package retains
shallow/middle/deep inputs from the same forward pass. Execution requires CUDA.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.inputs.l2.formal_input_panel import DEPTH_ROLES  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_eligible_ranks,
)
from kacobench.evaluation.l2.operator_bindings import L1L2_ORACLES  # noqa: E402
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    fp32_replay_similarity as _similarity,
    run_capture_cli,
)
from scripts.l2_inputs.protgpt2_capture_helpers import (  # noqa: E402
    CHECKPOINT_ID,
    EXPECTED_CONFIG,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    REVISION,
    load_model,
    load_tokenizer,
    select_teacher_forced_capture_row,
)


SLOT = "B3"
CAPTURE_DTYPE = torch.float32
FINAL_PHASE = "teacher_forced_forward"
FINAL_WORKLOAD = "Swiss-Prot 2026_02 continuation teacher-forced perplexity forward"
ELIGIBLE_LAYER_COUNT = EXPECTED_CONFIG["n_layer"]  # 36
HEADS = EXPECTED_CONFIG["n_head"]  # 20
HEAD_DIM = HIDDEN_SIZE // HEADS  # 64
NORM_EPS = float(EXPECTED_CONFIG["layer_norm_epsilon"])
ATTENTION_SCALE = HEAD_DIM**-0.5

# Native GPT-2 ``Conv1D`` stores ``[in, out]`` and computes ``x @ W + b``.  The
# frozen FFN runner ABI is ``F.linear`` ``[out, in]``; the packed projected-MHA
# runner instead consumes the native Conv1D ``[in, out]`` tensors directly.


def _fp32(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=CAPTURE_DTYPE).contiguous()


def _to_linear_weight(
    conv_weight: torch.Tensor, *, in_features: int, out_features: int
) -> torch.Tensor:
    """Transpose a native Conv1D [in,out] weight to the F.linear [out,in] ABI."""
    if tuple(conv_weight.shape) != (in_features, out_features):
        raise ValueError(
            f"native Conv1D weight layout changed: expected [{in_features},{out_features}], "
            f"got {tuple(conv_weight.shape)}"
        )
    linear_weight = conv_weight.t().contiguous()
    if tuple(linear_weight.shape) != (out_features, in_features):
        raise RuntimeError(
            "transposed Conv1D weight is not the expected F.linear layout"
        )
    return linear_weight


# --------------------------------------------------------------------------- #
# Per-binding static description                                               #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _BindingSpec:
    """One of the three frozen B3 variant x source panel bindings."""

    case_id: str
    input_id: str
    family: str
    operation: str
    source_id: str
    package_id: str
    semantic_scalars: Mapping[str, Any]
    weight_builder: Callable[[Any, int], dict[str, torch.Tensor]] | None
    activation_builder: Callable[[Mapping[str, torch.Tensor]], dict[str, torch.Tensor]]
    expected_builder: Callable[[Mapping[str, torch.Tensor]], torch.Tensor]
    operator: Callable[[dict[str, Any], dict[str, Any], torch.dtype], torch.Tensor]


# ---- gelu_feed_forward / gelu_new (GPT2MLP branch) ------------------------ #
GELU_CASE = "gelu_feed_forward"
GELU_INPUT = "gelu_new"
GELU_OPERATION = "gelu_feed_forward"
GELU_ACTIVATION = "gelu_new"
GELU_SOURCE_ID = f"{SLOT}:nferruz-ProtGPT2:{GELU_CASE}:{GELU_INPUT}"
GELU_PACKAGE_ID = "protgpt2_b3_gelu_feed_forward_gelu_new_fp32_panel_v1"


def _gelu_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    mlp = model.transformer.h[layer_index].mlp
    in_weight = _to_linear_weight(
        mlp.c_fc.weight, in_features=HIDDEN_SIZE, out_features=INTERMEDIATE_SIZE
    )
    out_weight = _to_linear_weight(
        mlp.c_proj.weight, in_features=INTERMEDIATE_SIZE, out_features=HIDDEN_SIZE
    )
    return {
        "in_weight": _fp32(in_weight),
        "in_bias": _fp32(mlp.c_fc.bias),
        "out_weight": _fp32(out_weight),
        "out_bias": _fp32(mlp.c_proj.bias),
    }


# ---- multi_head_prefill / causal_sequence (prepared Q/K/V core) ----------- #
CORE_CASE = "multi_head_prefill"
CORE_INPUT = "causal_sequence"
CORE_OPERATION = "full_self_attention"
CORE_SOURCE_ID = f"{SLOT}:nferruz-ProtGPT2:{CORE_CASE}"
CORE_PACKAGE_ID = "protgpt2_b3_multi_head_prefill_fp32_panel_v1"
CORE_SCALARS = {
    "heads": HEADS,
    "kv_heads": HEADS,
    "window_size": 0,
    "kv_append_len": 0,
    "operation": CORE_OPERATION,
    "training_forward": False,
    "dropout_p": 0.0,
    "dropout_seed": 0,
}


# ---- projected_mha_prefill / packed_qkv_causal_sequence (packed branch) --- #
MHA_CASE = "projected_mha_prefill"
MHA_INPUT = "packed_qkv_causal_sequence"
MHA_OPERATION = "packed_qkv_projected_mha_prefill"
MHA_SOURCE_ID = f"{SLOT}:nferruz-ProtGPT2:{MHA_CASE}:packed_qkv"
MHA_PACKAGE_ID = "protgpt2_b3_projected_mha_prefill_packed_qkv_fp32_panel_v1"
MHA_SCALARS = {
    "heads": HEADS,
    "attention_scale": ATTENTION_SCALE,
    "norm_eps": NORM_EPS,
    "operation": MHA_OPERATION,
}


def _mha_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    block = model.transformer.h[layer_index]
    attention = block.attn
    if tuple(attention.c_attn.weight.shape) != (HIDDEN_SIZE, 3 * HIDDEN_SIZE):
        raise ValueError("ProtGPT2 native packed c_attn layout changed")
    if tuple(attention.c_proj.weight.shape) != (HIDDEN_SIZE, HIDDEN_SIZE):
        raise ValueError("ProtGPT2 c_proj Conv1D layout changed")
    return {
        "norm_weight": _fp32(block.ln_1.weight),
        "norm_bias": _fp32(block.ln_1.bias),
        "packed_qkv_weight": _fp32(attention.c_attn.weight),
        "packed_qkv_bias": _fp32(attention.c_attn.bias),
        "out_weight": _fp32(attention.c_proj.weight),
        "out_bias": _fp32(attention.c_proj.bias),
    }


def _gelu_activation(captured: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {"x": _fp32(captured["ffn_input"])}


def _core_activation(captured: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "q": _fp32(captured["q"]),
        "k": _fp32(captured["k"]),
        "v": _fp32(captured["v"]),
    }


def _mha_activation(captured: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {"hidden": _fp32(captured["block_hidden"])}


def _gelu_expected(captured: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return _fp32(captured["ffn_output"])


def _core_expected(captured: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return _fp32(captured["attention_context"])


def _mha_expected(captured: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return _fp32(captured["attention_branch"])


BINDINGS: tuple[_BindingSpec, ...] = (
    _BindingSpec(
        case_id=GELU_CASE,
        input_id=GELU_INPUT,
        family="positionwise_channel_transform",
        operation=GELU_OPERATION,
        source_id=GELU_SOURCE_ID,
        package_id=GELU_PACKAGE_ID,
        semantic_scalars={
            "activation_variant": GELU_ACTIVATION,
            "operation": GELU_OPERATION,
        },
        weight_builder=_gelu_weights,
        activation_builder=_gelu_activation,
        expected_builder=_gelu_expected,
        operator=positionwise_output,
    ),
    _BindingSpec(
        case_id=CORE_CASE,
        input_id=CORE_INPUT,
        family="pairwise_interaction",
        operation=CORE_OPERATION,
        source_id=CORE_SOURCE_ID,
        package_id=CORE_PACKAGE_ID,
        semantic_scalars=CORE_SCALARS,
        weight_builder=None,  # prepared Q/K/V core is parameter-free at this boundary
        activation_builder=_core_activation,
        expected_builder=_core_expected,
        operator=L1L2_ORACLES["attention_kv_reference"],
    ),
    _BindingSpec(
        case_id=MHA_CASE,
        input_id=MHA_INPUT,
        family="pairwise_interaction",
        operation=MHA_OPERATION,
        source_id=MHA_SOURCE_ID,
        package_id=MHA_PACKAGE_ID,
        semantic_scalars=MHA_SCALARS,
        weight_builder=_mha_weights,
        activation_builder=_mha_activation,
        expected_builder=_mha_expected,
        operator=pairwise_output,
    ),
)


def selected_layers() -> list[int]:
    """The active grader or self-check selection within eligible layers."""
    return selected_eligible_ranks(ELIGIBLE_LAYER_COUNT)


# --------------------------------------------------------------------------- #
# Joint single-forward capture                                                #
# --------------------------------------------------------------------------- #
def _capture_joint(
    model: Any,
    token_ids: list[int],
) -> dict[int, dict[str, torch.Tensor]]:
    """One FP32 forward; jointly hook every boundary the three bindings need.

    Per selected layer we record, from the same trajectory:
      * ``block_hidden``       block residual-stream input (packed-MHA input)
      * ``q``/``k``/``v``      prepared per-head Q/K/V (attention-core input)
      * ``attention_context``  causal attention context before c_proj (core output)
      * ``attention_branch``   biased c_proj output before residual (packed-MHA output)
      * ``ffn_input``          post-ln_2 GPT2MLP input (FFN input)
      * ``ffn_output``         GPT2MLP branch update before residual (FFN output)
    """
    layers = selected_layers()
    captures: dict[int, dict[str, torch.Tensor]] = {layer: {} for layer in layers}
    handles = []
    execution_order: dict[str, list[int]] = {"attn": [], "mlp": []}
    for layer_index, block in enumerate(model.transformer.h):

        def attn_execution_pre(_module, _args, _kwargs, *, index=layer_index):
            execution_order["attn"].append(index)

        def mlp_execution_pre(_module, _args, _kwargs, *, index=layer_index):
            execution_order["mlp"].append(index)

        handles.append(
            block.attn.register_forward_pre_hook(attn_execution_pre, with_kwargs=True)
        )
        handles.append(
            block.mlp.register_forward_pre_hook(mlp_execution_pre, with_kwargs=True)
        )
    for layer_index in layers:
        block = model.transformer.h[layer_index]
        attention = block.attn
        mlp = block.mlp

        def block_pre(_module, args, kwargs, *, index=layer_index):
            hidden = kwargs.get("hidden_states") if kwargs else None
            if hidden is None:
                hidden = args[0]
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"layer {index}: GPT2Block input was not captured")
            captures[index]["block_hidden"] = hidden.detach().clone()

        def block_out(_module, _args, _kwargs, output, *, index=layer_index):
            branch = output[0] if isinstance(output, tuple) else output
            captures[index]["attention_branch"] = branch.detach().clone()

        def packed_hook(_module, _args, _kwargs, output, *, index=layer_index):
            q, k, v = output.split(HIDDEN_SIZE, dim=-1)
            shape = (q.shape[0], q.shape[1], HEADS, HEAD_DIM)
            captures[index]["q"] = q.view(shape).transpose(1, 2).detach().clone()
            captures[index]["k"] = k.view(shape).transpose(1, 2).detach().clone()
            captures[index]["v"] = v.view(shape).transpose(1, 2).detach().clone()

        def context_pre(_module, args, kwargs, *, index=layer_index):
            merged = args[0] if args else kwargs.get("x")
            if not isinstance(merged, torch.Tensor):
                raise RuntimeError(f"layer {index}: c_proj input was not captured")
            shape = (merged.shape[0], merged.shape[1], HEADS, HEAD_DIM)
            captures[index]["attention_context"] = (
                merged.view(shape).transpose(1, 2).detach().clone()
            )

        def mlp_pre(_module, args, kwargs, *, index=layer_index):
            hidden = args[0] if args else kwargs.get("hidden_states")
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"layer {index}: GPT2MLP input was not captured")
            captures[index]["ffn_input"] = hidden.detach().clone()

        def mlp_out(_module, _args, _kwargs, output, *, index=layer_index):
            branch = output[0] if isinstance(output, tuple) else output
            captures[index]["ffn_output"] = branch.detach().clone()

        handles.append(block.register_forward_pre_hook(block_pre, with_kwargs=True))
        handles.append(block.attn.register_forward_hook(block_out, with_kwargs=True))
        handles.append(
            attention.c_attn.register_forward_hook(packed_hook, with_kwargs=True)
        )
        handles.append(
            attention.c_proj.register_forward_pre_hook(context_pre, with_kwargs=True)
        )
        handles.append(mlp.register_forward_pre_hook(mlp_pre, with_kwargs=True))
        handles.append(mlp.register_forward_hook(mlp_out, with_kwargs=True))

    input_ids = torch.tensor([token_ids], device="cuda", dtype=torch.long)
    try:
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    if not torch.isfinite(output.logits).all():
        raise RuntimeError("ProtGPT2 B3 workload forward produced non-finite logits")
    required = {
        "block_hidden",
        "attention_branch",
        "q",
        "k",
        "v",
        "attention_context",
        "ffn_input",
        "ffn_output",
    }
    for layer, values in captures.items():
        if set(values) != required:
            raise RuntimeError(f"layer {layer}: incomplete joint B3 capture")
    for suffix, order in execution_order.items():
        if order != list(range(ELIGIBLE_LAYER_COUNT)):
            raise RuntimeError(f"ProtGPT2 {suffix} direct-hook census drifted: {order}")
    return captures


def _predict(
    spec: _BindingSpec,
    weights: Mapping[str, torch.Tensor],
    activation: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    ci: dict[str, Any] = {name: value for name, value in weights.items()}
    ci.update({name: value for name, value in activation.items()})
    ci.update(spec.semantic_scalars)
    with torch.no_grad():
        return spec.operator({"operation": spec.operation}, ci, CAPTURE_DTYPE)


def _precision_context(
    *,
    weights: Mapping[str, torch.Tensor] | None,
    activation: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Frozen FP32 phase precision plus the boundary-input activation dtypes."""
    role_maps: list[Mapping[str, Mapping[str, torch.Tensor]]] = [
        {"activations": dict(activation)}
    ]
    if weights is not None:
        role_maps.insert(0, {"weights": dict(weights)})
    context = build_phase_precision_context(
        *role_maps,
        slot=SLOT,
        checkpoint=CHECKPOINT_ID,
        revision=REVISION,
        workload=FINAL_WORKLOAD,
        phase=FINAL_PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    context["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: str(value.dtype).removeprefix("torch.")
                for name, value in sorted(activation.items())
            },
        },
    }
    return context


def build_binding_package(
    spec: _BindingSpec,
    *,
    model: Any,
    capture: Mapping[int, Mapping[str, torch.Tensor]],
    asset_root: Path,
) -> None:
    layers = selected_layers()
    weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if spec.weight_builder is not None else None
    )
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    precision_contexts: dict[str, dict[str, Any]] = {}
    for role, layer_index in zip(DEPTH_ROLES, layers, strict=True):
        captured = capture[layer_index]
        activation = spec.activation_builder(captured)
        expected = spec.expected_builder(captured)
        weights = (
            spec.weight_builder(model, layer_index)
            if spec.weight_builder is not None
            else None
        )
        predicted = _predict(spec, weights or {}, activation)
        parity = _similarity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"B3 {spec.case_id}/{spec.input_id} depth {role} (layer {layer_index}) "
                f"official parity failed: {parity}"
            )
        precision_contexts[role] = _precision_context(
            weights=weights, activation=activation
        )
        activations_by_depth[role] = activation
        if weights_by_depth is not None:
            assert weights is not None
            weights_by_depth[role] = weights

    write_package(
        asset_root / spec.package_id,
        package_id=spec.package_id,
        source_id=spec.source_id,
        family=spec.family,
        case_id=spec.case_id,
        input_id=spec.input_id,
        operation=spec.operation,
        semantic_scalars=spec.semantic_scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def recapture(
    *,
    checkpoint: Path,
    input_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("ProtGPT2 B3 panel capture requires CUDA; refusing to proxy")

    tokenizer = load_tokenizer(checkpoint)
    token_ids = select_teacher_forced_capture_row(input_root, tokenizer)
    model = load_model(checkpoint, dtype=CAPTURE_DTYPE)
    if model.training:
        raise RuntimeError("frozen ProtGPT2 must be materialized in eval mode")
    if any(parameter.dtype != CAPTURE_DTYPE for parameter in model.parameters()):
        raise RuntimeError("frozen ProtGPT2 B3 panel capture requires FP32 parameters")

    capture = _capture_joint(model, token_ids)
    for spec in BINDINGS:
        build_binding_package(spec, model=model, capture=capture, asset_root=asset_root)


def main() -> int:
    return run_capture_cli(recapture, checkpoint=None, input_root=None, asset_root=None)


if __name__ == "__main__":
    raise SystemExit(main())
