#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare OPT-125M attention and ReLU-FFN L2 inputs.

Capture one real FP16 LAMBADA prompt prefill and its first cached decode step
through the shared L3 phase protocol. Select the prompt and decoder layers for
the requested grader or self-check purpose.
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

from kacobench.inputs.l2.formal_input_panel import DEPTH_ROLES  # noqa: E402
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_eligible_ranks,
)


SLOT = "T1-3"
MODEL_ID = "facebook/opt-125m"
MODEL_REVISION = "27dcfa74d334bc871f3234de431e71c6eeba5dd6"
REFERENCE_DTYPE = "fp16"
CAPTURE_DTYPE = torch.float16
LAYERS = tuple(selected_eligible_ranks(12))
ELIGIBLE_LAYER_COUNT = 12
HIDDEN_SIZE = 768
HEADS = 12
HEAD_DIM = 64
MIN_LONG_PROMPT_TOKENS = 160
WORKLOAD = "LAMBADA OpenAI full-5153 greedy generation"
META = (
    ROOT
    / "cases/l3/text/lambada_last_word_generation_opt_125m_prefill/lambada_openai_test_full_5153/meta.json"
)
from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402


def _cpu_fp16(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=CAPTURE_DTYPE).contiguous()


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    if left.shape != right.shape:
        raise ValueError(f"parity shape differs: {left.shape} != {right.shape}")
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
    max_abs = float(delta.abs().max())
    # Final OPT uses PyTorch SDPA while the frozen L2 reference is the explicit
    # equation.  Both preserve the same contract, but FP16 reduction order can
    # differ slightly.  The gate is deliberately much tighter than scoring.
    return {
        "cosine": cosine,
        "relative_l2": relative_l2,
        "max_abs": max_abs,
        "pass": bool(cosine >= 0.9999 and relative_l2 <= 5e-3),
    }


def _attention_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    layer = model.model.decoder.layers[layer_index]
    attention = layer.self_attn
    return {
        "norm_weight": _cpu_fp16(layer.self_attn_layer_norm.weight),
        "norm_bias": _cpu_fp16(layer.self_attn_layer_norm.bias),
        "q_weight": _cpu_fp16(attention.q_proj.weight),
        "q_bias": _cpu_fp16(attention.q_proj.bias),
        "k_weight": _cpu_fp16(attention.k_proj.weight),
        "k_bias": _cpu_fp16(attention.k_proj.bias),
        "v_weight": _cpu_fp16(attention.v_proj.weight),
        "v_bias": _cpu_fp16(attention.v_proj.bias),
        "o_weight": _cpu_fp16(attention.out_proj.weight),
        "o_bias": _cpu_fp16(attention.out_proj.bias),
    }


def _ffn_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    layer = model.model.decoder.layers[layer_index]
    return {
        "in_weight": _cpu_fp16(layer.fc1.weight),
        "in_bias": _cpu_fp16(layer.fc1.bias),
        "out_weight": _cpu_fp16(layer.fc2.weight),
        "out_bias": _cpu_fp16(layer.fc2.bias),
    }


@dataclass(frozen=True)
class Binding:
    case_id: str
    input_id: str
    family: str
    operation: str
    source_id: str
    package_id: str
    phase: str
    semantic_scalars: Mapping[str, Any]
    input_binding: Mapping[str, str]
    weight_builder: Callable[[Any, int], dict[str, torch.Tensor]]


ATTENTION_SCALARS = {
    "heads": HEADS,
    "kv_heads": HEADS,
    "attention_scale": HEAD_DIM**-0.5,
    "norm_eps": 1e-5,
}

PREFILL = Binding(
    case_id="projected_mha_prefill",
    input_id="causal_sequence",
    family="pairwise_interaction",
    operation="projected_mha_prefill",
    source_id=f"{SLOT}:facebook-opt-125m:separate-qkv-prefill",
    package_id="opt125m_t1_3_projected_mha_prefill_fp16_panel_v1",
    phase="prefill",
    semantic_scalars={**ATTENTION_SCALARS, "operation": "projected_mha_prefill"},
    input_binding={
        "hidden": "activations.hidden",
        "norm_weight": "weights.norm_weight",
        "norm_bias": "weights.norm_bias",
        "q_weight": "weights.q_weight",
        "q_bias": "weights.q_bias",
        "k_weight": "weights.k_weight",
        "k_bias": "weights.k_bias",
        "v_weight": "weights.v_weight",
        "v_bias": "weights.v_bias",
        "o_weight": "weights.o_weight",
        "o_bias": "weights.o_bias",
        **{name: f"semantic_scalars.{name}" for name in ATTENTION_SCALARS},
        "operation": "semantic_scalars.operation",
    },
    weight_builder=_attention_weights,
)

DECODE = Binding(
    case_id="projected_mha_decode_cache_update",
    input_id="separate_qkv_all_bias",
    family="pairwise_interaction",
    operation="projected_mha_decode_cache_update",
    source_id=f"{SLOT}:facebook-opt-125m:separate-qkv-decode",
    package_id="opt125m_t1_3_projected_mha_decode_fp16_panel_v1",
    phase="decode",
    semantic_scalars={
        **ATTENTION_SCALARS,
        "operation": "projected_mha_decode_cache_update",
    },
    input_binding={
        "hidden": "activations.hidden",
        "prior_k": "states.prior_k",
        "prior_v": "states.prior_v",
        "norm_weight": "weights.norm_weight",
        "norm_bias": "weights.norm_bias",
        "q_weight": "weights.q_weight",
        "q_bias": "weights.q_bias",
        "k_weight": "weights.k_weight",
        "k_bias": "weights.k_bias",
        "v_weight": "weights.v_weight",
        "v_bias": "weights.v_bias",
        "o_weight": "weights.o_weight",
        "o_bias": "weights.o_bias",
        **{name: f"semantic_scalars.{name}" for name in ATTENTION_SCALARS},
        "operation": "semantic_scalars.operation",
    },
    weight_builder=_attention_weights,
)

FFN_LONG = Binding(
    case_id="relu_feed_forward",
    input_id="long_prefill",
    family="positionwise_channel_transform",
    operation="relu_feed_forward",
    source_id=f"{SLOT}:facebook-opt-125m:relu-ffn",
    package_id="opt125m_t1_3_relu_feed_forward_long_prefill_fp16_panel_v1",
    phase="prefill",
    semantic_scalars={"activation_variant": "relu", "operation": "relu_feed_forward"},
    input_binding={
        "x": "activations.x",
        "in_weight": "weights.in_weight",
        "in_bias": "weights.in_bias",
        "out_weight": "weights.out_weight",
        "out_bias": "weights.out_bias",
        "activation_variant": "semantic_scalars.activation_variant",
        "operation": "semantic_scalars.operation",
    },
    weight_builder=_ffn_weights,
)

BINDINGS = (PREFILL, DECODE, FFN_LONG)


def _select_public_input(prepared: Any, tokenizer: Any) -> dict[str, Any]:
    """Select from the final L3 prepared-public stream, not a parallel loader."""
    from kacobench.inputs.l2.materialized_l2 import materialization_row_offset

    legal_index = 0
    target_legal_index = materialization_row_offset()
    for public in prepared.public:
        encoded = tokenizer(
            public.prompt,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        if encoded["input_ids"].shape[1] >= MIN_LONG_PROMPT_TOKENS:
            if legal_index != target_legal_index:
                legal_index += 1
                continue
            return {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
    raise ValueError("no frozen LAMBADA prompt satisfies the long-prefill contract")


def _capture_final_trajectory(
    model: Any, row: Mapping[str, Any]
) -> dict[str, dict[int, dict[str, torch.Tensor]]]:
    """Hook the exact unified L3 phase protocol; never call model.forward here."""
    from kacobench.evaluation.l3.transformer_phase_protocol import (
        official_decode_step,
        official_prefill,
    )

    captures: dict[str, dict[int, dict[str, torch.Tensor]]] = {
        phase: {layer: {} for layer in LAYERS} for phase in ("prefill", "decode")
    }
    execution: dict[str, dict[str, list[int]]] = {
        phase: {"self_attn": [], "fc1": []} for phase in ("prefill", "decode")
    }
    phase = {"value": "unset"}
    handles = []

    def current_phase() -> str:
        value = phase["value"]
        if value not in captures:
            raise RuntimeError("OPT hook fired outside prefill/decode")
        return value

    for layer_index, layer in enumerate(model.model.decoder.layers):

        def attn_execution(_module, _args, _kwargs, *, index=layer_index):
            execution[current_phase()]["self_attn"].append(index)

        def ffn_execution(_module, _args, *, index=layer_index):
            execution[current_phase()]["fc1"].append(index)

        handles.append(
            layer.self_attn.register_forward_pre_hook(attn_execution, with_kwargs=True)
        )
        handles.append(layer.fc1.register_forward_pre_hook(ffn_execution))

    for layer_index in LAYERS:
        layer = model.model.decoder.layers[layer_index]

        def layer_pre(_module, args, *, index=layer_index):
            captures[current_phase()][index]["layer_hidden"] = args[0].detach().clone()

        def k_out(_module, _args, output, *, index=layer_index):
            captures[current_phase()][index]["k_projected"] = output.detach().clone()

        def v_out(_module, _args, output, *, index=layer_index):
            captures[current_phase()][index]["v_projected"] = output.detach().clone()

        def attention_out(_module, _args, output, *, index=layer_index):
            captures[current_phase()][index]["attention_branch"] = (
                output.detach().clone()
            )

        def ffn_in(_module, args, *, index=layer_index):
            captures[current_phase()][index]["ffn_input"] = args[0].detach().clone()

        def ffn_out(_module, _args, output, *, index=layer_index):
            captures[current_phase()][index]["ffn_output"] = output.detach().clone()

        handles.extend(
            (
                layer.register_forward_pre_hook(layer_pre),
                layer.self_attn.k_proj.register_forward_hook(k_out),
                layer.self_attn.v_proj.register_forward_hook(v_out),
                layer.self_attn.out_proj.register_forward_hook(attention_out),
                layer.fc1.register_forward_pre_hook(ffn_in),
                layer.fc2.register_forward_hook(ffn_out),
            )
        )

    input_ids = row["input_ids"].to(device="cuda", dtype=torch.long).contiguous()
    attention_mask = (
        row["attention_mask"].to(device="cuda", dtype=torch.long).contiguous()
    )
    try:
        phase["value"] = "prefill"
        prefill = official_prefill(model, input_ids, attention_mask=attention_mask)
        first_token = (
            prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True).to(torch.long)
        )
        decode_mask = torch.cat(
            (attention_mask, torch.ones_like(first_token, dtype=attention_mask.dtype)),
            dim=1,
        )
        phase["value"] = "decode"
        decoded = official_decode_step(
            model,
            first_token,
            prefill.state,
            attention_mask=decode_mask,
        )
        phase["value"] = "unset"
    finally:
        phase["value"] = "unset"
        for handle in handles:
            handle.remove()

    expected_order = list(range(ELIGIBLE_LAYER_COUNT))
    for phase_name in ("prefill", "decode"):
        for module_kind in ("self_attn", "fc1"):
            if execution[phase_name][module_kind] != expected_order:
                raise RuntimeError(
                    f"{phase_name} {module_kind} execution order changed: "
                    f"{execution[phase_name][module_kind]}"
                )
    required = {
        "layer_hidden",
        "k_projected",
        "v_projected",
        "attention_branch",
        "ffn_input",
        "ffn_output",
    }
    for phase_name in ("prefill", "decode"):
        for layer_index in LAYERS:
            values = captures[phase_name][layer_index]
            if set(values) != required:
                raise RuntimeError(
                    f"incomplete {phase_name} capture at layer {layer_index}: {sorted(values)}"
                )
            if any(value.dtype != CAPTURE_DTYPE for value in values.values()):
                raise RuntimeError(
                    f"{phase_name} layer {layer_index} capture is not FP16"
                )
    if (
        not torch.isfinite(prefill.logits).all()
        or not torch.isfinite(decoded.logits).all()
    ):
        raise RuntimeError("final OPT trajectory produced non-finite logits")
    return captures


def _heads(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-1] != HIDDEN_SIZE:
        raise ValueError("OPT projected K/V hidden width changed")
    return (
        value.view(value.shape[0], value.shape[1], HEADS, HEAD_DIM)
        .transpose(1, 2)
        .contiguous()
    )


def _binding_tensors(
    binding: Binding,
    capture: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]],
    layer: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, torch.Tensor]:
    if binding is PREFILL:
        values = capture["prefill"][layer]
        return (
            {"hidden": _cpu_fp16(values["layer_hidden"])},
            None,
            _cpu_fp16(values["attention_branch"]),
        )
    if binding is DECODE:
        prior = capture["prefill"][layer]
        current = capture["decode"][layer]
        prior_k = _heads(prior["k_projected"])
        prior_v = _heads(prior["v_projected"])
        updated_k = torch.cat((prior_k, _heads(current["k_projected"])), dim=2)
        updated_v = torch.cat((prior_v, _heads(current["v_projected"])), dim=2)
        expected = torch.cat(
            (
                current["attention_branch"].reshape(-1),
                updated_k.reshape(-1),
                updated_v.reshape(-1),
            )
        )
        return (
            {"hidden": _cpu_fp16(current["layer_hidden"])},
            {"prior_k": _cpu_fp16(prior_k), "prior_v": _cpu_fp16(prior_v)},
            _cpu_fp16(expected),
        )
    if binding is FFN_LONG:
        values = capture["prefill"][layer]
        return (
            {"x": _cpu_fp16(values["ffn_input"])},
            None,
            _cpu_fp16(values["ffn_output"]),
        )
    raise AssertionError("unknown T1-3 binding")


def _predict(
    binding: Binding,
    weights: Mapping[str, torch.Tensor],
    activations: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None,
) -> torch.Tensor:
    case_input: dict[str, Any] = dict(weights)
    case_input.update(activations)
    case_input.update(states or {})
    case_input.update(binding.semantic_scalars)
    with torch.no_grad():
        if binding.family == "pairwise_interaction":
            return pairwise_output(
                {"operation": binding.operation}, case_input, CAPTURE_DTYPE
            )
        return positionwise_output(
            {"operation": binding.operation}, case_input, CAPTURE_DTYPE
        )


def _precision_context(
    binding: Binding,
    weights: Mapping[str, torch.Tensor],
    activations: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None,
) -> dict[str, Any]:
    role_maps: list[Mapping[str, Mapping[str, torch.Tensor]]] = [
        {"weights": dict(weights)},
        {"activations": dict(activations)},
    ]
    if states:
        role_maps.append({"states": dict(states)})
    context = build_phase_precision_context(
        *role_maps,
        slot=SLOT,
        checkpoint=MODEL_ID,
        revision=MODEL_REVISION,
        workload=WORKLOAD,
        phase=binding.phase,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    context["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: str(value.dtype).removeprefix("torch.")
                for name, value in sorted(activations.items())
            },
        },
    }
    return context


def _build_package(
    binding: Binding,
    *,
    model: Any,
    capture: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]],
    asset_root: Path,
) -> None:
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    states_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if binding is DECODE else None
    )
    precision_contexts: dict[str, dict[str, Any]] = {}
    for role, layer_index in zip(DEPTH_ROLES, LAYERS, strict=True):
        weights = binding.weight_builder(model, layer_index)
        activations, states, expected = _binding_tensors(binding, capture, layer_index)
        predicted = _predict(binding, weights, activations, states)
        parity = _similarity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"T1-3 {binding.case_id}/{binding.input_id} {role} parity failed: {parity}"
            )
        weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        if states_by_depth is not None:
            assert states is not None
            states_by_depth[role] = states
        precision_contexts[role] = _precision_context(
            binding, weights, activations, states
        )

    write_package(
        asset_root / binding.package_id,
        package_id=binding.package_id,
        source_id=binding.source_id,
        family=binding.family,
        case_id=binding.case_id,
        input_id=binding.input_id,
        operation=binding.operation,
        semantic_scalars=binding.semantic_scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        states=states_by_depth,
        precision_contexts=precision_contexts,
        input_binding=binding.input_binding,
    )


def materialize(
    *,
    repo_root: Path,
    checkpoint_cache: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T1-3 L2 panel capture requires CUDA")
    # checkpoint.py reads this value at import time.  Set the same environment
    # contract used by the final contained L3 runner before importing dispatch.
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    from kacobench.dispatch import build_generation_task_input
    from kacobench.evaluation.checkpoint import ModelRecipe, load_tokenizer
    from kacobench.evaluation.l3.frozen_text_generation import prepare_from_meta

    meta = json.loads(META.read_text(encoding="utf-8"))
    if meta.get("slot") != SLOT or meta.get("reference_dtype") != REFERENCE_DTYPE:
        raise ValueError("T1-3 final meta identity/precision changed")
    if meta.get("parameters", {}).get("phase") != "prefill":
        raise ValueError("T1-3 materializer must anchor the frozen prefill meta")
    case_input = build_generation_task_input(
        meta,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    model = case_input["module"]
    recipe = ModelRecipe.from_mapping(meta["model_recipe"])
    tokenizer = load_tokenizer(recipe, allow_download=False)
    prepared = prepare_from_meta(meta, data_root, max_examples=None)
    row = _select_public_input(prepared, tokenizer)

    if len(model.model.decoder.layers) != ELIGIBLE_LAYER_COUNT:
        raise RuntimeError("frozen OPT source no longer has 12 decoder layers")
    if model.config._attn_implementation != "sdpa":
        raise RuntimeError(
            f"final OPT attention runtime changed: {model.config._attn_implementation}"
        )
    if model.config.activation_function != "relu":
        raise RuntimeError("frozen OPT activation is no longer ReLU")
    if any(parameter.dtype != CAPTURE_DTYPE for parameter in model.parameters()):
        raise RuntimeError("frozen OPT final phase requires all parameters in FP16")
    capture = _capture_final_trajectory(model, row)
    for binding in BINDINGS:
        _build_package(binding, model=model, capture=capture, asset_root=asset_root)


def main() -> int:
    return run_capture_cli(
        materialize,
        repo_root=ROOT,
        checkpoint_cache=None,
        data_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
