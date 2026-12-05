#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare Voxtral L2 inputs from one reference generation.

The only model execution in this source-batch materializer is
``voxtral_mmau_baseline`` from the final L3 route.  The script attaches hooks to
that exact generation and writes panel-v1 packages after source-equation parity
succeeds.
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

from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    select_materialization_item,
    selected_depth_roles,
    selected_eligible_ranks,
)
from kacobench.evaluation.l2.operator_bindings import (  # noqa: E402
    _oracle_grouped_query_decode,
    _oracle_grouped_query_prefill,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_clone as _cpu,
    dtype_name as _dtype,
    run_capture_cli,
)


SLOT = "A2"
MODEL_ID = "mistralai/Voxtral-Mini-3B-2507"
REVISION = "3060fe34b35ba5d44202ce9ff3c097642914f8f3"
WORKLOAD = "MMAU test-mini frozen 270-row exact-choice generation panel"
PHASE = "audio_mc_generate"
TASK = "MMAU_test_mini"
DATASET_KEY = "mmau_v05_15_25_test_mini_full"
META_PATH = ROOT / "cases/l3/audio/voxtral_mmau/full/meta.json"
SHARD_BYTES = {
    "model-00001-of-00002.safetensors": 4_977_385_976,
    "model-00002-of-00002.safetensors": 4_379_088_336,
}
TEXT_LAYERS = 30
TEXT_SELECTED = tuple(selected_eligible_ranks(TEXT_LAYERS))
TEXT_ROLES = selected_depth_roles(TEXT_LAYERS)
PROJECTOR_ROLES = selected_depth_roles(1)
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
HIDDEN = 3072
INTERMEDIATE = 8192
PACK_SIZE = 4
AUDIO_HIDDEN = 1280
RMS_EXPLICIT_CAST = {
    "location": "LlamaRMSNorm variance reduction",
    "input_dtype": "bfloat16",
    "compute_dtype": "float32",
    "output_dtype": "bfloat16",
    "reason": "official final L3 LlamaRMSNorm explicitly promotes the reduction and restores the input dtype",
}
ATTENTION_SOFTMAX_EXPLICIT_CAST = {
    "location": "grouped-query attention softmax",
    "input_dtype": "bfloat16",
    "compute_dtype": "float32",
    "output_dtype": "bfloat16",
    "reason": "the frozen grouped-query core contract performs stable FP32 probability normalization and restores query dtype",
}

PACKAGE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "family": "pairwise_interaction",
        "case_id": "grouped_query_prefill",
        "input_id": "standard_scale",
        "operation": "grouped_query_prefill_core",
        "package_id": "voxtral_a2_grouped_query_prefill_standard_scale_bf16_v1_panel_v1",
        "source_id": "A2:mistralai-Voxtral-Mini-3B-2507:grouped_query_prefill:standard_scale",
        "states": False,
    },
    {
        "family": "pairwise_interaction",
        "case_id": "grouped_query_decode",
        "input_id": "standard_scale",
        "operation": "grouped_query_decode_core",
        "package_id": "voxtral_a2_grouped_query_decode_standard_scale_bf16_v1_panel_v1",
        "source_id": "A2:mistralai-Voxtral-Mini-3B-2507:grouped_query_decode:standard_scale",
        "states": True,
    },
    {
        "family": "pairwise_interaction",
        "case_id": "projected_rope_gqa_prefill",
        "input_id": "separate_qkv_gqa",
        "operation": "projected_rope_separate_qkv_prefill",
        "package_id": "voxtral_a2_projected_rope_gqa_prefill_separate_qkv_gqa_bf16_v1_panel_v1",
        "source_id": "A2:mistralai-Voxtral-Mini-3B-2507:projected_rope_gqa_prefill:separate_qkv_gqa",
        "states": False,
    },
    {
        "family": "pairwise_interaction",
        "case_id": "projected_rope_gqa_decode_cache_update",
        "input_id": "separate_qkv_gqa",
        "operation": "projected_rope_separate_qkv_decode_cache_update",
        "package_id": "voxtral_a2_projected_rope_gqa_decode_cache_update_separate_qkv_gqa_bf16_v1_panel_v1",
        "source_id": "A2:mistralai-Voxtral-Mini-3B-2507:projected_rope_gqa_decode_cache_update:separate_qkv_gqa",
        "states": True,
    },
    {
        "family": "positionwise_channel_transform",
        "case_id": "swiglu_feed_forward",
        "input_id": "separate_gate_up",
        "operation": "swiglu_feed_forward_separate_gate_up",
        "package_id": "voxtral_a2_swiglu_feed_forward_separate_gate_up_bf16_v1_panel_v1",
        "source_id": "A2:mistralai-Voxtral-Mini-3B-2507:swiglu_feed_forward:separate_gate_up",
        "states": False,
    },
    {
        "family": "regular_neighborhood_mixing",
        "case_id": "temporal_pack_projector",
        "input_id": "four_step_pack",
        "operation": "temporal_pack_projector",
        "package_id": "voxtral_a2_temporal_pack_projector_four_step_pack_bf16_v1_panel_v1",
        "source_id": "A2:mistralai-Voxtral-Mini-3B-2507:temporal_pack_projector:four_step_pack",
        "states": False,
    },
)


def _tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if (
        isinstance(value, (tuple, list))
        and value
        and isinstance(value[0], torch.Tensor)
    ):
        return value[0]
    raise TypeError(f"hook value is not a tensor: {type(value)!r}")


def _kwarg_or_arg(
    kwargs: Mapping[str, Any], args: tuple[Any, ...], name: str, index: int
) -> Any:
    if name in kwargs:
        return kwargs[name]
    return args[index] if len(args) > index else None


def _cache_pair(
    cache: Any, layer_index: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if cache is None:
        return None, None
    layers = getattr(cache, "layers", None)
    if not isinstance(layers, (list, tuple)) or layer_index >= len(layers):
        return None, None
    layer = layers[layer_index]
    return getattr(layer, "keys", None), getattr(layer, "values", None)


def _clone_cache_pair(
    cache: Any, layer_index: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    key, value = _cache_pair(cache, layer_index)
    return (
        None if key is None else _cpu(key),
        None if value is None else _cpu(value),
    )


def _new_text_record() -> dict[str, list[Any]]:
    return {
        "layer_hidden": [],
        "attention_hidden": [],
        "q_linear": [],
        "k_linear": [],
        "v_linear": [],
        "rope": [],
        "mask": [],
        "cache_before": [],
        "cache_after": [],
        "context_merged": [],
        "attention_branch": [],
        "ffn_input": [],
        "ffn_output": [],
    }


def _voxtral_components(model: Any) -> tuple[Any, Any, Any]:
    """Resolve the official Voxtral modules across Transformers layouts."""
    root = model
    if not hasattr(root, "language_model"):
        root = getattr(model, "model", None)
    if root is None or not hasattr(root, "language_model"):
        raise RuntimeError("A2 official Voxtral language-model root changed")
    language_model = root.language_model
    layers = getattr(language_model, "layers", None)
    if layers is None:
        legacy_model = getattr(language_model, "model", None)
        layers = getattr(legacy_model, "layers", None)
    if layers is None:
        raise RuntimeError("A2 official Voxtral decoder-layer path changed")
    audio_tower = getattr(root, "audio_tower", None)
    projector = getattr(root, "multi_modal_projector", None)
    if audio_tower is None or projector is None:
        raise RuntimeError("A2 official Voxtral audio/projector path changed")
    return layers, audio_tower, projector


def _capture_final_l3(
    case_input: Mapping[str, Any],
) -> tuple[dict[int, Any], dict[str, Any]]:
    """Attach direct hooks and call the final L3 baseline exactly once."""
    from kacobench.evaluation.l3.voxtral_mmau_formal import voxtral_mmau_baseline

    model = case_input["module"]
    layers, audio_tower, projector_module = _voxtral_components(model)
    if len(layers) != TEXT_LAYERS:
        raise RuntimeError(f"A2 text eligible layer count changed: {len(layers)}")
    config = model.config.text_config
    geometry = (
        int(config.num_hidden_layers),
        int(config.num_attention_heads),
        int(config.num_key_value_heads),
        int(config.head_dim),
        int(config.hidden_size),
        int(config.intermediate_size),
        float(config.rms_norm_eps),
    )
    if geometry != (TEXT_LAYERS, HEADS, KV_HEADS, HEAD_DIM, HIDDEN, INTERMEDIATE, 1e-5):
        raise RuntimeError(f"A2 final text architecture changed: {geometry}")
    selected = set(TEXT_SELECTED)
    captures = {index: _new_text_record() for index in TEXT_SELECTED}
    counts = [0] * TEXT_LAYERS
    first_order: list[int] = []
    handles = []
    projector_capture: dict[str, list[torch.Tensor]] = {
        "tower_output": [],
        "packed_input": [],
        "output": [],
    }

    for index, layer in enumerate(layers):
        record = captures.get(index)

        def layer_pre(
            _module: Any,
            args: tuple[Any, ...],
            kwargs: Mapping[str, Any],
            *,
            rank: int = index,
        ) -> None:
            if counts[rank] == 0:
                first_order.append(rank)
            counts[rank] += 1
            if rank in selected:
                hidden = _kwarg_or_arg(kwargs, args, "hidden_states", 0)
                captures[rank]["layer_hidden"].append(_cpu(hidden))

        handles.append(layer.register_forward_pre_hook(layer_pre, with_kwargs=True))
        if index not in selected:
            continue

        attention = layer.self_attn

        def attention_pre(
            _module: Any,
            args: tuple[Any, ...],
            kwargs: Mapping[str, Any],
            *,
            rank: int = index,
        ) -> None:
            hidden = _kwarg_or_arg(kwargs, args, "hidden_states", 0)
            position = kwargs.get("position_embeddings")
            if not isinstance(position, tuple) or len(position) != 2:
                raise RuntimeError(
                    "A2 final Llama attention stopped supplying RoPE tensors"
                )
            captures[rank]["attention_hidden"].append(_cpu(hidden))
            captures[rank]["rope"].append((_cpu(position[0]), _cpu(position[1])))
            mask = kwargs.get("attention_mask")
            captures[rank]["mask"].append(None if mask is None else _cpu(mask))
            captures[rank]["cache_before"].append(
                _clone_cache_pair(kwargs.get("past_key_values"), rank)
            )

        def attention_post(
            _module: Any,
            args: tuple[Any, ...],
            kwargs: Mapping[str, Any],
            output: Any,
            *,
            rank: int = index,
        ) -> None:
            captures[rank]["attention_branch"].append(_cpu(_tensor(output)))
            captures[rank]["cache_after"].append(
                _clone_cache_pair(kwargs.get("past_key_values"), rank)
            )

        handles.append(
            attention.register_forward_pre_hook(attention_pre, with_kwargs=True)
        )
        handles.append(
            attention.register_forward_hook(attention_post, with_kwargs=True)
        )

        for key in ("q", "k", "v"):
            projection = getattr(attention, f"{key}_proj")

            def projection_post(
                _module: Any,
                _args: tuple[Any, ...],
                output: Any,
                *,
                rank: int = index,
                name: str = key,
            ) -> None:
                captures[rank][f"{name}_linear"].append(_cpu(_tensor(output)))

            handles.append(projection.register_forward_hook(projection_post))

        def context_pre(
            _module: Any, args: tuple[Any, ...], *, rank: int = index
        ) -> None:
            captures[rank]["context_merged"].append(_cpu(args[0]))

        handles.append(attention.o_proj.register_forward_pre_hook(context_pre))

        def ffn_pre(_module: Any, args: tuple[Any, ...], *, rank: int = index) -> None:
            captures[rank]["ffn_input"].append(_cpu(args[0]))

        def ffn_post(
            _module: Any, _args: tuple[Any, ...], output: Any, *, rank: int = index
        ) -> None:
            captures[rank]["ffn_output"].append(_cpu(_tensor(output)))

        handles.append(layer.mlp.register_forward_pre_hook(ffn_pre))
        handles.append(layer.mlp.register_forward_hook(ffn_post))

    def tower_post(
        _module: Any, _args: tuple[Any, ...], _kwargs: Mapping[str, Any], output: Any
    ) -> None:
        value = (
            output.last_hidden_state
            if hasattr(output, "last_hidden_state")
            else _tensor(output)
        )
        projector_capture["tower_output"].append(_cpu(value))

    def projector_pre(_module: Any, args: tuple[Any, ...]) -> None:
        projector_capture["packed_input"].append(_cpu(args[0]))

    def projector_post(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
        projector_capture["output"].append(_cpu(_tensor(output)))

    handles.append(audio_tower.register_forward_hook(tower_post, with_kwargs=True))
    handles.append(projector_module.register_forward_pre_hook(projector_pre))
    handles.append(projector_module.register_forward_hook(projector_post))

    entered_autocast = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            voxtral_mmau_baseline(case_input)
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast or torch.is_autocast_enabled():
        raise RuntimeError("A2 final L3 phase unexpectedly used ambient autocast")
    calls = counts[0]
    if calls < 2 or counts != [calls] * TEXT_LAYERS:
        raise RuntimeError(f"A2 text-layer execution counts changed: {counts}")
    if first_order != list(range(TEXT_LAYERS)):
        raise RuntimeError(f"A2 first-execution eligible order changed: {first_order}")
    if any(
        len(values) != calls
        for record in captures.values()
        for values in record.values()
    ):
        raise RuntimeError("A2 selected text-layer hook coverage is incomplete")
    if any(len(values) != 1 for values in projector_capture.values()):
        raise RuntimeError("A2 audio tower/projector did not execute exactly once")
    for index, record in captures.items():
        if record["layer_hidden"][0].shape[1] <= 1:
            raise RuntimeError(f"A2 layer {index} has no legal prefill call")
        if any(value.shape[1] != 1 for value in record["layer_hidden"][1:]):
            raise RuntimeError(f"A2 layer {index} decode calls are not single-token")
        if record["cache_before"][0] != (None, None):
            raise RuntimeError("A2 prefill unexpectedly entered with populated cache")
        prior_k, prior_v = record["cache_before"][1]
        if (
            prior_k is None
            or prior_v is None
            or prior_k.shape[2] != record["layer_hidden"][0].shape[1]
        ):
            raise RuntimeError(
                "A2 first decode did not reuse the coherent prefill cache"
            )
        if record["mask"][0] is not None or record["mask"][1] is not None:
            raise RuntimeError(
                "A2 selected all-visible MMAU row unexpectedly supplied additive attention mask"
            )
    tower = projector_capture["tower_output"][0]
    packed = projector_capture["packed_input"][0]
    if tuple(tower.shape) != (1, 1500, AUDIO_HIDDEN):
        raise RuntimeError(f"A2 audio tower geometry changed: {tuple(tower.shape)}")
    expected_packed = tower.reshape(-1, PACK_SIZE * AUDIO_HIDDEN)
    if not torch.equal(expected_packed, packed):
        raise RuntimeError(
            "A2 projector input is not the official contiguous four-token packing"
        )
    relevant_parameters = []
    for index in TEXT_SELECTED:
        relevant_parameters.extend(layers[index].parameters())
    relevant_parameters.extend(projector_module.parameters())
    relevant_dtypes = sorted({_dtype(value) for value in relevant_parameters})
    captured_dtypes = sorted(
        {
            _dtype(value)
            for record in captures.values()
            for values in record.values()
            for item in values
            for value in (item if isinstance(item, tuple) else (item,))
            if isinstance(value, torch.Tensor)
        }
        | {_dtype(value) for values in projector_capture.values() for value in values}
    )
    if relevant_dtypes != ["bfloat16"] or captured_dtypes != ["bfloat16"]:
        raise RuntimeError(
            f"A2 boundary precision changed: relevant parameters={relevant_dtypes}, captures={captured_dtypes}"
        )
    return captures, projector_capture


def _prepared_qkv(
    record: Mapping[str, Any], call: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    q_flat, k_flat, v_flat = (
        record[f"{name}_linear"][call] for name in ("q", "k", "v")
    )
    batch, seq = q_flat.shape[:2]
    q = q_flat.view(batch, seq, HEADS, HEAD_DIM).transpose(1, 2).contiguous()
    k = k_flat.view(batch, seq, KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
    v = v_flat.view(batch, seq, KV_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
    cos, sin = record["rope"][call]
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q.contiguous(), k.contiguous(), v


def _context_heads(record: Mapping[str, Any], call: int) -> torch.Tensor:
    value = record["context_merged"][call]
    return (
        value.view(value.shape[0], value.shape[1], HEADS, HEAD_DIM)
        .transpose(1, 2)
        .contiguous()
    )


def _weights_attention(layer: Any) -> dict[str, torch.Tensor]:
    attention = layer.self_attn
    projections = (
        attention.q_proj,
        attention.k_proj,
        attention.v_proj,
        attention.o_proj,
    )
    if any(module.bias is not None for module in projections):
        raise RuntimeError("A2 final Llama attention projections gained bias")
    return {
        "norm_weight": _cpu(layer.input_layernorm.weight),
        "q_weight": _cpu(attention.q_proj.weight),
        "k_weight": _cpu(attention.k_proj.weight),
        "v_weight": _cpu(attention.v_proj.weight),
        "o_weight": _cpu(attention.o_proj.weight),
    }


def _weights_ffn(layer: Any) -> dict[str, torch.Tensor]:
    mlp = layer.mlp
    if any(
        module.bias is not None
        for module in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    ):
        raise RuntimeError("A2 final Llama SwiGLU projections gained bias")
    return {
        "gate_weight": _cpu(mlp.gate_proj.weight),
        "up_weight": _cpu(mlp.up_proj.weight),
        "out_weight": _cpu(mlp.down_proj.weight),
    }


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
        "pass": bool(relative_l2 <= 0.08 and cosine >= 0.995),
    }


def _precision(
    *,
    weights: Mapping[str, torch.Tensor] | None,
    activations: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None,
    includes_rmsnorm: bool,
    includes_attention_softmax: bool = False,
) -> dict[str, Any]:
    role_maps: dict[str, Mapping[str, torch.Tensor]] = {"activations": activations}
    if weights is not None:
        role_maps["weights"] = weights
    if states is not None:
        role_maps["states"] = states
    explicit_casts = tuple(
        value
        for enabled, value in (
            (includes_rmsnorm, RMS_EXPLICIT_CAST),
            (includes_attention_softmax, ATTENTION_SOFTMAX_EXPLICIT_CAST),
        )
        if enabled
    )
    result = build_phase_precision_context(
        role_maps,
        slot=SLOT,
        checkpoint=MODEL_ID,
        revision=REVISION,
        workload=WORKLOAD,
        phase=PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=explicit_casts,
    )
    result["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: _dtype(value) for name, value in sorted(activations.items())
            },
        },
    }
    return result


def _build_packages(
    *,
    model: Any,
    captures: Mapping[int, Any],
    projector: Mapping[str, Any],
    output_root: Path,
) -> None:
    specs = {(item["case_id"], item["input_id"]): item for item in PACKAGE_SPECS}
    layers, _audio_tower, projector_module = _voxtral_components(model)

    def finish(
        key: tuple[str, str],
        *,
        weights: Any,
        activations: Any,
        states: Any,
        scalars: Mapping[str, Any],
        precision: Mapping[str, Any],
        parity: list[dict[str, Any]],
    ) -> None:
        if not all(item["pass"] for item in parity):
            raise RuntimeError(f"A2 source-equation parity failed for {key}: {parity}")
        spec = specs[key]
        write_package(
            output_root / spec["package_id"],
            package_id=spec["package_id"],
            source_id=spec["source_id"],
            family=spec["family"],
            case_id=spec["case_id"],
            input_id=spec["input_id"],
            operation=spec["operation"],
            semantic_scalars=scalars,
            weights=weights,
            activations=activations,
            states=states,
            precision_contexts=precision,
        )

    # Prepared-QKV causal prefill core.
    activations: dict[str, Any] = {}
    precision: dict[str, Any] = {}
    parity = []
    for role, rank in zip(TEXT_ROLES, TEXT_SELECTED, strict=True):
        q, k, v = _prepared_qkv(captures[rank], 0)
        values = {"q": q, "k": k, "v": v}
        ci = {
            **values,
            "attention_scale": HEAD_DIM**-0.5,
            "operation": "grouped_query_prefill_core",
        }
        predicted = _oracle_grouped_query_prefill(
            {"operation": ci["operation"]},
            {
                name: value.cuda() if isinstance(value, torch.Tensor) else value
                for name, value in ci.items()
            },
            torch.bfloat16,
        )
        official = _context_heads(captures[rank], 0)
        parity.append(
            {
                "depth_role": role,
                "execution_rank": rank,
                **_similarity(predicted, official),
            }
        )
        activations[role] = values
        precision[role] = _precision(
            weights=None,
            activations=values,
            states=None,
            # The final shared prefill core executes through SDPA.  Its
            # prepared-Q/K/V boundary is BF16, but the fused kernel's
            # internal accumulation/softmax dtype is intentionally not
            # inferred as an explicit L2 boundary cast.
            includes_rmsnorm=False,
            includes_attention_softmax=False,
        )
    finish(
        ("grouped_query_prefill", "standard_scale"),
        weights=None,
        activations=activations,
        states=None,
        scalars={
            "attention_scale": HEAD_DIM**-0.5,
            "operation": "grouped_query_prefill_core",
        },
        precision=precision,
        parity=parity,
    )

    # Prepared-QKV stateful first decode core.
    activations = {}
    states = {}
    precision = {}
    parity = []
    for role, rank in zip(TEXT_ROLES, TEXT_SELECTED, strict=True):
        q, current_k, current_v = _prepared_qkv(captures[rank], 1)
        prior_k, prior_v = captures[rank]["cache_before"][1]
        after_k, after_v = captures[rank]["cache_after"][1]
        assert (
            prior_k is not None
            and prior_v is not None
            and after_k is not None
            and after_v is not None
        )
        a = {"q": q, "current_k": current_k, "current_v": current_v}
        s = {"prior_k": prior_k, "prior_v": prior_v}
        ci = {
            **a,
            **s,
            "attention_scale": HEAD_DIM**-0.5,
            "operation": "grouped_query_decode_core",
        }
        predicted = _oracle_grouped_query_decode(
            {"operation": ci["operation"]},
            {
                name: value.cuda() if isinstance(value, torch.Tensor) else value
                for name, value in ci.items()
            },
            torch.bfloat16,
        )
        official = torch.cat(
            (
                _context_heads(captures[rank], 1).reshape(-1),
                after_k.reshape(-1),
                after_v.reshape(-1),
            )
        ).to(torch.bfloat16)
        parity.append(
            {
                "depth_role": role,
                "execution_rank": rank,
                "call_index": 1,
                **_similarity(predicted, official),
            }
        )
        activations[role] = a
        states[role] = s
        precision[role] = _precision(
            weights=None,
            activations=a,
            states=s,
            includes_rmsnorm=False,
            includes_attention_softmax=True,
        )
    finish(
        ("grouped_query_decode", "standard_scale"),
        weights=None,
        activations=activations,
        states=states,
        scalars={
            "attention_scale": HEAD_DIM**-0.5,
            "operation": "grouped_query_decode_core",
        },
        precision=precision,
        parity=parity,
    )

    def projected(phase: str, key: tuple[str, str]) -> None:
        call = 0 if phase == "prefill" else 1
        weights: dict[str, Any] = {}
        activations: dict[str, Any] = {}
        states: dict[str, Any] | None = {} if phase == "decode" else None
        precision: dict[str, Any] = {}
        parity: list[dict[str, Any]] = []
        operation = specs[key]["operation"]
        for role, rank in zip(TEXT_ROLES, TEXT_SELECTED, strict=True):
            layer = layers[rank]
            w = _weights_attention(layer)
            cos, sin = captures[rank]["rope"][call]
            a = {
                "hidden": captures[rank]["layer_hidden"][call],
                "rope_cos": cos.squeeze(0),
                "rope_sin": sin.squeeze(0),
            }
            s = None
            if phase == "decode":
                prior_k, prior_v = captures[rank]["cache_before"][call]
                assert prior_k is not None and prior_v is not None
                s = {"prior_k": prior_k, "prior_v": prior_v}
            ci = {
                **w,
                **a,
                **({} if s is None else s),
                "heads": HEADS,
                "kv_heads": KV_HEADS,
                "attention_scale": HEAD_DIM**-0.5,
                "norm_eps": float(layer.input_layernorm.variance_epsilon),
                "operation": operation,
            }
            predicted = pairwise_output(
                {"operation": operation},
                {
                    name: value.cuda() if isinstance(value, torch.Tensor) else value
                    for name, value in ci.items()
                },
                torch.bfloat16,
            )
            if phase == "prefill":
                official = captures[rank]["attention_branch"][call]
            else:
                after_k, after_v = captures[rank]["cache_after"][call]
                assert after_k is not None and after_v is not None
                official = torch.cat(
                    (
                        captures[rank]["attention_branch"][call].reshape(-1),
                        after_k.reshape(-1),
                        after_v.reshape(-1),
                    )
                ).to(torch.bfloat16)
            parity.append(
                {
                    "depth_role": role,
                    "execution_rank": rank,
                    "call_index": call,
                    **_similarity(predicted, official),
                }
            )
            weights[role] = w
            activations[role] = a
            if states is not None and s is not None:
                states[role] = s
            precision[role] = _precision(
                weights=w,
                activations=a,
                states=s,
                includes_rmsnorm=True,
            )
        finish(
            key,
            weights=weights,
            activations=activations,
            states=states,
            scalars={
                "heads": HEADS,
                "kv_heads": KV_HEADS,
                "attention_scale": HEAD_DIM**-0.5,
                "norm_eps": 1e-5,
                "operation": operation,
            },
            precision=precision,
            parity=parity,
        )

    projected("prefill", ("projected_rope_gqa_prefill", "separate_qkv_gqa"))
    projected("decode", ("projected_rope_gqa_decode_cache_update", "separate_qkv_gqa"))

    # Pure SwiGLU, from the first prefill call at each selected layer.
    weights = {}
    activations = {}
    precision = {}
    parity = []
    for role, rank in zip(TEXT_ROLES, TEXT_SELECTED, strict=True):
        layer = layers[rank]
        w = _weights_ffn(layer)
        a = {"x": captures[rank]["ffn_input"][0]}
        ci = {**w, **a, "operation": "swiglu_feed_forward_separate_gate_up"}
        predicted = positionwise_output(
            {"operation": ci["operation"]},
            {
                name: value.cuda() if isinstance(value, torch.Tensor) else value
                for name, value in ci.items()
            },
            torch.bfloat16,
        )
        official = captures[rank]["ffn_output"][0]
        parity.append(
            {
                "depth_role": role,
                "execution_rank": rank,
                **_similarity(predicted, official),
            }
        )
        weights[role] = w
        activations[role] = a
        precision[role] = _precision(
            weights=w,
            activations=a,
            states=None,
            includes_rmsnorm=False,
        )
    finish(
        ("swiglu_feed_forward", "separate_gate_up"),
        weights=weights,
        activations=activations,
        states=None,
        scalars={"operation": "swiglu_feed_forward_separate_gate_up"},
        precision=precision,
        parity=parity,
    )

    # Sole official four-token temporal pack projector.
    module = projector_module
    if module.linear_1.bias is not None or module.linear_2.bias is not None:
        raise RuntimeError("A2 final temporal projector gained bias")
    tower = projector["tower_output"][0]
    output = projector["output"][0]
    w = {
        "in_weight": _cpu(module.linear_1.weight),
        "out_weight": _cpu(module.linear_2.weight),
    }
    a = {"x": tower}
    ci = {
        **w,
        **a,
        "pack_size": PACK_SIZE,
        "compute_dtype_policy": "source_dtype",
        "operation": "temporal_pack_projector",
    }
    predicted = structural_output(
        {"operation": ci["operation"]},
        {
            name: value.cuda() if isinstance(value, torch.Tensor) else value
            for name, value in ci.items()
        },
        torch.bfloat16,
    )
    official = output.view(1, output.shape[0], output.shape[1])
    projector_role = PROJECTOR_ROLES[0]
    parity = [
        {
            "depth_role": projector_role,
            "execution_rank": 0,
            **_similarity(predicted, official),
        }
    ]
    finish(
        ("temporal_pack_projector", "four_step_pack"),
        weights={projector_role: w},
        activations={projector_role: a},
        states=None,
        scalars={
            "pack_size": PACK_SIZE,
            "compute_dtype_policy": "source_dtype",
            "operation": "temporal_pack_projector",
        },
        precision={
            projector_role: _precision(
                weights=w,
                activations=a,
                states=None,
                includes_rmsnorm=False,
            )
        },
        parity=parity,
    )


def conform(
    *,
    repo_root: Path,
    data_root: Path,
    checkpoint_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("A2 L2 panel capture requires CUDA")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if (
        meta.get("slot") != SLOT
        or meta.get("reference_dtype") != "bf16"
        or meta.get("model_recipe", {}).get("model") != MODEL_ID
        or meta.get("model_recipe", {}).get("revision") != REVISION
        or meta.get("model_recipe", {}).get("dtype") != "bfloat16"
        or meta.get("parameters", {}).get("phase") != PHASE
    ):
        raise RuntimeError("A2 final L3 identity, phase, or precision differs")
    asset = meta["eval"]["dataset_asset"]
    if (
        asset.get("dataset_key") != DATASET_KEY
        or int(meta["parameters"].get("max_new_tokens", 0)) != 32
    ):
        raise RuntimeError("A2 final L3 workload identity differs")
    for name, size in SHARD_BYTES.items():
        path = checkpoint_root / name
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f"A2 frozen checkpoint shard differs: {name}")
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    from kacobench import asset_paths

    asset_paths.pin_hf_snapshot(checkpoint_root, MODEL_ID, REVISION)
    from kacobench.evaluation.l3.voxtral_mmau_formal import (
        build_voxtral_mmau_case_input,
        load_voxtral_mmau_examples,
        load_voxtral_mmau_helper,
        prepare_voxtral_mmau_tensors,
    )

    helper = load_voxtral_mmau_helper(meta["model_recipe"], allow_download=False)
    examples = load_voxtral_mmau_examples(meta, max_examples=2, allow_download=False)
    _row_index, example = select_materialization_item(examples[TASK])
    case_input = build_voxtral_mmau_case_input(
        meta, repo_root, device="cuda", allow_download=False
    )
    case_input.update(
        prepare_voxtral_mmau_tensors(example, helper, case_input, device="cuda")
    )
    captures, projector = _capture_final_l3(case_input)
    _build_packages(
        model=case_input["module"],
        captures=captures,
        projector=projector,
        output_root=asset_root,
    )


def main() -> int:
    return run_capture_cli(
        conform,
        repo_root=ROOT,
        data_root=None,
        checkpoint_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
