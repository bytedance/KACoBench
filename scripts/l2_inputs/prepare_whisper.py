#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare Whisper L2 inputs from one reference generation.

This source-batch materializer deliberately has only one model execution entry:
``whisper_asr_baseline`` from the final L3 route.  It attaches read-only hooks to
that exact generation and serializes panel-v1 packages only for boundaries whose
frozen L2 equation agrees with the source module.  It never calls
``model.generate`` directly.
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
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_clone as _cpu,
    dtype_name as _dtype,
    run_capture_cli,
)


SLOT = "A1"
MODEL_ID = "openai/whisper-large-v3"
REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
WORKLOAD = "LibriSpeech test-clean final first-500-row greedy ASR panel"
PHASE = "seq2seq_generate"
DATASET_KEY = "librispeech_clean_train_proxy_test_scoring"
META_PATH = (
    ROOT / "cases/l3/audio/whisper_large_v3_asr/librispeech_test_clean_full/meta.json"
)
MODEL_FILE = "model.safetensors"
MODEL_BYTES = 3_087_130_976
SNAPSHOT_FILES = (
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
ENCODER_LAYERS = 32
DECODER_LAYERS = 32
HEADS = 20
HIDDEN = 1280
HEAD_DIM = 64
DEPTH_ROLES = selected_depth_roles(ENCODER_LAYERS)
ENCODER_SELECTED = tuple(selected_eligible_ranks(ENCODER_LAYERS))
DECODER_SELECTED = tuple(selected_eligible_ranks(DECODER_LAYERS))
FFN_SELECTED = tuple(selected_eligible_ranks(ENCODER_LAYERS + DECODER_LAYERS))


PACKAGE_SPECS: tuple[dict[str, str], ...] = (
    {
        "family": "composite_blocks",
        "case_id": "prenorm_gelu_encoder_layer",
        "input_id": "separate_qkv_key_bias_free",
        "operation": "prenorm_gelu_encoder_layer_separate_qkv_key_bias_free",
        "package_id": "whisper_a1_prenorm_gelu_encoder_layer_key_bias_free_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:prenorm_gelu_encoder_layer:key_bias_free",
    },
    {
        "family": "pairwise_interaction",
        "case_id": "bidirectional_self_attention",
        "input_id": "plain_encode",
        "operation": "bidirectional_self_attention",
        "package_id": "whisper_a1_bidirectional_self_attention_plain_encode_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:bidirectional_self_attention:plain_encode",
    },
    {
        "family": "pairwise_interaction",
        "case_id": "prenorm_bidirectional_mha",
        "input_id": "separate_qkv_key_bias_free",
        "operation": "prenorm_bidirectional_mha_separate_qkv_key_bias_free",
        "package_id": "whisper_a1_prenorm_bidirectional_mha_key_bias_free_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:prenorm_bidirectional_mha:key_bias_free",
    },
    {
        "family": "pairwise_interaction",
        "case_id": "cross_attention_fixed_kv_reuse",
        "input_id": "encoder_memory",
        "operation": "cross_attention_fixed_kv_reuse",
        "package_id": "whisper_a1_cross_attention_fixed_kv_reuse_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:cross_attention_fixed_kv_reuse:encoder_memory",
    },
    {
        "family": "pairwise_interaction",
        "case_id": "multi_head_decode",
        "input_id": "long_kv",
        "operation": "decode_attention",
        "package_id": "whisper_a1_multi_head_decode_long_kv_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:multi_head_decode:long_kv",
    },
    {
        "family": "pairwise_interaction",
        "case_id": "multi_head_decode",
        "input_id": "short_kv",
        "operation": "decode_attention",
        "package_id": "whisper_a1_multi_head_decode_short_kv_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:multi_head_decode:short_kv",
    },
    {
        "family": "pairwise_interaction",
        "case_id": "multi_head_prefill",
        "input_id": "causal_sequence",
        "operation": "full_self_attention",
        "package_id": "whisper_a1_multi_head_prefill_causal_sequence_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:multi_head_prefill:causal_sequence",
    },
    {
        "family": "pairwise_interaction",
        "case_id": "projected_mha_decode_cache_update",
        "input_id": "separate_qkv_key_bias_free",
        "operation": "projected_mha_decode_cache_update_key_bias_free",
        "package_id": "whisper_a1_projected_mha_decode_cache_update_key_bias_free_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:projected_mha_decode_cache_update:key_bias_free",
    },
    {
        "family": "positionwise_channel_transform",
        "case_id": "gelu_feed_forward",
        "input_id": "exact_gelu",
        "operation": "gelu_feed_forward",
        "package_id": "whisper_a1_gelu_feed_forward_exact_gelu_fp16_v1_panel_v1",
        "source_id": "A1:Whisper-large-v3:gelu_feed_forward:exact_gelu",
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
    denominator = right.norm().clamp_min(1e-30)
    relative_l2 = float(delta.norm() / denominator)
    cosine = float(F.cosine_similarity(left, right, dim=0))
    max_abs = float(delta.abs().max())
    return {
        "shape_match": True,
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": max_abs,
        "pass": bool(relative_l2 <= 5e-3 and cosine >= 0.9999),
    }


def _projection_heads(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-1] != HIDDEN:
        raise RuntimeError(f"Whisper projection width changed: {tuple(value.shape)}")
    return (
        value.view(value.shape[0], value.shape[1], HEADS, HEAD_DIM)
        .transpose(1, 2)
        .contiguous()
    )


def _new_record() -> dict[str, Any]:
    return {
        "layer_input": [],
        "layer_output": [],
        "q": [],
        "k": [],
        "v": [],
        "context": [],
        "attention_output": [],
        "ffn_input": [],
        "ffn_output": [],
        "cross_norm_input": [],
        "cross_q": [],
        "cross_k": [],
        "cross_v": [],
        "cross_context": [],
        "cross_output": [],
    }


def _capture_final_l3(
    case_input: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach hooks and invoke the final L3 Whisper baseline exactly once."""
    from kacobench.evaluation.l3.whisper_asr_formal import whisper_asr_baseline

    model = case_input["module"]
    encoder = model.model.encoder.layers
    decoder = model.model.decoder.layers
    if len(encoder) != ENCODER_LAYERS or len(decoder) != DECODER_LAYERS:
        raise RuntimeError("A1 Whisper eligible layer counts changed")
    selected_encoder = set(ENCODER_SELECTED)
    selected_decoder = set(DECODER_SELECTED)
    captures = {
        "encoder": {rank: _new_record() for rank in ENCODER_SELECTED},
        "decoder": {rank: _new_record() for rank in DECODER_SELECTED},
    }
    layer_counts = {"encoder": [0] * ENCODER_LAYERS, "decoder": [0] * DECODER_LAYERS}
    first_execution_order: list[str] = []
    handles = []

    def install(stack: str, rank: int, layer: Any, selected: bool) -> None:
        records = captures[stack].get(rank)

        def layer_pre(
            _module: Any, args: tuple[Any, ...], _kwargs: Mapping[str, Any]
        ) -> None:
            if layer_counts[stack][rank] == 0:
                first_execution_order.append(f"{stack}.{rank}")
            layer_counts[stack][rank] += 1
            if selected:
                records["layer_input"].append(_cpu(args[0]))

        def layer_post(
            _module: Any,
            _args: tuple[Any, ...],
            _kwargs: Mapping[str, Any],
            output: Any,
        ) -> None:
            if selected:
                records["layer_output"].append(_cpu(_tensor(output)))

        handles.append(layer.register_forward_pre_hook(layer_pre, with_kwargs=True))
        handles.append(layer.register_forward_hook(layer_post, with_kwargs=True))
        if not selected:
            return

        self_attn = layer.self_attn
        for name in ("q", "k", "v"):
            projection = getattr(self_attn, f"{name}_proj")

            def projection_hook(
                _module: Any,
                _args: tuple[Any, ...],
                output: Any,
                *,
                key: str = name,
            ) -> None:
                records[key].append(_cpu(_tensor(output)))

            handles.append(projection.register_forward_hook(projection_hook))

        def context_pre(_module: Any, args: tuple[Any, ...]) -> None:
            records["context"].append(_cpu(args[0]))

        def attention_post(
            _module: Any,
            _args: tuple[Any, ...],
            _kwargs: Mapping[str, Any],
            output: Any,
        ) -> None:
            records["attention_output"].append(_cpu(_tensor(output)))

        handles.append(self_attn.out_proj.register_forward_pre_hook(context_pre))
        handles.append(
            self_attn.register_forward_hook(attention_post, with_kwargs=True)
        )

        def ffn_pre(_module: Any, args: tuple[Any, ...]) -> None:
            records["ffn_input"].append(_cpu(args[0]))

        def ffn_post(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
            records["ffn_output"].append(_cpu(_tensor(output)))

        handles.append(layer.fc1.register_forward_pre_hook(ffn_pre))
        handles.append(layer.fc2.register_forward_hook(ffn_post))

        if stack == "decoder":
            cross = layer.encoder_attn

            def cross_norm_pre(_module: Any, args: tuple[Any, ...]) -> None:
                records["cross_norm_input"].append(_cpu(args[0]))

            handles.append(
                layer.encoder_attn_layer_norm.register_forward_pre_hook(cross_norm_pre)
            )
            for name in ("q", "k", "v"):
                projection = getattr(cross, f"{name}_proj")

                def cross_projection_hook(
                    _module: Any,
                    _args: tuple[Any, ...],
                    output: Any,
                    *,
                    key: str = name,
                ) -> None:
                    records[f"cross_{key}"].append(_cpu(_tensor(output)))

                handles.append(projection.register_forward_hook(cross_projection_hook))

            def cross_context_pre(_module: Any, args: tuple[Any, ...]) -> None:
                records["cross_context"].append(_cpu(args[0]))

            def cross_post(
                _module: Any,
                _args: tuple[Any, ...],
                _kwargs: Mapping[str, Any],
                output: Any,
            ) -> None:
                records["cross_output"].append(_cpu(_tensor(output)))

            handles.append(cross.out_proj.register_forward_pre_hook(cross_context_pre))
            handles.append(cross.register_forward_hook(cross_post, with_kwargs=True))

    for rank, layer in enumerate(encoder):
        install("encoder", rank, layer, rank in selected_encoder)
    for rank, layer in enumerate(decoder):
        install("decoder", rank, layer, rank in selected_decoder)

    entered_autocast = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            whisper_asr_baseline(case_input)
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast or torch.is_autocast_enabled():
        raise RuntimeError("A1 final L3 forward unexpectedly used ambient autocast")
    if layer_counts["encoder"] != [1] * ENCODER_LAYERS:
        raise RuntimeError(
            f"A1 encoder execution counts changed: {layer_counts['encoder']}"
        )
    decoder_calls = layer_counts["decoder"][0]
    if decoder_calls < 2 or layer_counts["decoder"] != [decoder_calls] * DECODER_LAYERS:
        raise RuntimeError(
            f"A1 decoder execution counts changed: {layer_counts['decoder']}"
        )
    expected_first = [f"encoder.{i}" for i in range(ENCODER_LAYERS)] + [
        f"decoder.{i}" for i in range(DECODER_LAYERS)
    ]
    if first_execution_order != expected_first:
        raise RuntimeError("A1 first-execution module order changed")
    for rank in ENCODER_SELECTED:
        record = captures["encoder"][rank]
        expected = {
            "layer_input": 1,
            "layer_output": 1,
            "q": 1,
            "k": 1,
            "v": 1,
            "context": 1,
            "attention_output": 1,
            "ffn_input": 1,
            "ffn_output": 1,
            "cross_norm_input": 0,
            "cross_q": 0,
            "cross_k": 0,
            "cross_v": 0,
            "cross_context": 0,
            "cross_output": 0,
        }
        if {name: len(values) for name, values in record.items()} != expected:
            raise RuntimeError(f"A1 encoder capture incomplete at rank {rank}")
    for rank in DECODER_SELECTED:
        record = captures["decoder"][rank]
        counts = {name: len(values) for name, values in record.items()}
        for name in (
            "layer_input",
            "layer_output",
            "q",
            "k",
            "v",
            "context",
            "attention_output",
            "ffn_input",
            "ffn_output",
            "cross_norm_input",
            "cross_q",
            "cross_context",
            "cross_output",
        ):
            if counts[name] != decoder_calls:
                raise RuntimeError(
                    f"A1 decoder {name} capture count changed at rank {rank}: {counts}"
                )
        if counts["cross_k"] != 1 or counts["cross_v"] != 1:
            raise RuntimeError(
                "A1 fixed cross-attention K/V were not computed exactly once"
            )
    parameter_dtypes = sorted({_dtype(parameter) for parameter in model.parameters()})
    captured_dtypes = sorted(
        {
            _dtype(tensor)
            for stack in captures.values()
            for record in stack.values()
            for values in record.values()
            for tensor in values
        }
    )
    if parameter_dtypes != ["float16"] or captured_dtypes != ["float16"]:
        raise RuntimeError(
            f"A1 final phase precision changed: parameters={parameter_dtypes}, "
            f"boundaries={captured_dtypes}"
        )
    return captures


def _weights_ffn(layer: Any) -> dict[str, torch.Tensor]:
    return {
        "in_weight": _cpu(layer.fc1.weight),
        "in_bias": _cpu(layer.fc1.bias),
        "out_weight": _cpu(layer.fc2.weight),
        "out_bias": _cpu(layer.fc2.bias),
    }


def _weights_encoder_mha(layer: Any) -> dict[str, torch.Tensor]:
    attention = layer.self_attn
    if attention.k_proj.bias is not None:
        raise RuntimeError("A1 encoder key projection unexpectedly has bias")
    return {
        "norm_weight": _cpu(layer.self_attn_layer_norm.weight),
        "norm_bias": _cpu(layer.self_attn_layer_norm.bias),
        "q_weight": _cpu(attention.q_proj.weight),
        "q_bias": _cpu(attention.q_proj.bias),
        "k_weight": _cpu(attention.k_proj.weight),
        "v_weight": _cpu(attention.v_proj.weight),
        "v_bias": _cpu(attention.v_proj.bias),
        "out_weight": _cpu(attention.out_proj.weight),
        "out_bias": _cpu(attention.out_proj.bias),
    }


def _weights_encoder_layer(layer: Any) -> dict[str, torch.Tensor]:
    attention = _weights_encoder_mha(layer)
    return {
        "norm_weights": torch.stack(
            (attention.pop("norm_weight"), _cpu(layer.final_layer_norm.weight))
        ),
        "norm_biases": torch.stack(
            (attention.pop("norm_bias"), _cpu(layer.final_layer_norm.bias))
        ),
        "q_weight": attention.pop("q_weight"),
        "q_bias": attention.pop("q_bias"),
        "k_weight": attention.pop("k_weight"),
        "v_weight": attention.pop("v_weight"),
        "v_bias": attention.pop("v_bias"),
        "attn_out": attention.pop("out_weight"),
        "attn_out_bias": attention.pop("out_bias"),
        "ff_in": _cpu(layer.fc1.weight),
        "ff_in_bias": _cpu(layer.fc1.bias),
        "ff_out": _cpu(layer.fc2.weight),
        "ff_out_bias": _cpu(layer.fc2.bias),
    }


def _weights_decoder_self(layer: Any) -> dict[str, torch.Tensor]:
    attention = layer.self_attn
    if attention.k_proj.bias is not None:
        raise RuntimeError("A1 decoder key projection unexpectedly has bias")
    return {
        "norm_weight": _cpu(layer.self_attn_layer_norm.weight),
        "norm_bias": _cpu(layer.self_attn_layer_norm.bias),
        "q_weight": _cpu(attention.q_proj.weight),
        "q_bias": _cpu(attention.q_proj.bias),
        "k_weight": _cpu(attention.k_proj.weight),
        "v_weight": _cpu(attention.v_proj.weight),
        "v_bias": _cpu(attention.v_proj.bias),
        "o_weight": _cpu(attention.out_proj.weight),
        "o_bias": _cpu(attention.out_proj.bias),
    }


def _weights_cross(layer: Any) -> dict[str, torch.Tensor]:
    attention = layer.encoder_attn
    if attention.k_proj.bias is not None:
        raise RuntimeError("A1 cross-attention key projection unexpectedly has bias")
    return {
        "norm_weight": _cpu(layer.encoder_attn_layer_norm.weight),
        "norm_bias": _cpu(layer.encoder_attn_layer_norm.bias),
        "q_weight": _cpu(attention.q_proj.weight),
        "q_bias": _cpu(attention.q_proj.bias),
        "o_weight": _cpu(attention.out_proj.weight),
        "o_bias": _cpu(attention.out_proj.bias),
    }


def _precision(
    *,
    weights: Mapping[str, torch.Tensor] | None,
    activations: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None,
) -> dict[str, Any]:
    role_maps: dict[str, Mapping[str, torch.Tensor]] = {"activations": activations}
    if weights is not None:
        role_maps["weights"] = weights
    if states is not None:
        role_maps["states"] = states
    value = build_phase_precision_context(
        role_maps,
        slot=SLOT,
        checkpoint=MODEL_ID,
        revision=REVISION,
        workload=WORKLOAD,
        phase=PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    value["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: _dtype(tensor) for name, tensor in sorted(activations.items())
            },
        },
    }
    return value


def _attention_core_output(ci: Mapping[str, Any], *, causal: bool) -> torch.Tensor:
    q, k, v = ci["q"], ci["k"], ci["v"]
    scores = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if causal and q.shape[2] > 1:
        q_positions = torch.arange(q.shape[2], device=q.device).unsqueeze(-1)
        k_positions = torch.arange(k.shape[2], device=q.device).unsqueeze(0)
        scores = scores.masked_fill(
            ~(k_positions <= q_positions).view(1, 1, q.shape[2], k.shape[2]),
            torch.finfo(scores.dtype).min,
        )
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def _build_all_packages(
    *,
    model: Any,
    captures: Mapping[str, Any],
    output_root: Path,
) -> None:
    specs = {(row["case_id"], row["input_id"]): row for row in PACKAGE_SPECS}

    def finish(
        *,
        key: tuple[str, str],
        weights: Any,
        activations: Any,
        states: Any,
        scalars: Mapping[str, Any],
        precision: Mapping[str, Any],
        parity: list[bool],
    ) -> None:
        # A boundary whose frozen L2 equation disagrees with the source module
        # is not serialized.
        if not all(parity):
            return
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

    roles = DEPTH_ROLES

    # Encoder prepared-QKV core.
    activations = {}
    precision = {}
    parity = []
    for role, rank in zip(roles, ENCODER_SELECTED, strict=True):
        record = captures["encoder"][rank]
        q, k, v = (_projection_heads(record[name][0]) for name in ("q", "k", "v"))
        current = {
            "q": q,
            "k": k,
            "v": v,
            "additive_bias": torch.zeros((1, 1, 1, 1), dtype=q.dtype),
        }
        predicted = pairwise_output(
            {"operation": "bidirectional_self_attention"},
            {
                **{k: v.cuda() for k, v in current.items()},
                "operation": "bidirectional_self_attention",
            },
            torch.float16,
        )
        official = _projection_heads(record["context"][0])
        parity.append(_similarity(predicted, official)["pass"])
        activations[role] = current
        precision[role] = _precision(weights=None, activations=current, states=None)
    finish(
        key=("bidirectional_self_attention", "plain_encode"),
        weights=None,
        activations=activations,
        states=None,
        scalars={"operation": "bidirectional_self_attention"},
        precision=precision,
        parity=parity,
    )

    # Encoder projected pre-norm attention module.
    weights = {}
    activations = {}
    precision = {}
    parity = []
    for role, rank in zip(roles, ENCODER_SELECTED, strict=True):
        layer = model.model.encoder.layers[rank]
        record = captures["encoder"][rank]
        w = _weights_encoder_mha(layer)
        a = {
            "hidden": record["layer_input"][0],
            "additive_bias": torch.zeros((1, 1, 1, 1), dtype=torch.float16),
        }
        ci = {
            **w,
            **a,
            "heads": HEADS,
            "norm_eps": float(layer.self_attn_layer_norm.eps),
            "operation": "prenorm_bidirectional_mha_separate_qkv_key_bias_free",
        }
        predicted = pairwise_output(
            {"operation": ci["operation"]},
            {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in ci.items()},
            torch.float16,
        )
        parity.append(_similarity(predicted, record["attention_output"][0])["pass"])
        weights[role] = w
        activations[role] = a
        precision[role] = _precision(weights=w, activations=a, states=None)
    finish(
        key=("prenorm_bidirectional_mha", "separate_qkv_key_bias_free"),
        weights=weights,
        activations=activations,
        states=None,
        scalars={
            "heads": HEADS,
            "norm_eps": float(model.model.encoder.layers[0].self_attn_layer_norm.eps),
            "operation": "prenorm_bidirectional_mha_separate_qkv_key_bias_free",
        },
        precision=precision,
        parity=parity,
    )

    # Full encoder layer.
    weights = {}
    activations = {}
    precision = {}
    parity = []
    for role, rank in zip(roles, ENCODER_SELECTED, strict=True):
        layer = model.model.encoder.layers[rank]
        record = captures["encoder"][rank]
        w = _weights_encoder_layer(layer)
        a = {
            "x": record["layer_input"][0],
            "additive_bias": torch.zeros((1, 1, 1, 1), dtype=torch.float16),
        }
        ci = {
            **w,
            **a,
            "heads": HEADS,
            "norm_eps": float(layer.self_attn_layer_norm.eps),
            "compute_dtype_policy": "source_dtype",
            "fp16_safety_clamp": True,
            "operation": "prenorm_gelu_encoder_layer_separate_qkv_key_bias_free",
        }
        predicted = structural_output(
            {"operation": ci["operation"]},
            {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in ci.items()},
            torch.float16,
        )
        parity.append(_similarity(predicted, record["layer_output"][0])["pass"])
        weights[role] = w
        activations[role] = a
        precision[role] = _precision(weights=w, activations=a, states=None)
    finish(
        key=("prenorm_gelu_encoder_layer", "separate_qkv_key_bias_free"),
        weights=weights,
        activations=activations,
        states=None,
        scalars={
            "heads": HEADS,
            "norm_eps": float(model.model.encoder.layers[0].self_attn_layer_norm.eps),
            "compute_dtype_policy": "source_dtype",
            "fp16_safety_clamp": True,
            "operation": "prenorm_gelu_encoder_layer_separate_qkv_key_bias_free",
        },
        precision=precision,
        parity=parity,
    )

    # Unified encoder+decoder exact-GELU FFN list.  The encoder and decoder
    # implement the same biased Linear -> exact GELU -> biased Linear boundary,
    # so one list in first-execution order covers both stacks.
    weights = {}
    activations = {}
    precision = {}
    parity = []
    for role, rank in zip(roles, FFN_SELECTED, strict=True):
        stack = "encoder" if rank < ENCODER_LAYERS else "decoder"
        layer_rank = rank if stack == "encoder" else rank - ENCODER_LAYERS
        layer = getattr(model.model, stack).layers[layer_rank]
        record = captures[stack][layer_rank]
        w = _weights_ffn(layer)
        a = {"x": record["ffn_input"][0]}
        ci = {**w, **a, "activation_variant": "exact", "operation": "gelu_feed_forward"}
        predicted = positionwise_output(
            {"operation": "gelu_feed_forward"},
            {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in ci.items()},
            torch.float16,
        )
        parity.append(_similarity(predicted, record["ffn_output"][0])["pass"])
        weights[role] = w
        activations[role] = a
        precision[role] = _precision(weights=w, activations=a, states=None)
    finish(
        key=("gelu_feed_forward", "exact_gelu"),
        weights=weights,
        activations=activations,
        states=None,
        scalars={"activation_variant": "exact", "operation": "gelu_feed_forward"},
        precision=precision,
        parity=parity,
    )

    def decoder_core(call_selector: str, key: tuple[str, str]) -> None:
        activations = {}
        precision = {}
        parity = []
        for role, rank in zip(roles, DECODER_SELECTED, strict=True):
            record = captures["decoder"][rank]
            call = (
                0
                if call_selector == "prefill"
                else (1 if call_selector == "short" else len(record["q"]) - 1)
            )
            q = _projection_heads(record["q"][call])
            k_parts = [_projection_heads(value) for value in record["k"][: call + 1]]
            v_parts = [_projection_heads(value) for value in record["v"][: call + 1]]
            k = torch.cat(k_parts, dim=2)
            v = torch.cat(v_parts, dim=2)
            a = {"q": q, "k": k, "v": v}
            predicted = _attention_core_output(
                {name: tensor.cuda() for name, tensor in a.items()}, causal=True
            )
            official = _projection_heads(record["context"][call])
            parity.append(_similarity(predicted, official)["pass"])
            activations[role] = a
            precision[role] = _precision(weights=None, activations=a, states=None)
        finish(
            key=key,
            weights=None,
            activations=activations,
            states=None,
            scalars={"operation": specs[key]["operation"]},
            precision=precision,
            parity=parity,
        )

    decoder_core("prefill", ("multi_head_prefill", "causal_sequence"))
    decoder_core("short", ("multi_head_decode", "short_kv"))
    decoder_core("long", ("multi_head_decode", "long_kv"))

    # Stateful projected decoder self-attention at the first single-token step.
    weights = {}
    activations = {}
    states = {}
    precision = {}
    parity = []
    for role, rank in zip(roles, DECODER_SELECTED, strict=True):
        layer = model.model.decoder.layers[rank]
        record = captures["decoder"][rank]
        call = 1
        w = _weights_decoder_self(layer)
        a = {"hidden": record["layer_input"][call]}
        prior_k = torch.cat(
            [_projection_heads(value) for value in record["k"][:call]], dim=2
        )
        prior_v = torch.cat(
            [_projection_heads(value) for value in record["v"][:call]], dim=2
        )
        s = {"prior_k": prior_k, "prior_v": prior_v}
        ci = {
            **w,
            **a,
            **s,
            "heads": HEADS,
            "kv_heads": HEADS,
            "attention_scale": HEAD_DIM**-0.5,
            "norm_eps": float(layer.self_attn_layer_norm.eps),
            "operation": "projected_mha_decode_cache_update_key_bias_free",
        }
        predicted = pairwise_output(
            {"operation": ci["operation"]},
            {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in ci.items()},
            torch.float16,
        )
        updated_k = torch.cat((prior_k, _projection_heads(record["k"][call])), dim=2)
        updated_v = torch.cat((prior_v, _projection_heads(record["v"][call])), dim=2)
        official = torch.cat(
            (
                record["attention_output"][call].reshape(-1),
                updated_k.reshape(-1),
                updated_v.reshape(-1),
            )
        ).to(torch.float16)
        parity.append(_similarity(predicted, official)["pass"])
        weights[role] = w
        activations[role] = a
        states[role] = s
        precision[role] = _precision(weights=w, activations=a, states=s)
    finish(
        key=("projected_mha_decode_cache_update", "separate_qkv_key_bias_free"),
        weights=weights,
        activations=activations,
        states=states,
        scalars={
            "heads": HEADS,
            "kv_heads": HEADS,
            "attention_scale": HEAD_DIM**-0.5,
            "norm_eps": float(model.model.decoder.layers[0].self_attn_layer_norm.eps),
            "operation": "projected_mha_decode_cache_update_key_bias_free",
        },
        precision=precision,
        parity=parity,
    )

    # Cross-attention reuse after its fixed encoder K/V have been initialized.
    weights = {}
    activations = {}
    states = {}
    precision = {}
    parity = []
    for role, rank in zip(roles, DECODER_SELECTED, strict=True):
        layer = model.model.decoder.layers[rank]
        record = captures["decoder"][rank]
        call = 1
        w = _weights_cross(layer)
        a = {"decoder_hidden": record["cross_norm_input"][call]}
        s = {
            "encoder_k": _projection_heads(record["cross_k"][0]),
            "encoder_v": _projection_heads(record["cross_v"][0]),
        }
        ci = {
            **w,
            **a,
            **s,
            "heads": HEADS,
            "attention_scale": HEAD_DIM**-0.5,
            "norm_eps": float(layer.encoder_attn_layer_norm.eps),
            "operation": "cross_attention_fixed_kv_reuse",
        }
        predicted = pairwise_output(
            {"operation": ci["operation"]},
            {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in ci.items()},
            torch.float16,
        )
        parity.append(_similarity(predicted, record["cross_output"][call])["pass"])
        weights[role] = w
        activations[role] = a
        states[role] = s
        precision[role] = _precision(weights=w, activations=a, states=s)
    finish(
        key=("cross_attention_fixed_kv_reuse", "encoder_memory"),
        weights=weights,
        activations=activations,
        states=states,
        scalars={
            "heads": HEADS,
            "attention_scale": HEAD_DIM**-0.5,
            "norm_eps": float(
                model.model.decoder.layers[0].encoder_attn_layer_norm.eps
            ),
            "operation": "cross_attention_fixed_kv_reuse",
        },
        precision=precision,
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
        raise SystemExit("A1 L2 panel capture requires CUDA")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if (
        meta.get("slot") != SLOT
        or meta.get("reference_dtype") != "fp16"
        or meta.get("model_recipe", {}).get("model") != MODEL_ID
        or meta.get("model_recipe", {}).get("revision") != REVISION
        or meta.get("model_recipe", {}).get("dtype") != "fp16"
    ):
        raise RuntimeError("A1 final L3 meta identity or precision differs")
    asset = meta["eval"]["dataset_asset"]
    if (
        asset.get("dataset_key") != DATASET_KEY
        or meta["eval"]["protocol"]["generation"].get("max_new_tokens") != 444
    ):
        raise RuntimeError("A1 final L3 workload identity differs")
    model_file = checkpoint_root / MODEL_FILE
    if not model_file.is_file() or model_file.stat().st_size != MODEL_BYTES:
        raise FileNotFoundError(model_file)
    for name in SNAPSHOT_FILES:
        path = checkpoint_root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"A1 snapshot member is missing or empty: {name}")
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    from kacobench import asset_paths

    asset_paths.pin_hf_snapshot(checkpoint_root, MODEL_ID, REVISION)
    from kacobench.evaluation.l3.whisper_asr_formal import (
        DATASET_TASK,
        _prepared_audio,
        build_whisper_asr_case_input,
        load_whisper_eval_helper,
        load_whisper_librispeech_examples,
    )

    helper = load_whisper_eval_helper(meta["model_recipe"], allow_download=False)
    case_input = build_whisper_asr_case_input(
        meta,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    examples = load_whisper_librispeech_examples(meta, max_examples=500)
    indexed_examples = list(enumerate(examples[DATASET_TASK]))
    # Rank by input-side audio length (longest first); ties keep the lowest
    # physical row index.
    ranked_examples = sorted(
        indexed_examples,
        key=lambda item: (
            -int(item[1]["_frozen_audio"]["num_samples"]),
            int(item[0]),
        ),
    )
    _selection_index, (_row_index, example) = select_materialization_item(
        ranked_examples
    )
    tensors = _prepared_audio(
        example,
        helper,
        device="cuda",
        feature_size=int(case_input["feature_size"]),
        dtype=case_input["_dtype"],
    )
    case_input.update(tensors)
    case_input["attention_mask"] = tensors.get("attention_mask")
    captures = _capture_final_l3(case_input)
    _build_all_packages(
        model=case_input["module"],
        captures=captures,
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
