# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""SeamlessM4T-v2 fixed-K/V cross-attention plus ReLU decoder branch."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
import torch.nn.functional as F


CROSS_ATTENTION_DECODER_KEYS = frozenset(
    {
        "decoder_x",
        "encoder_k",
        "encoder_v",
        "cross_norm_weight",
        "cross_norm_bias",
        "q_weight",
        "q_bias",
        "o_weight",
        "o_bias",
        "ff_norm_weight",
        "ff_norm_bias",
        "ff_in_weight",
        "ff_in_bias",
        "ff_out_weight",
        "ff_out_bias",
        "heads",
        "d_kv",
        "norm_eps",
        "attention_scale",
        "operation",
    }
)


def _finite_fp32_tensor(
    case_input: Mapping[str, Any], name: str, *, shape: tuple[int, ...]
) -> torch.Tensor:
    value = case_input.get(name)
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
        actual = None if not isinstance(value, torch.Tensor) else tuple(value.shape)
        raise ValueError(f"{name} must have shape {shape}, got {actual}")
    if value.dtype != torch.float32:
        raise ValueError(f"{name} must have dtype float32")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains NaN or infinity")
    return value


def validate_cross_attention_decoder_input(
    case_input: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    if set(case_input) != CROSS_ATTENTION_DECODER_KEYS:
        raise ValueError(
            "cross-attention decoder ABI mismatch: "
            f"missing={sorted(CROSS_ATTENTION_DECODER_KEYS - set(case_input))}, "
            f"extra={sorted(set(case_input) - CROSS_ATTENTION_DECODER_KEYS)}"
        )
    if case_input.get("operation") != "cross_attention_decoder_block_delta":
        raise ValueError("operation must be 'cross_attention_decoder_block_delta'")
    heads = int(case_input["heads"])
    d_kv = int(case_input["d_kv"])
    eps = float(case_input["norm_eps"])
    attention_scale = float(case_input["attention_scale"])
    if (
        heads < 1
        or d_kv < 1
        or not (eps > 0.0)
        or not (attention_scale > 0.0 and math.isfinite(attention_scale))
    ):
        raise ValueError("heads, d_kv, norm_eps, and attention_scale must be positive")
    decoder_x = case_input.get("decoder_x")
    encoder_k = case_input.get("encoder_k")
    encoder_v = case_input.get("encoder_v")
    if not isinstance(decoder_x, torch.Tensor) or decoder_x.ndim != 3:
        raise ValueError("decoder_x must have shape [B,Q,D]")
    if not isinstance(encoder_k, torch.Tensor) or encoder_k.ndim != 4:
        raise ValueError("encoder_k must have shape [B,H,M,d]")
    if not isinstance(encoder_v, torch.Tensor) or encoder_v.shape != encoder_k.shape:
        raise ValueError("encoder_v must match encoder_k")
    if decoder_x.shape[0] != encoder_k.shape[0]:
        raise ValueError("decoder_x and fixed encoder K/V batch sizes must match")
    if decoder_x.shape[1] < 1 or encoder_k.shape[2] < 1:
        raise ValueError("query and memory lengths must be positive")
    hidden = int(decoder_x.shape[2])
    if tuple(encoder_k.shape[1::2]) != (heads, d_kv) or heads * d_kv != hidden:
        raise ValueError("cross-attention hidden/head geometry is invalid")
    wi = case_input.get("ff_in_weight")
    if not isinstance(wi, torch.Tensor) or wi.ndim != 2 or wi.shape[1] != hidden:
        raise ValueError("ff_in_weight must have shape [intermediate, hidden]")
    intermediate = int(wi.shape[0])
    shapes = {
        "decoder_x": tuple(decoder_x.shape),
        "encoder_k": tuple(encoder_k.shape),
        "encoder_v": tuple(encoder_v.shape),
        "cross_norm_weight": (hidden,),
        "cross_norm_bias": (hidden,),
        "q_weight": (hidden, hidden),
        "q_bias": (hidden,),
        "o_weight": (hidden, hidden),
        "o_bias": (hidden,),
        "ff_norm_weight": (hidden,),
        "ff_norm_bias": (hidden,),
        "ff_in_weight": (intermediate, hidden),
        "ff_in_bias": (intermediate,),
        "ff_out_weight": (hidden, intermediate),
        "ff_out_bias": (hidden,),
    }
    tensors = {
        name: _finite_fp32_tensor(case_input, name, shape=shape)
        for name, shape in shapes.items()
    }
    if any(value.device != decoder_x.device for value in tensors.values()):
        raise ValueError("all cross-attention decoder tensors must share one device")
    return tensors


def _cross_attention_decoder_block_delta(
    case_input: Mapping[str, Any], *, dtype: torch.dtype
) -> torch.Tensor:
    if dtype != torch.float32:
        raise ValueError(
            "cross_attention_decoder_block_delta has a frozen FP32 contract"
        )
    tensors = validate_cross_attention_decoder_input(case_input)
    x = tensors["decoder_x"]
    batch, query_len, hidden = x.shape
    heads = int(case_input["heads"])
    d_kv = int(case_input["d_kv"])
    eps = float(case_input["norm_eps"])

    normalized = F.layer_norm(
        x,
        (hidden,),
        tensors["cross_norm_weight"],
        tensors["cross_norm_bias"],
        eps,
    )
    q = (
        F.linear(normalized, tensors["q_weight"], tensors["q_bias"])
        .view(batch, query_len, heads, d_kv)
        .transpose(1, 2)
    )
    q = q * float(case_input["attention_scale"])
    scores = torch.matmul(q, tensors["encoder_k"].transpose(2, 3))
    probabilities = F.softmax(scores.float(), dim=-1).type_as(scores)
    attended = (
        torch.matmul(probabilities, tensors["encoder_v"]).transpose(1, 2).contiguous()
    )
    attended = attended.view(batch, query_len, hidden)
    cross_update = F.linear(attended, tensors["o_weight"], tensors["o_bias"])
    after_cross = x + cross_update

    ff_input = F.layer_norm(
        after_cross,
        (hidden,),
        tensors["ff_norm_weight"],
        tensors["ff_norm_bias"],
        eps,
    )
    ff_update = F.linear(
        F.relu(F.linear(ff_input, tensors["ff_in_weight"], tensors["ff_in_bias"])),
        tensors["ff_out_weight"],
        tensors["ff_out_bias"],
    )
    h_out = after_cross + ff_update
    result = h_out - x
    if not bool(torch.isfinite(result).all()):
        raise ValueError("cross-attention decoder output contains NaN or infinity")
    return result


__all__ = [
    "CROSS_ATTENTION_DECODER_KEYS",
    "validate_cross_attention_decoder_input",
]
