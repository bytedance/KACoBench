# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Contract-faithful reference for the frozen Qwen-1.8B layer.

Formal packages replace every tensor and geometry with materialized checkpoint
and workload values.  This module exists so the public ABI preserves packed
QKV, RoPE, cache update and the complete two-residual SwiGLU layer contract.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


PREFILL = "qwen18_decoder_layer_prefill"
DECODE = "qwen18_decoder_layer_decode_cache_update"


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    normalized = x.float() * torch.rsqrt(
        x.float().square().mean(-1, keepdim=True) + eps
    )
    return (normalized * weight.float()).to(x.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Qwen-1.8B full-width split-half RoPE in FP32, restored to Q/K dtype."""
    half = x.shape[-1] // 2
    xf = x.float()
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos.float() + rotated * sin.float()).to(x.dtype)


def qwen18_decoder_layer_output(
    meta: dict[str, Any],
    ci: dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    operation = str(ci.get("operation") or meta.get("operation"))
    if operation not in {PREFILL, DECODE}:
        raise ValueError(f"unsupported Qwen decoder operation: {operation!r}")
    hidden = ci["hidden"].to(dtype)
    normed = _rms_norm(hidden, ci["norm1_weight"].to(dtype), float(ci["norm_eps"]))
    q, k, v = F.linear(
        normed, ci["packed_qkv_weight"].to(dtype), ci["packed_qkv_bias"].to(dtype)
    ).chunk(3, dim=-1)
    heads = int(ci["heads"])
    dim = hidden.shape[-1] // heads
    q, k, v = [
        value.view(value.shape[0], value.shape[1], heads, dim).transpose(1, 2)
        for value in (q, k, v)
    ]
    cos = ci["rope_cos"].float().view(1, 1, hidden.shape[1], dim)
    sin = ci["rope_sin"].float().view(1, 1, hidden.shape[1], dim)
    q, k = _rope(q, cos, sin), _rope(k, cos, sin)
    if operation == DECODE:
        k = torch.cat((ci["prior_k"].to(dtype), k), dim=2)
        v = torch.cat((ci["prior_v"].to(dtype), v), dim=2)
    scores = torch.matmul(q.float(), k.transpose(-1, -2).float()) * float(
        ci["attention_scale"]
    )
    if operation == PREFILL:
        causal = torch.tril(
            torch.ones(q.shape[2], k.shape[2], device=q.device, dtype=torch.bool)
        )
        scores = scores.masked_fill(
            ~causal.view(1, 1, q.shape[2], k.shape[2]), float("-inf")
        )
    probabilities = torch.softmax(scores, dim=-1).to(dtype)
    context = torch.matmul(probabilities, v).transpose(1, 2).reshape_as(hidden)
    attention_update = F.linear(context, ci["attention_out_weight"].to(dtype))
    after_attention = hidden + attention_update
    ffn_input = _rms_norm(
        after_attention, ci["norm2_weight"].to(dtype), float(ci["norm_eps"])
    )
    w1 = F.linear(ffn_input, ci["w1_weight"].to(dtype))
    w2 = F.linear(ffn_input, ci["w2_weight"].to(dtype))
    output = after_attention + F.linear(w1 * F.silu(w2), ci["ffn_out_weight"].to(dtype))
    if operation == DECODE:
        return torch.cat((output.reshape(-1), k.reshape(-1), v.reshape(-1)))
    return output


__all__ = [
    "DECODE",
    "PREFILL",
    "qwen18_decoder_layer_output",
]
