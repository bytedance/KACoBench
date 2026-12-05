# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for
projected_rope_packed_qkv_decode_cache_update.

Per-tensor symmetric INT8 quantization applied once at the public operation
boundary. Computation proceeds on dequantized float32 values and the final
flat bf16 tensor is returned in the shape/dtype required by card.md.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest integer, ties rounded to even (banker's rounding)."""
    # torch.round already implements ties-to-even.
    return torch.round(x)


def _quantize_tensor(t: torch.Tensor):
    """Symmetric per-tensor INT8 quantization.

    Returns (q_int8, scale). For an all-zero tensor scale=1.0 and q=0.
    The -128 code point is unused (clamp to [-127, 127]).
    """
    tf = t.detach().to(torch.float32)
    if not torch.all(torch.isfinite(tf)):
        raise ValueError("non-finite values in tensor to quantize")
    amax = tf.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
        q = torch.zeros_like(tf, dtype=torch.int8)
    else:
        scale = (amax / 127.0).item()
        q = _round_ties_to_even(tf / scale)
        q = q.clamp(-127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x and weight are float32; returns float32."""
    ms = x.square().mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * weight


def _rope_fp32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def _partial_rope_fp32(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotated = _rope_fp32(x[..., :rotary_dim], cos, sin)
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


class Solution:
    solution_id = "int8_packed_qkv_decode"

    def __init__(self, case_context):
        # No persistent state across calls: per-call quantization is the
        # reference-quality INT8 path. build() exists only to satisfy the
        # optional contract.
        return None

    def forward(self, case_input):
        operation = case_input["operation"]
        assert operation == "projected_rope_packed_qkv_decode_cache_update"

        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])

        # --- Pull inputs in original dtypes/devices --------------------------------
        hidden = case_input["hidden"]
        norm_weight = case_input["norm_weight"]
        packed_qkv_weight = case_input["packed_qkv_weight"]
        packed_qkv_bias = case_input["packed_qkv_bias"]
        o_weight = case_input["o_weight"]
        prior_k = case_input["prior_k"]
        prior_v = case_input["prior_v"]
        rope_cos = case_input["rope_cos"]
        rope_sin = case_input["rope_sin"]

        device = hidden.device

        # --- Quantize each floating-point operand once at the op boundary ---------
        # Each operand gets its own per-tensor symmetric scale.
        q_hidden, s_hidden = _quantize_tensor(hidden)
        q_norm_w, s_norm_w = _quantize_tensor(norm_weight)
        q_packed_w, s_packed_w = _quantize_tensor(packed_qkv_weight)
        q_packed_b, s_packed_b = _quantize_tensor(packed_qkv_bias)
        q_o_w, s_o_w = _quantize_tensor(o_weight)
        q_prior_k, s_prior_k = _quantize_tensor(prior_k)
        q_prior_v, s_prior_v = _quantize_tensor(prior_v)
        q_rcos, s_rcos = _quantize_tensor(rope_cos)
        q_rsin, s_rsin = _quantize_tensor(rope_sin)

        # --- Dequantize to float32 for all subsequent arithmetic ------------------
        hidden_f = _dequantize(q_hidden, s_hidden)
        norm_w_f = _dequantize(q_norm_w, s_norm_w)
        packed_w_f = _dequantize(q_packed_w, s_packed_w)
        packed_b_f = _dequantize(q_packed_b, s_packed_b)
        o_w_f = _dequantize(q_o_w, s_o_w)
        prior_k_f = _dequantize(q_prior_k, s_prior_k)
        prior_v_f = _dequantize(q_prior_v, s_prior_v)
        rcos_f = _dequantize(q_rcos, s_rcos)
        rsin_f = _dequantize(q_rsin, s_rsin)

        # --- Core compute (matches frozen reference lines 894-921) ---------------
        # RMSNorm
        normed = _rms_norm_fp32(hidden_f, norm_w_f, norm_eps)

        # Packed biased QKV projection. Note weight layout is [out, in], matching
        # F.linear convention (y = x @ W^T + b).
        qkv = F.linear(normed, packed_w_f, packed_b_f)
        q, k, v = qkv.chunk(3, dim=-1)

        B = hidden_f.shape[0]
        S = hidden_f.shape[1]
        head_dim = q.shape[-1] // heads

        q = q.view(B, S, heads, head_dim).transpose(1, 2)
        k = k.view(B, S, kv_heads, head_dim).transpose(1, 2)
        v = v.view(B, S, kv_heads, head_dim).transpose(1, 2)

        # Full-width split-half RoPE (rotary_dim == head_dim == 128 here, but we
        # infer from rope_cos as the reference does).
        rotary_dim = rcos_f.shape[-1]
        cos_b = rcos_f.view(1, 1, S, rotary_dim)
        sin_b = rsin_f.view(1, 1, S, rotary_dim)
        q = _partial_rope_fp32(q, cos_b, sin_b)
        k = _partial_rope_fp32(k, cos_b, sin_b)

        # Append to cache
        k_upd = torch.cat([prior_k_f, k], dim=2)
        v_upd = torch.cat([prior_v_f, v], dim=2)

        # Attention (single-token decode: q is (B,H,1,D), k_upd is (B,H,T,D);
        # no causal mask needed since the single query attends to all prior+current).
        if kv_heads != heads:
            repeat = heads // kv_heads
            keys = k_upd.repeat_interleave(repeat, dim=1)
            values = v_upd.repeat_interleave(repeat, dim=1)
        else:
            keys = k_upd
            values = v_upd

        scores = torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, values)

        merged = context.transpose(1, 2).reshape(B, S, heads * head_dim)
        branch = F.linear(merged, o_w_f, None)

        # Output is flat bf16: [branch (-1), updated_k (-1), updated_v (-1)]
        out = torch.cat([branch.reshape(-1), k_upd.reshape(-1), v_upd.reshape(-1)]).to(
            torch.bfloat16
        )
        return out


SOLUTION = Solution
