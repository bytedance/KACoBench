# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Readable per-tensor symmetric INT8 reference for projected_rope_separate_qkv_decode_cache_update.

Quantizes each floating-point input tensor once at the public boundary using one
per-tensor symmetric scale, dequantizes to float32, runs the operation in float32,
and returns the flat BF16 output tensor required by the case contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequant(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize then dequantize to float32.

    Uses round-to-nearest ties-to-even (torch.round default) and clamps to [-127, 127]
    so the -128 code is unused. All-zero tensors use scale=1.0.
    """
    tf32 = t.to(torch.float32)
    if not torch.isfinite(tf32).all():
        raise ValueError("non-finite values in quantized tensor")
    amax = tf32.abs().max()
    if amax == 0.0:
        return tf32  # scale = 1.0, all zeros round to zero
    scale = amax / 127.0
    q = torch.clamp(torch.round(tf32 / scale), -127.0, 127.0)
    return q * scale


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    var = xf.square().mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    return normed * weight.to(torch.float32)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


def _partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rot = _rope(
        x[..., :rotary_dim].to(torch.float32),
        cos.to(torch.float32),
        sin.to(torch.float32),
    )
    return torch.cat([rot, x[..., rotary_dim:].to(torch.float32)], dim=-1)


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # All quantization is done at the run() boundary so weights and activations
        # are handled uniformly. build() is a no-op.
        pass

    def forward(self, case_input):
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        eps = float(case_input["norm_eps"])
        scale = float(case_input["attention_scale"])

        # Quantize/dequantize each floating-point operand at the public boundary.
        hidden = _quantize_dequant(case_input["hidden"])  # (1,1,3072)
        q_w = _quantize_dequant(case_input["q_weight"])  # (4096,3072)
        k_w = _quantize_dequant(case_input["k_weight"])  # (1024,3072)
        v_w = _quantize_dequant(case_input["v_weight"])  # (1024,3072)
        o_w = _quantize_dequant(case_input["o_weight"])  # (3072,4096)
        n_w = _quantize_dequant(case_input["norm_weight"])  # (3072,)
        prior_k = _quantize_dequant(case_input["prior_k"])  # (1,8,435,128)
        prior_v = _quantize_dequant(case_input["prior_v"])  # (1,8,435,128)
        rope_cos = _quantize_dequant(case_input["rope_cos"])  # (1,128)
        rope_sin = _quantize_dequant(case_input["rope_sin"])  # (1,128)

        B, S, _ = hidden.shape
        q_dim = q_w.shape[0] // heads  # 4096 / 32 = 128
        kv_dim = k_w.shape[0] // kv_heads  # 1024 / 8 = 128

        # RMSNorm.
        normed = _rms_norm(hidden, n_w, eps)

        # Linear projections (no bias), float32 matmul.
        q = F.linear(normed, q_w)
        k = F.linear(normed, k_w)
        v = F.linear(normed, v_w)

        # Reshape to (B, H, S, D) and transpose to (B, H, S, D) via view+transpose.
        q = q.view(B, S, heads, q_dim).transpose(1, 2).to(torch.float32)  # (1,32,1,128)
        k = (
            k.view(B, S, kv_heads, kv_dim).transpose(1, 2).to(torch.float32)
        )  # (1,8,1,128)
        v = (
            v.view(B, S, kv_heads, kv_dim).transpose(1, 2).to(torch.float32)
        )  # (1,8,1,128)

        # Partial RoPE applied to the full head_dim (rope_cos covers 128 = head_dim).
        cos = rope_cos.view(1, 1, S, -1).to(torch.float32)
        sin = rope_sin.view(1, 1, S, -1).to(torch.float32)
        q = _partial_rope(q, cos, sin)
        k = _partial_rope(k, cos, sin)

        # Update KV cache: append new token along sequence dim.
        updated_k = torch.cat([prior_k.to(torch.float32), k], dim=2)  # (1,8,436,128)
        updated_v = torch.cat([prior_v.to(torch.float32), v], dim=2)  # (1,8,436,128)

        # GQA: repeat KV heads to match Q heads.
        repeat = heads // kv_heads
        keys = updated_k.repeat_interleave(repeat, dim=1)  # (1,32,436,128)
        values = updated_v.repeat_interleave(repeat, dim=1)  # (1,32,436,128)

        # Attention in float32: QK^T * scale, softmax, * V. (decode: no causal mask, S_q=1).
        scores = torch.matmul(q, keys.transpose(-1, -2)) * scale  # (1,32,1,436)
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, values)  # (1,32,1,128)

        # Merge heads and project out.
        merged = context.transpose(1, 2).reshape(B, S, -1)  # (1,1,4096)
        branch = F.linear(merged, o_w)  # (1,1,3072)

        # Output is the flat concatenation of branch, updated_k, updated_v in BF16,
        # matching the reference contract.
        out = torch.cat(
            [
                branch.reshape(-1),
                updated_k.reshape(-1),
                updated_v.reshape(-1),
            ]
        ).to(torch.bfloat16)
        return out


SOLUTION = Solution
