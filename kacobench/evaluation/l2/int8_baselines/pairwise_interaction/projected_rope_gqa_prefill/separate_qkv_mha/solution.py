# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference for projected_rope_separate_qkv_prefill.

Per-tensor symmetric INT8 quantization applied once at the operation boundary:
each floating-point input tensor is quantized to int8 with one scalar scale,
then dequantized back to float32. The native mathematical operation runs in
float32 on the dequantized operands. The final output is cast back to bf16 to
match the contract.
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize-then-dequantize in float32.

    scale = amax / 127  (or 1.0 for an all-zero tensor);
    q     = round_ties_to_even(x / scale), clamped to [-127, 127];
    returns q * scale as float32.
    """
    xf = t.to(torch.float32)
    if not torch.isfinite(xf).all().item():
        raise ValueError("non-finite values in quantized tensor")
    amax = xf.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    return q * scale


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return normed * weight.float()


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def _partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotated = _rope(x[..., :rotary_dim], cos, sin)
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


def _causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """Explicit causal softmax attention in fp32.

    q,k,v: (B, H, S, D). Returns context (B, H, S, D) in fp32.
    """
    S = q.shape[-2]
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    causal = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
    scores = scores.masked_fill(~causal.view(1, 1, S, S), float("-inf"))
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return torch.matmul(probs, v)


class Solution:
    solution_id = "int8_projected_rope_separate_qkv_prefill"

    def __init__(self, case_context):
        pass

    def forward(self, case_input):
        # --- Integer/control metadata: do not quantize.
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])

        # --- Quantize every floating-point operand once at the public boundary.
        hidden_q = _quantize_dequantize(case_input["hidden"])
        norm_w_q = _quantize_dequantize(case_input["norm_weight"])
        q_w_q = _quantize_dequantize(case_input["q_weight"])
        k_w_q = _quantize_dequantize(case_input["k_weight"])
        v_w_q = _quantize_dequantize(case_input["v_weight"])
        o_w_q = _quantize_dequantize(case_input["o_weight"])
        rope_cos_q = _quantize_dequantize(case_input["rope_cos"])
        rope_sin_q = _quantize_dequantize(case_input["rope_sin"])

        # --- Native operation runs in fp32 on dequantized values.
        # RMSNorm
        normed = _rms_norm(hidden_q, norm_w_q, norm_eps)

        # Linear projections (F.linear is x @ W^T + b; here b=None, all bias-free).
        B, S, _ = normed.shape
        head_dim = q_w_q.shape[0] // heads
        q = F.linear(normed, q_w_q, None).view(B, S, heads, head_dim).transpose(1, 2)
        k = F.linear(normed, k_w_q, None).view(B, S, kv_heads, head_dim).transpose(1, 2)
        v = F.linear(normed, v_w_q, None).view(B, S, kv_heads, head_dim).transpose(1, 2)

        # Partial RoPE
        rotary_dim = rope_cos_q.shape[-1]
        cos = rope_cos_q.view(1, 1, S, rotary_dim)
        sin = rope_sin_q.view(1, 1, S, rotary_dim)
        q = _partial_rope(q, cos, sin)
        k = _partial_rope(k, cos, sin)

        # GQA: broadcast K/V to all heads
        repeat = heads // kv_heads
        if repeat > 1:
            keys = k.repeat_interleave(repeat, dim=1)
            values = v.repeat_interleave(repeat, dim=1)
        else:
            keys = k
            values = v

        # Causal scaled dot-product attention
        context = _causal_attention(q, keys, values, attention_scale)

        # Output projection
        merged = context.transpose(1, 2).reshape(B, S, -1)
        branch = F.linear(merged, o_w_q, None)

        # Output contract: bf16
        return branch.to(torch.bfloat16)


SOLUTION = Solution
