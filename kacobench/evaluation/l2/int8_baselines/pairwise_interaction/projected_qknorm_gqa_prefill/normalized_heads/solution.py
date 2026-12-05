# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for projected_qknorm_gqa_prefill / normalized_heads.

Per-tensor symmetric INT8 quantization: each floating-point operand used for numerical
computation is quantized once at the public operation boundary with one scalar scale per
tensor, using round-to-nearest-ties-to-even and the [-127, 127] clamped int8 range.
The dequantized values are then used for the full float32 pipeline.
"""

import torch
import torch.nn.functional as F


def _quantize_tensor(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Symmetric per-tensor INT8 quantization. Returns (int8_tensor, scale).

    scale = amax / 127, where amax = max(abs(t)); scale = 1.0 for all-zero tensors.
    q = clamp(round_ties_to_even(t / scale), -127, 127) as int8.
    """
    assert torch.isfinite(t).all(), "quantize requires finite inputs"
    with torch.no_grad():
        amax = t.abs().max().item()
        if amax == 0.0:
            scale = 1.0
        else:
            scale = amax / 127.0
        q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm on the last dimension, float32."""
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * weight.float()


def _rope_fp32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE (split-half rotate) in float32.

    x:   (B, H, T, D)
    cos: (1, 1, T, D)
    sin: (1, 1, T, D)
    rotary_dim == D (full) for this case.
    """
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class Solution:
    solution_id = "int8_reference"

    def __init__(self, case_context):
        # Pre-quantize the stable weights/constants during untimed build.
        # We requantize fresh in run() for determinism against per-call inputs (hidden, cos, sin).
        # For the quality-reference we do all quantization in run() for simplicity/auditability.
        pass

    def forward(self, case_input):
        device = case_input["hidden"].device
        dtype_out = torch.bfloat16

        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])

        # ---- Step 1: Quantize every floating-point operand at the public boundary ----
        # Each tensor gets one scale; -128 encoding is unused.
        hidden_q, hidden_s = _quantize_tensor(case_input["hidden"])
        q_w_q, q_w_s = _quantize_tensor(case_input["q_weight"])
        k_w_q, k_w_s = _quantize_tensor(case_input["k_weight"])
        v_w_q, v_w_s = _quantize_tensor(case_input["v_weight"])
        o_w_q, o_w_s = _quantize_tensor(case_input["o_weight"])
        q_nw_q, q_nw_s = _quantize_tensor(case_input["q_norm_weight"])
        k_nw_q, k_nw_s = _quantize_tensor(case_input["k_norm_weight"])
        b_nw_q, b_nw_s = _quantize_tensor(case_input["branch_norm_weight"])
        cos_q, cos_s = _quantize_tensor(case_input["rope_cos"])
        sin_q, sin_s = _quantize_tensor(case_input["rope_sin"])

        # ---- Step 2: Dequantize to float32 ----
        hidden = _dequantize(hidden_q, hidden_s)
        q_weight = _dequantize(q_w_q, q_w_s)
        k_weight = _dequantize(k_w_q, k_w_s)
        v_weight = _dequantize(v_w_q, v_w_s)
        o_weight = _dequantize(o_w_q, o_w_s)
        q_norm_weight = _dequantize(q_nw_q, q_nw_s)
        k_norm_weight = _dequantize(k_nw_q, k_nw_s)
        branch_norm_weight = _dequantize(b_nw_q, b_nw_s)
        rope_cos = _dequantize(cos_q, cos_s)
        rope_sin = _dequantize(sin_q, sin_s)

        B, T, _ = hidden.shape
        head_dim = q_norm_weight.numel()  # 64

        # ---- Step 3: Run the reference math in float32 ----

        # Linear projections (bias-free).
        # F.linear(x, W) = x @ W^T; W has shape (out, in).
        q = F.linear(hidden, q_weight)  # (B, T, heads*head_dim)
        k = F.linear(hidden, k_weight)  # (B, T, kv_heads*head_dim)
        v = F.linear(hidden, v_weight)  # (B, T, kv_heads*head_dim)

        q = q.view(B, T, heads, head_dim).transpose(1, 2)  # (B, heads, T, D)
        k = k.view(B, T, kv_heads, head_dim).transpose(1, 2)  # (B, kv_heads, T, D)
        v = v.view(B, T, kv_heads, head_dim).transpose(1, 2)  # (B, kv_heads, T, D)

        # Per-head RMSNorm on Q and K (qknorm).
        q = _rms_norm_fp32(q, q_norm_weight, norm_eps)
        k = _rms_norm_fp32(k, k_norm_weight, norm_eps)

        # RoPE (full, since rotary_dim == head_dim == 64).
        cos_b = rope_cos.view(1, 1, T, head_dim)
        sin_b = rope_sin.view(1, 1, T, head_dim)
        q = _rope_fp32(q, cos_b, sin_b)
        k = _rope_fp32(k, cos_b, sin_b)

        # GQA: expand K/V to match Q heads.
        repeat = heads // kv_heads
        keys = k.repeat_interleave(repeat, dim=1)  # (B, heads, T, D)
        values = v.repeat_interleave(repeat, dim=1)  # (B, heads, T, D)

        # Scores: Q @ K^T * scale
        scores = (
            torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        )  # (B, heads, T, T)

        # Causal mask
        if T > 1:
            causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))
            scores = scores.masked_fill(~causal.view(1, 1, T, T), float("-inf"))

        # Softmax in float32, then matmul with V.
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        context = torch.matmul(probs, values)  # (B, heads, T, D)

        # Merge heads back.
        merged = context.transpose(1, 2).contiguous().view(B, T, heads * head_dim)

        # Output projection.
        branch = F.linear(merged, o_weight)

        # Post-output branch RMSNorm.
        branch = _rms_norm_fp32(branch, branch_norm_weight, norm_eps)

        return branch.to(dtype_out)


SOLUTION = Solution
