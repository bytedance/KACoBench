# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference for prenorm_bidirectional_mha_separate_qkv_all_bias.

Per-tensor symmetric INT8 quantization applied once to each floating-point input
operand at the public operation boundary; all subsequent math runs in float32
on dequantized values. No per-channel/per-token scales, no requantization of
intermediates, no fused kernels or approximations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize.

    - Asserts finite input.
    - scale = amax / 127  (or 1.0 for an all-zero tensor).
    - Round-to-nearest, ties-to-even (torch.round), clamp to [-127, 127].
    - -128 is never used.
    - Returns a float32 tensor with the same shape/device as the input.
    """
    assert t.dtype.is_floating_point, f"expected float tensor, got {t.dtype}"
    assert torch.isfinite(t).all().item(), "non-finite values in quantized tensor"
    work = t.to(torch.float32)
    amax = work.abs().max()
    if amax > 0:
        scale = amax / 127.0
    else:
        scale = torch.tensor(1.0, dtype=torch.float32, device=work.device)
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_prenorm_bidirectional_mha_separate_qkv_all_bias"

    def __init__(self, case_context):
        # No persistent state: quantization happens at the run() boundary so
        # each call's activations get their own per-tensor scale.
        pass

    def forward(self, case_input):
        # --- Discrete / metadata (not quantized) ---
        heads = int(case_input["heads"])
        norm_eps = float(case_input["norm_eps"])

        # --- Quantize every floating-point operand at the public boundary ---
        hidden = _quantize_dequantize(case_input["hidden"])
        additive_bias = _quantize_dequantize(case_input["additive_bias"])
        norm_weight = _quantize_dequantize(case_input["norm_weight"])
        norm_bias = _quantize_dequantize(case_input["norm_bias"])
        q_weight = _quantize_dequantize(case_input["q_weight"])
        q_bias = _quantize_dequantize(case_input["q_bias"])
        k_weight = _quantize_dequantize(case_input["k_weight"])
        k_bias = _quantize_dequantize(case_input["k_bias"])
        v_weight = _quantize_dequantize(case_input["v_weight"])
        v_bias = _quantize_dequantize(case_input["v_bias"])
        out_weight = _quantize_dequantize(case_input["out_weight"])
        out_bias = _quantize_dequantize(case_input["out_bias"])

        # --- Core math in float32 on dequantized values ---
        # Pre-LayerNorm
        x = F.layer_norm(hidden, (hidden.shape[-1],), norm_weight, norm_bias, norm_eps)

        # Separate biased Q/K/V projections
        q = F.linear(x, q_weight, q_bias)
        k = F.linear(x, k_weight, k_bias)
        v = F.linear(x, v_weight, v_bias)

        # Reshape to [B, H, S, D]
        B, S, Hdim = q.shape
        head_dim = Hdim // heads
        q = q.view(B, S, heads, head_dim).transpose(1, 2)
        k = k.view(B, S, heads, head_dim).transpose(1, 2)
        v = v.view(B, S, heads, head_dim).transpose(1, 2)

        # Full bidirectional attention in float32
        scale = head_dim**-0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        scores = scores + additive_bias.to(scores.dtype)
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)

        # Merge heads and output projection (biased)
        merged = context.transpose(1, 2).reshape_as(x)
        out = F.linear(merged, out_weight, out_bias)

        # Match reference: cast to the input tensor dtype (fp32 in the proxy; the
        # reference calls .to(dtype) where dtype == reference_dtype).
        return out


SOLUTION = Solution
