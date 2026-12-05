# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference implementation for bidirectional_mha.

Quantizes each public floating-point operand once at the operation boundary using
per-tensor symmetric INT8 (scale = amax/127, round-to-nearest ties-to-even, clamp to [-127,127]),
dequantizes back to float32, then performs the bidirectional multi-head attention math in float32.
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize then dequantize.

    - scale = amax/127 (or 1.0 for all-zero tensors)
    - round-to-nearest, ties-to-even
    - clamp to [-127, 127]; -128 encoding unused
    """
    assert torch.isfinite(t).all(), "non-finite input"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale=1.0, result is zero
        return torch.zeros_like(t_f32)
    scale = amax / 127.0
    # Round-to-nearest ties-to-even; scale by 1/scale
    q = torch.round(t_f32 / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_per_tensor_bidirectional_mha"

    def __init__(self, case_context):
        # No offline preprocessing: we quantize at the run() boundary for clarity/auditing.
        pass

    def forward(self, case_input):
        # Extract inputs
        hidden = case_input["hidden"]
        q_w = case_input["q_weight"]
        q_b = case_input["q_bias"]
        k_w = case_input["k_weight"]
        k_b = case_input["k_bias"]
        v_w = case_input["v_weight"]
        v_b = case_input["v_bias"]
        out_w = case_input["out_weight"]
        out_b = case_input["out_bias"]
        additive_bias = case_input["additive_bias"]
        heads = int(case_input["heads"])

        # Quantize all floating-point operands at the public operation boundary.
        # Weights, biases, hidden, and additive_bias are each an independent tensor
        # with one scalar scale.
        hidden_q = _quantize_dequantize(hidden)
        q_w_q = _quantize_dequantize(q_w)
        q_b_q = _quantize_dequantize(q_b)
        k_w_q = _quantize_dequantize(k_w)
        k_b_q = _quantize_dequantize(k_b)
        v_w_q = _quantize_dequantize(v_w)
        v_b_q = _quantize_dequantize(v_b)
        out_w_q = _quantize_dequantize(out_w)
        out_b_q = _quantize_dequantize(out_b)
        additive_bias_q = _quantize_dequantize(additive_bias)

        # Native mathematical operation in float32 on dequantized operands.
        # Q/K/V projections
        Q = F.linear(hidden_q, q_w_q, q_b_q)
        K = F.linear(hidden_q, k_w_q, k_b_q)
        V = F.linear(hidden_q, v_w_q, v_b_q)

        B, S, H = hidden.shape
        dim = H // heads
        Q = Q.view(B, S, heads, dim).transpose(1, 2)  # (B, heads, S, dim)
        K = K.view(B, S, heads, dim).transpose(1, 2)
        V = V.view(B, S, heads, dim).transpose(1, 2)

        # Attention scores: Q @ K^T / sqrt(d) + bias
        scale = dim**-0.5
        scores = torch.matmul(Q, K.transpose(-1, -2)) * scale
        scores = scores + additive_bias_q.to(scores.dtype)

        # Softmax in float32 and attention weights @ V
        probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        context = torch.matmul(probs, V)  # (B, heads, S, dim)

        # Merge heads
        context = context.transpose(1, 2).contiguous().view(B, S, H)

        # Output projection
        out = F.linear(context, out_w_q, out_b_q)

        # Return in the required dtype (fp32 as in the input/FP reference)
        return out.to(hidden.dtype)


SOLUTION = Solution
