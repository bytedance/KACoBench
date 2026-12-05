# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for bidirectional_self_attention / graph_structural_bias.

Per-tensor symmetric INT8 quantization: each floating-point operand (Q, K, V, additive_bias)
is quantized once at the operation boundary with one scalar scale, dequantized, then the
softmax(QK^T/sqrt(D) + additive_bias)V computation proceeds in float32.
"""

import torch


def quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize then dequantize.

    - Requires finite inputs.
    - amax = max(abs(t)); scale = amax / 127, or 1.0 for an all-zero tensor.
    - Round-to-nearest, ties-to-even; clamp to [-127, 127]; -128 is unused.
    - Returns a float32 tensor of the same shape/device as the dequantized values.
    """
    assert torch.isfinite(t).all(), "quantize input must be finite"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale = 1.0; quantized values are all 0.
        return torch.zeros_like(t_f32)
    scale = amax / 127.0
    # Round ties-to-even (torch.round uses bankers' rounding).
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    # Dequantize.
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_reference"

    def __init__(self, case_context):
        # No persistent state needed; quantization happens at the run() boundary.
        pass

    def forward(self, case_input):
        q = case_input["q"]
        k = case_input["k"]
        v = case_input["v"]
        bias = case_input["additive_bias"]
        # heads = case_input["heads"]  # not needed; encoded in tensor shape

        # --- Quantize each floating-point operand once at the operation boundary ---
        q_dq = quantize_dequantize(q)
        k_dq = quantize_dequantize(k)
        v_dq = quantize_dequantize(v)
        bias_dq = quantize_dequantize(bias)

        # --- Compute attention on dequantized (float32) operands ---
        # Shapes: q,k,v are (B, H, S, D); bias is (B, H, S, S).
        D = q_dq.shape[-1]
        scale_factor = D**0.5

        # QK^T / sqrt(D): (B, H, S, D) @ (B, H, D, S) -> (B, H, S, S)
        attn_weights = torch.matmul(q_dq, k_dq.transpose(-1, -2)) / scale_factor
        attn_weights = attn_weights + bias_dq

        # Softmax over the key/sequence dimension (last axis).
        attn_probs = torch.softmax(attn_weights, dim=-1)

        # Weighted sum: (B, H, S, S) @ (B, H, S, D) -> (B, H, S, D)
        out = torch.matmul(attn_probs, v_dq)

        return out


SOLUTION = Solution
