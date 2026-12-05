# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""
Per-tensor symmetric INT8 reference for prenorm_gelu_encoder_layer/separate_qkv_all_bias.

Strategy:
  * Quantize every floating-point input tensor ONCE at the public boundary using
    symmetric per-tensor INT8 (scale = amax / 127; round-ties-to-even; clamp to [-127, 127];
    the -128 bin is unused).
  * Dequantize back to float32.
  * Run the encoder-layer forward pass purely in float32 on the dequantized operands.
  * Integer/scalar metadata (heads, norm_eps, operation string) is not quantized.

This is a simple, readable INT8 quality reference; no performance tuning is performed.
"""

import torch
import torch.nn.functional as F


def quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize-then-dequantize.

    * Requires finite inputs.
    * scale = amax / 127 where amax = max(abs(t)); all-zero tensor uses scale = 1.0.
    * Round-to-nearest, ties-to-even (torch.round).
    * Clamp to [-127, 127]; the -128 encoding is intentionally unused.
    """
    assert torch.isfinite(t).all(), "quantize_dequantize requires finite inputs"
    amax = t.abs().max()
    if amax == 0:
        scale = 1.0
        return torch.zeros_like(t)
    scale = amax / 127.0
    q = torch.round(t / scale).clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_prenorm_gelu_encoder_layer_separate_qkv_all_bias"

    def __init__(self, case_context):
        # Nothing to preprocess: weights/biases/activations are quantized once per run()
        # at the public boundary. Build is provided only to satisfy the contract.
        pass

    def forward(self, case_input):
        # --- Extract inputs ---
        x = case_input["x"]
        additive_bias = case_input["additive_bias"]
        q_w = case_input["q_weight"]
        q_b = case_input["q_bias"]
        k_w = case_input["k_weight"]
        k_b = case_input["k_bias"]
        v_w = case_input["v_weight"]
        v_b = case_input["v_bias"]
        attn_out_w = case_input["attn_out"]
        attn_out_b = case_input["attn_out_bias"]
        ff_in_w = case_input["ff_in"]
        ff_in_b = case_input["ff_in_bias"]
        ff_out_w = case_input["ff_out"]
        ff_out_b = case_input["ff_out_bias"]
        norm_w = case_input["norm_weights"]
        norm_b = case_input["norm_biases"]
        heads = case_input["heads"]
        eps = case_input["norm_eps"]

        orig_dtype = x.dtype
        device = x.device

        # --- Quantize all floating-point operands once at the public boundary ---
        x = quantize_dequantize(x)
        additive_bias = quantize_dequantize(additive_bias)
        q_w = quantize_dequantize(q_w)
        q_b = quantize_dequantize(q_b)
        k_w = quantize_dequantize(k_w)
        k_b = quantize_dequantize(k_b)
        v_w = quantize_dequantize(v_w)
        v_b = quantize_dequantize(v_b)
        attn_out_w = quantize_dequantize(attn_out_w)
        attn_out_b = quantize_dequantize(attn_out_b)
        ff_in_w = quantize_dequantize(ff_in_w)
        ff_in_b = quantize_dequantize(ff_in_b)
        ff_out_w = quantize_dequantize(ff_out_w)
        ff_out_b = quantize_dequantize(ff_out_b)
        norm_w = quantize_dequantize(norm_w)
        norm_b = quantize_dequantize(norm_b)

        # Shapes
        B, S, D = x.shape
        head_dim = D // heads

        # ===================== Pre-norm attention block =====================
        residual = x
        # LayerNorm #1 (over last dim)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) * torch.rsqrt(var + eps)
        x_norm = x_norm * norm_w[0] + norm_b[0]

        # Q/K/V projections
        Q = F.linear(x_norm, q_w, q_b)
        K = F.linear(x_norm, k_w, k_b)
        V = F.linear(x_norm, v_w, v_b)

        # Multi-head reshape
        Q = Q.view(B, S, heads, head_dim).transpose(1, 2)  # (B, heads, S, head_dim)
        K = K.view(B, S, heads, head_dim).transpose(1, 2)
        V = V.view(B, S, heads, head_dim).transpose(1, 2)

        # Scaled dot-product attention + additive bias + softmax
        scale = 1.0 / (head_dim**0.5)
        attn = torch.matmul(Q, K.transpose(-2, -1)) * scale
        attn = attn + additive_bias
        attn = F.softmax(attn, dim=-1)
        attn_out = torch.matmul(attn, V)  # (B, heads, S, head_dim)

        # Concatenate heads + output projection
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        attn_out = F.linear(attn_out, attn_out_w, attn_out_b)

        # Residual #1
        x = residual + attn_out

        # ===================== Pre-norm FFN block (GELU exact) =====================
        residual2 = x
        # LayerNorm #2
        mean2 = x.mean(dim=-1, keepdim=True)
        var2 = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm2 = (x - mean2) * torch.rsqrt(var2 + eps)
        x_norm2 = x_norm2 * norm_w[1] + norm_b[1]

        # FFN: linear -> exact GELU -> linear
        h = F.linear(x_norm2, ff_in_w, ff_in_b)
        h = F.gelu(h, approximate="none")
        ff_out = F.linear(h, ff_out_w, ff_out_b)

        # Residual #2
        out = residual2 + ff_out

        return out.to(device=device, dtype=orig_dtype)


SOLUTION = Solution
