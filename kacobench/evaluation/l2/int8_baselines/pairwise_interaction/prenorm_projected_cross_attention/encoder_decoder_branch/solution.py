# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""
INT8 per-tensor symmetric quantization reference for prenorm_projected_cross_attention.

Quantizes each floating-point tensor operand at the operation boundary using per-tensor
symmetric INT8 (scale = amax / 127, round-to-nearest ties-to-even, clamped to [-127, 127]),
dequantizes back to float32, then runs the native mathematical operation in float32.
"""

import torch


def quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """
    Per-tensor symmetric INT8 quantize-then-dequantize.

    - Requires finite inputs.
    - scale = amax / 127  (scale = 1.0 for an all-zero tensor)
    - q = clamp(round_ties_to_even(value / scale), -127, 127)  as int8
    - returns q.float() * scale
    """
    assert torch.isfinite(t).all(), "Non-finite values in tensor to quantize"
    amax = t.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale = 1.0, dequantized stays zero.
        return t.clone()
    scale = amax / 127.0
    # torch.round uses round-to-nearest ties-to-even (bankers rounding)
    q = torch.round(t / scale)
    q = q.clamp(-127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_prenorm_projected_cross_attention"

    def __init__(self, case_context):
        # No persistent state needed; quantization happens at the run() boundary.
        pass

    def forward(self, case_input):
        # ---- Extract scalar / integer control values (not quantized) ----
        attention_scale = case_input[
            "attention_scale"
        ]  # float scalar, 1/sqrt(head_dim)
        heads = case_input["heads"]  # int
        norm_eps = case_input["norm_eps"]  # float scalar, LayerNorm epsilon
        # operation is a string, ignored (we know what to compute)

        # ---- Extract tensor operands and INT8-quantize each at the boundary ----
        decoder_hidden = quantize_dequantize(case_input["decoder_hidden"])
        encoder_hidden = quantize_dequantize(case_input["encoder_hidden"])

        norm_weight = quantize_dequantize(case_input["norm_weight"])
        norm_bias = quantize_dequantize(case_input["norm_bias"])

        q_weight = quantize_dequantize(case_input["q_weight"])
        q_bias = quantize_dequantize(case_input["q_bias"])

        k_weight = quantize_dequantize(case_input["k_weight"])
        k_bias = quantize_dequantize(case_input["k_bias"])

        v_weight = quantize_dequantize(case_input["v_weight"])
        v_bias = quantize_dequantize(case_input["v_bias"])

        o_weight = quantize_dequantize(case_input["o_weight"])
        o_bias = quantize_dequantize(case_input["o_bias"])

        # ---- Shapes ----
        # decoder_hidden: (B, T, H) = (1, seq_len, 1024)
        # encoder_hidden: (B, S, H) = (1, kv_len,  1024)
        B, T, H = decoder_hidden.shape
        _, S, _ = encoder_hidden.shape
        head_dim = H // heads  # 1024 // 16 = 64

        # ---- Step 1: LayerNorm on decoder_hidden (biased, i.e. with weight and bias) ----
        # LayerNorm over last dim: (x - mean) / sqrt(var + eps) * weight + bias
        mean = decoder_hidden.mean(dim=-1, keepdim=True)
        var = decoder_hidden.var(dim=-1, keepdim=True, unbiased=False)
        normed = (decoder_hidden - mean) / torch.sqrt(var + norm_eps)
        normed = normed * norm_weight + norm_bias

        # ---- Step 2: Biased Q, K, V linear projections ----
        # nn.functional.linear computes x @ W^T + bias
        Q = torch.nn.functional.linear(normed, q_weight, q_bias)  # (B, T, H)
        K = torch.nn.functional.linear(encoder_hidden, k_weight, k_bias)  # (B, S, H)
        V = torch.nn.functional.linear(encoder_hidden, v_weight, v_bias)  # (B, S, H)

        # ---- Step 3: Reshape to multi-head layout ----
        # (B, seq, H) -> (B, heads, seq, head_dim)
        Q = Q.view(B, T, heads, head_dim).transpose(1, 2)
        K = K.view(B, S, heads, head_dim).transpose(1, 2)
        V = V.view(B, S, heads, head_dim).transpose(1, 2)

        # ---- Step 4: Explicit query scaling ----
        Q = Q * attention_scale

        # ---- Step 5: Scaled dot-product attention ----
        # scores: (B, heads, T, S)
        scores = torch.matmul(Q, K.transpose(-2, -1))
        # causal masking? For cross-attention (decoder attending encoder), no causal mask.
        attn_weights = torch.softmax(scores, dim=-1)
        # attn_output: (B, heads, T, head_dim)
        attn_output = torch.matmul(attn_weights, V)

        # ---- Step 6: Reshape back ----
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, H)

        # ---- Step 7: Biased output projection ----
        output = torch.nn.functional.linear(attn_output, o_weight, o_bias)

        # Return branch update before residual add.
        return output


SOLUTION = Solution
