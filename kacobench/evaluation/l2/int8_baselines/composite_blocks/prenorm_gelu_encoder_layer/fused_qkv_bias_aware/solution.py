# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for prenorm_gelu_encoder_layer (fused_qkv_bias_aware).

Quantizes every floating-point operand tensor once at the operation boundary using a single
per-tensor scale (amax / 127), round-to-nearest ties-to-even into int8 [-127, 127], dequantizes
back to float32, then runs the full pre-norm encoder layer in float32.
"""

import torch
import math


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize-dequantize in float32.

    - Requires finite inputs.
    - amax = max(abs(t)); scale = amax/127 (or 1.0 if amax == 0).
    - Round-to-nearest ties-to-even, clamp to [-127, 127] (-128 unused).
    - Returns dequantized float32 tensor.
    """
    assert torch.all(torch.isfinite(t)), "non-finite values in tensor to quantize"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max().item()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # Quantize: divide by scale, round ties to even, clamp, cast to int8
    q = torch.round(t_f32 / scale)  # torch.round already implements ties-to-even
    q = q.clamp(-127, 127).to(torch.int8)
    # Dequantize
    return q.to(torch.float32) * scale


def _layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    """Layer normalization over last dimension. x is (..., D). weight/bias are (D,)."""
    # x is float32; compute mean/var over last dim
    D = x.shape[-1]
    mean = x.mean(dim=-1, keepdim=True)
    # Use population variance (divide by D, not Bessel-corrected) matching PyTorch LayerNorm default
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_norm = (x - mean) / torch.sqrt(var + eps)
    return x_norm * weight + bias


def _exact_gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))."""
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class _Solution:
    solution_id = "int8_per_tensor_prenorm_gelu_encoder"

    def __init__(self, case_context):
        # No untimed preprocessing needed; weights come with every run() call in this contract.
        pass

    def forward(self, case_input):
        # ---- Extract inputs ----
        x = case_input["x"]
        additive_bias = case_input["additive_bias"]
        qkv_weight = case_input["qkv_weight"]
        qkv_bias = case_input["qkv_bias"]
        attn_out = case_input["attn_out"]
        attn_out_bias = case_input["attn_out_bias"]
        ff_in = case_input["ff_in"]
        ff_in_bias = case_input["ff_in_bias"]
        ff_out = case_input["ff_out"]
        ff_out_bias = case_input["ff_out_bias"]
        norm_weights = case_input["norm_weights"]
        norm_biases = case_input["norm_biases"]
        heads = case_input["heads"]
        norm_eps = case_input["norm_eps"]

        device = x.device

        # ---- Quantize all floating-point tensor operands at the boundary ----
        # Cast additive_bias (bf16) to float32 first, then quantize.
        # Each tensor is quantized independently with its own per-tensor scale.
        x_q = _quantize_dequantize(x)
        additive_bias_q = _quantize_dequantize(additive_bias.to(torch.float32))
        qkv_weight_q = _quantize_dequantize(qkv_weight)
        qkv_bias_q = _quantize_dequantize(qkv_bias)
        attn_out_q = _quantize_dequantize(attn_out)
        attn_out_bias_q = _quantize_dequantize(attn_out_bias)
        ff_in_q = _quantize_dequantize(ff_in)
        ff_in_bias_q = _quantize_dequantize(ff_in_bias)
        ff_out_q = _quantize_dequantize(ff_out)
        ff_out_bias_q = _quantize_dequantize(ff_out_bias)
        norm_weights_q = _quantize_dequantize(norm_weights)
        norm_biases_q = _quantize_dequantize(norm_biases)

        # heads is int; norm_eps is a scalar control constant. Neither is quantized.

        # ---- Dimensions ----
        B, S, D = x_q.shape  # (1, 257, 768)
        H = heads
        D_H = D // H  # 64

        # ---- First residual branch: self-attention ----
        residual_1 = x_q

        # LayerNorm 0
        ln1_w = norm_weights_q[0]  # (768,)
        ln1_b = norm_biases_q[0]  # (768,)
        x_norm = _layer_norm(x_q, ln1_w, ln1_b, norm_eps)

        # Fused QKV projection: linear with weight (2304, 768), bias (2304,)
        # qkv_weight_q is (out_feat, in_feat) = (3*D, D); nn.Linear convention: y = x @ W^T + b
        qkv = x_norm @ qkv_weight_q.t() + qkv_bias_q  # (B, S, 3*D)

        # Split into Q, K, V
        q, k, v = qkv.split(D, dim=-1)  # each (B, S, D)

        # Reshape to multi-head: (B, H, S, D_H)
        q = q.view(B, S, H, D_H).transpose(1, 2)  # (B, H, S, D_H)
        k = k.view(B, S, H, D_H).transpose(1, 2)
        v = v.view(B, S, H, D_H).transpose(1, 2)

        # Attention scores: Q @ K^T / sqrt(D_H)
        scale_attn = 1.0 / math.sqrt(D_H)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale_attn  # (B, H, S, S)

        # Add additive bias (1, 1, 1, 257) -> broadcasts across B, H, query dims on last axis (key dim)
        attn_scores = attn_scores + additive_bias_q

        # Softmax over key dimension
        attn_probs = torch.softmax(attn_scores, dim=-1)

        # Attend to values
        attn_context = torch.matmul(attn_probs, v)  # (B, H, S, D_H)

        # Reshape back: (B, H, S, D_H) -> (B, S, H, D_H) -> (B, S, D)
        attn_context = attn_context.transpose(1, 2).contiguous().view(B, S, D)

        # Output projection
        attn_out_proj = attn_context @ attn_out_q.t() + attn_out_bias_q  # (B, S, D)

        # Residual add
        x_mid = residual_1 + attn_out_proj

        # ---- Second residual branch: FFN with exact GELU ----
        residual_2 = x_mid

        # LayerNorm 1
        ln2_w = norm_weights_q[1]
        ln2_b = norm_biases_q[1]
        x_norm2 = _layer_norm(x_mid, ln2_w, ln2_b, norm_eps)

        # FFN first linear + bias: (B, S, D) -> (B, S, 3072)
        ff_hidden = x_norm2 @ ff_in_q.t() + ff_in_bias_q

        # Exact GELU
        ff_hidden = _exact_gelu(ff_hidden)

        # FFN second linear + bias: (B, S, 3072) -> (B, S, D)
        ff_out_proj = ff_hidden @ ff_out_q.t() + ff_out_bias_q

        # Residual add
        output = residual_2 + ff_out_proj

        return output


SOLUTION = _Solution
