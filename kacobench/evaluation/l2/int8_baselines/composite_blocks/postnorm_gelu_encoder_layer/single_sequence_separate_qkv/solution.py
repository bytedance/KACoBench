# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for postnorm_gelu_encoder_layer_separate_qkv_all_bias.

Quantizes every floating-point operand tensor once at the operation boundary using a single
per-tensor scale (amax / 127), round-to-nearest ties-to-even into int8 [-127, 127], dequantizes
back to float32, then runs the full post-norm encoder layer in float32.
"""

import torch
import math


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize-dequantize in float32.

    - Requires finite inputs.
    - amax = max(abs(t)); scale = amax/127 (or 1.0 if amax == 0).
    - Round-to-nearest ties-to-even, clamp to [-127, 127] (-128 unused).
    - Returns dequantized float32 tensor on the same device.
    """
    assert torch.all(torch.isfinite(t)), "non-finite values in tensor to quantize"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max().item()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # torch.round implements round-to-nearest ties-to-even (bankers rounding)
    q = torch.round(t_f32 / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


def _layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    """Layer normalization over the last dimension.

    x is (..., D); weight and bias are (D,). Uses population variance (unbiased=False) to
    match ``torch.nn.functional.layer_norm``.
    """
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_norm = (x - mean) * torch.rsqrt(var + eps)
    return x_norm * weight + bias


def _exact_gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))."""
    return x * 0.5 * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))


class _Solution:
    solution_id = "int8_per_tensor_postnorm_gelu_encoder_separate_qkv"

    def __init__(self, case_context):
        # All weights arrive through run() in this contract; no persistent state needed.
        pass

    def forward(self, case_input):
        # ---- Extract inputs (all FP32 in the public contract) ----
        x = case_input["x"]  # (1, S=500, D=768)
        additive_bias = case_input["additive_bias"]  # (1, 1, 1, S)
        q_weight = case_input["q_weight"]  # (D, D)
        q_bias = case_input["q_bias"]  # (D,)
        k_weight = case_input["k_weight"]  # (D, D)
        k_bias = case_input["k_bias"]  # (D,)
        v_weight = case_input["v_weight"]  # (D, D)
        v_bias = case_input["v_bias"]  # (D,)
        attn_out = case_input["attn_out"]  # (D, D)
        attn_out_bias = case_input["attn_out_bias"]  # (D,)
        ff_in = case_input["ff_in"]  # (4*D=3072, D)
        ff_in_bias = case_input["ff_in_bias"]  # (4*D,)
        ff_out = case_input["ff_out"]  # (D, 4*D)
        ff_out_bias = case_input["ff_out_bias"]  # (D,)
        norm_weights = case_input["norm_weights"]  # (2, D)
        norm_biases = case_input["norm_biases"]  # (2, D)
        heads = int(case_input["heads"])
        norm_eps = float(case_input["norm_eps"])

        # ---- Quantize each floating-point operand once at the boundary ----
        # Integer heads and scalar norm_eps are discrete control values and are not quantized.
        x_q = _quantize_dequantize(x)
        additive_bias_q = _quantize_dequantize(additive_bias)
        q_w = _quantize_dequantize(q_weight)
        q_b = _quantize_dequantize(q_bias)
        k_w = _quantize_dequantize(k_weight)
        k_b = _quantize_dequantize(k_bias)
        v_w = _quantize_dequantize(v_weight)
        v_b = _quantize_dequantize(v_bias)
        attn_out_w = _quantize_dequantize(attn_out)
        attn_out_b = _quantize_dequantize(attn_out_bias)
        ff_in_w = _quantize_dequantize(ff_in)
        ff_in_b = _quantize_dequantize(ff_in_bias)
        ff_out_w = _quantize_dequantize(ff_out)
        ff_out_b = _quantize_dequantize(ff_out_bias)
        nw = _quantize_dequantize(norm_weights)
        nb = _quantize_dequantize(norm_biases)

        # ---- Dimensions ----
        B, S, D = x_q.shape
        H = heads
        D_H = D // H

        # ---- Attention branch (post-norm: LN happens AFTER the residual add) ----
        # h = x  (no pre-LN in post-norm)
        h = x_q

        # Separate Q, K, V linear projections with biases: y = h @ W^T + b
        q = h @ q_w.t() + q_b  # (B, S, D)
        k = h @ k_w.t() + k_b
        v = h @ v_w.t() + v_b

        # Reshape into multi-head layout: (B, H, S, D_H)
        q = q.view(B, S, H, D_H).transpose(1, 2)
        k = k.view(B, S, H, D_H).transpose(1, 2)
        v = v.view(B, S, H, D_H).transpose(1, 2)

        # Scaled dot-product attention scores
        scale_attn = 1.0 / math.sqrt(D_H)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale_attn  # (B, H, S, S)
        scores = scores + additive_bias_q  # broadcast over B,H,query
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)  # (B, H, S, D_H)

        # Merge heads back: (B, H, S, D_H) -> (B, S, H, D_H) -> (B, S, D)
        merged = context.transpose(1, 2).reshape(B, S, D)

        # Attention output projection
        attn_proj = merged @ attn_out_w.t() + attn_out_b

        # Residual add + first post-LN (norm_weights[0], norm_biases[0])
        x_mid = x_q + attn_proj
        x_mid = _layer_norm(x_mid, nw[0], nb[0], norm_eps)

        # ---- FFN branch (post-norm: LN happens AFTER the residual add) ----
        h2 = x_mid
        ff_hidden = h2 @ ff_in_w.t() + ff_in_b  # (B, S, 4D)
        ff_hidden = _exact_gelu(ff_hidden)
        ff_proj = ff_hidden @ ff_out_w.t() + ff_out_b  # (B, S, D)

        x_out = x_mid + ff_proj
        x_out = _layer_norm(x_out, nw[1], nb[1], norm_eps)

        return x_out


SOLUTION = _Solution
