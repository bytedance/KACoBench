# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for prenorm_gelu_encoder_layer_fused_qkv_bias_free.

Quantizes each floating-point operand once at the public operation boundary using
per-tensor symmetric INT8 (scale = amax/127, round-ties-to-even, clamp to [-127,127]),
dequantizes back to float32, then runs the native prenorm encoder layer math in float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize -> dequantize, in float32, round-ties-to-even."""
    t_f32 = t.detach().to(torch.float32)
    if not torch.isfinite(t_f32).all():
        raise ValueError("non-finite values in tensor to quantize")
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # round-to-nearest ties-to-even: torch.round implements ties-to-even
    q = torch.round(t_f32 / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_prenorm_gelu_encoder_layer_fused_qkv_bias_free"

    def __init__(self, case_context):
        # Nothing to preprocess; weights/biases may change between calls in the
        # evaluator lifecycle, so quantize each operand fresh inside run().
        pass

    def forward(self, case_input):
        # ---- discrete / integer control (not quantized) ----
        heads = int(case_input["heads"])
        eps = float(case_input["norm_eps"])
        op = case_input["operation"]
        if op != "prenorm_gelu_encoder_layer_fused_qkv_bias_free":
            raise ValueError(f"unsupported operation: {op!r}")

        # ---- quantize every floating-point operand at the boundary ----
        x = _quantize_dequantize(case_input["x"])
        qkv_w = _quantize_dequantize(case_input["qkv_weight"])
        attn_out_w = _quantize_dequantize(case_input["attn_out"])
        ff_in_w = _quantize_dequantize(case_input["ff_in"])
        ff_in_b = _quantize_dequantize(case_input["ff_in_bias"])
        ff_out_w = _quantize_dequantize(case_input["ff_out"])
        ff_out_b = _quantize_dequantize(case_input["ff_out_bias"])
        norm_w = _quantize_dequantize(case_input["norm_weights"])
        norm_b = _quantize_dequantize(case_input["norm_biases"])
        add_bias = _quantize_dequantize(case_input["additive_bias"])

        # ---- prenorm encoder layer (float32 math throughout) ----
        B, S, H = x.shape
        dim = H // heads

        # Pre-norm on x
        h = F.layer_norm(x, (H,), weight=norm_w[0], bias=norm_b[0], eps=eps)

        # Fused bias-free QKV -> split -> reshape to (B, heads, S, dim)
        qkv = F.linear(h, qkv_w, None)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, S, heads, dim).transpose(1, 2)
        k = k.view(B, S, heads, dim).transpose(1, 2)
        v = v.view(B, S, heads, dim).transpose(1, 2)

        # Scaled dot-product attention with additive bias
        scores = torch.matmul(q, k.transpose(-1, -2)) * (dim**-0.5)
        scores = scores + add_bias
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)

        # Merge heads and bias-free output projection
        merged = context.transpose(1, 2).contiguous().view(B, S, H)
        attention = F.linear(merged, attn_out_w, None)

        # Residual + second layernorm
        x = x + attention
        h = F.layer_norm(x, (H,), weight=norm_w[1], bias=norm_b[1], eps=eps)

        # Biased GELU FFN
        ff = F.gelu(F.linear(h, ff_in_w, ff_in_b), approximate="none")
        ff = F.linear(ff, ff_out_w, ff_out_b)
        x = x + ff

        # Output in the reference dtype (case input dtype of x)
        out_dtype = case_input["x"].dtype
        return x.to(out_dtype)


SOLUTION = _Solution
