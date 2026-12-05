# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for prenorm_bidirectional_mha_layerscale.

Quantizes each floating-point input tensor once at the public boundary using
per-tensor symmetric INT8 (scale = amax/127, round-ties-to-even, clamp to [-127,127]),
dequantizes back to float32, then runs the native operation in float32.
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize then dequantize, in float32 math.

    - scale = amax / 127 where amax = max(abs(t)); scale = 1.0 for all-zero tensors
    - round-to-nearest, ties-to-even
    - q = clamp(round(value/scale), -127, 127), stored as int8
    - dequantized = q.float() * scale
    """
    assert torch.isfinite(t).all(), "quantize input must be finite"
    t_f32 = t.float()
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale = 1.0, q = 0 everywhere, dequant is 0.
        return torch.zeros_like(t_f32)
    scale = amax / 127.0
    # Round-to-nearest ties-to-even is PyTorch's default for torch.round.
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_prenorm_bidirectional_mha_layerscale"

    def __init__(self, case_context):
        # No persistent state: we quantize the per-call activation `hidden` at run()
        # time. Weights are also inside case_input on every call (per the card's
        # note that fixed operator/format state retains stable storage across
        # build and subsequent calls); quantizing them in build() would be a
        # valid optimization but for this readable reference we quantize all
        # floating-point operands once at the top of run().
        pass

    def forward(self, case_input):
        # ---- Extract inputs ----
        hidden = case_input["hidden"]
        norm_weight = case_input["norm_weight"]
        norm_bias = case_input["norm_bias"]
        norm_eps = float(case_input["norm_eps"])
        qkv_weight = case_input["qkv_weight"]
        qkv_bias = case_input["qkv_bias"]
        out_weight = case_input["out_weight"]
        out_bias = case_input["out_bias"]
        branch_scale = case_input["branch_scale"]
        additive_bias = case_input["additive_bias"]
        heads = int(case_input["heads"])

        # ---- Quantize all FP tensor operands once at the public boundary ----
        hidden_q = _quantize_dequantize(hidden)
        norm_weight_q = _quantize_dequantize(norm_weight)
        norm_bias_q = _quantize_dequantize(norm_bias)
        qkv_weight_q = _quantize_dequantize(qkv_weight)
        qkv_bias_q = _quantize_dequantize(qkv_bias)
        out_weight_q = _quantize_dequantize(out_weight)
        out_bias_q = _quantize_dequantize(out_bias)
        branch_scale_q = _quantize_dequantize(branch_scale)
        additive_bias_q = _quantize_dequantize(additive_bias)

        # ---- Run the native math in float32 on dequantized values ----
        x = F.layer_norm(
            hidden_q,
            (hidden_q.shape[-1],),
            weight=norm_weight_q,
            bias=norm_bias_q,
            eps=norm_eps,
        )

        qkv = F.linear(x, qkv_weight_q, qkv_bias_q)
        q, k, v = qkv.chunk(3, dim=-1)

        B, S, D = q.shape
        dim = D // heads
        q = q.view(B, S, heads, dim).transpose(1, 2).contiguous()
        k = k.view(B, S, heads, dim).transpose(1, 2).contiguous()
        v = v.view(B, S, heads, dim).transpose(1, 2).contiguous()

        # Scaled dot-product bidirectional attention.
        scale_attn = dim**-0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale_attn
        scores = scores + additive_bias_q.to(scores.dtype)
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)

        context = context.transpose(1, 2).reshape(B, S, D).contiguous()
        branch = F.linear(context, out_weight_q, out_bias_q)
        branch = branch * branch_scale_q

        # Output dtype matches the reference: FP32 on the input device.
        return branch.to(torch.float32)


SOLUTION = Solution
