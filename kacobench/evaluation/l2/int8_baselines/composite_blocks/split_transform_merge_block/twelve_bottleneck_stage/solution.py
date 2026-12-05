# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 reference solution for split_transform_merge_block / twelve_bottleneck_stage.

Per-tensor symmetric INT8 quantization applied once to every floating-point input
operand at the public boundary, followed by float32 execution of the CSP block
on the dequantized values.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize + dequantize, round ties to even."""
    t = t.float()
    if not torch.isfinite(t).all():
        raise ValueError("non-finite values in quantized tensor")
    amax = t.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # round-ties-to-even is torch.round's default
    q = torch.clamp(torch.round(t / scale), -127.0, 127.0).to(torch.int8)
    return q.float() * scale


def _fused_bn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Frozen inference BatchNorm2d, expects NCHW float32."""
    return F.batch_norm(
        x,
        mean,
        var,
        weight,
        bias,
        training=False,
        momentum=0.0,
        eps=eps,
    )


def _conv_bn_silu(
    x: torch.Tensor,
    w: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    bn_m: torch.Tensor,
    bn_v: torch.Tensor,
    eps: float,
    padding: int = 0,
) -> torch.Tensor:
    h = F.conv2d(x, w, bias=None, padding=padding)
    return F.silu(_fused_bn(h, bn_w, bn_b, bn_m, bn_v, eps))


class Solution:
    solution_id = "int8_ref_split_transform_merge"

    def __init__(self, case_context):
        # No persistent state needed; everything is read from case_input in run().
        return None

    def forward(self, case_input):
        op = case_input["operation"]
        assert op == "split_transform_merge_block", f"unexpected op: {op}"
        eps = float(case_input["bn_eps"])
        n_bottlenecks = int(case_input["bottleneck_count"])
        shortcut = bool(case_input["bottleneck_shortcut"])

        # Quantize every floating-point operand once at the boundary.
        lateral = _quantize_dequantize(case_input["lateral"])

        main_w = _quantize_dequantize(case_input["main_weight"])
        main_bn_w = _quantize_dequantize(case_input["main_bn_weight"])
        main_bn_b = _quantize_dequantize(case_input["main_bn_bias"])
        main_bn_m = _quantize_dequantize(case_input["main_bn_mean"])
        main_bn_v = _quantize_dequantize(case_input["main_bn_var"])

        bypass_w = _quantize_dequantize(case_input["bypass_weight"])
        bypass_bn_w = _quantize_dequantize(case_input["bypass_bn_weight"])
        bypass_bn_b = _quantize_dequantize(case_input["bypass_bn_bias"])
        bypass_bn_m = _quantize_dequantize(case_input["bypass_bn_mean"])
        bypass_bn_v = _quantize_dequantize(case_input["bypass_bn_var"])

        merge_w = _quantize_dequantize(case_input["merge_weight"])
        merge_bn_w = _quantize_dequantize(case_input["merge_bn_weight"])
        merge_bn_b = _quantize_dequantize(case_input["merge_bn_bias"])
        merge_bn_m = _quantize_dequantize(case_input["merge_bn_mean"])
        merge_bn_v = _quantize_dequantize(case_input["merge_bn_var"])

        # Bottleneck weights are per-index stacks of shape (N, C_out, C_in, kH, kW)
        bn_in_w = _quantize_dequantize(case_input["bottleneck_in"])
        bn_out_w = _quantize_dequantize(case_input["bottleneck_out"])

        bi_bn_w = _quantize_dequantize(case_input["bottleneck_in_bn_weight"])
        bi_bn_b = _quantize_dequantize(case_input["bottleneck_in_bn_bias"])
        bi_bn_m = _quantize_dequantize(case_input["bottleneck_in_bn_mean"])
        bi_bn_v = _quantize_dequantize(case_input["bottleneck_in_bn_var"])

        bo_bn_w = _quantize_dequantize(case_input["bottleneck_out_bn_weight"])
        bo_bn_b = _quantize_dequantize(case_input["bottleneck_out_bn_bias"])
        bo_bn_m = _quantize_dequantize(case_input["bottleneck_out_bn_mean"])
        bo_bn_v = _quantize_dequantize(case_input["bottleneck_out_bn_var"])

        # Main split: project lateral to half-channels and run bottleneck stage.
        main = _conv_bn_silu(
            lateral, main_w, main_bn_w, main_bn_b, main_bn_m, main_bn_v, eps
        )
        bypass = _conv_bn_silu(
            lateral, bypass_w, bypass_bn_w, bypass_bn_b, bypass_bn_m, bypass_bn_v, eps
        )

        transformed = main
        for i in range(n_bottlenecks):
            residual = transformed
            transformed = _conv_bn_silu(
                transformed,
                bn_in_w[i],
                bi_bn_w[i],
                bi_bn_b[i],
                bi_bn_m[i],
                bi_bn_v[i],
                eps,
                padding=0,
            )
            transformed = _conv_bn_silu(
                transformed,
                bn_out_w[i],
                bo_bn_w[i],
                bo_bn_b[i],
                bo_bn_m[i],
                bo_bn_v[i],
                eps,
                padding=1,
            )
            if shortcut:
                transformed = transformed + residual

        out = _conv_bn_silu(
            torch.cat([transformed, bypass], dim=1),
            merge_w,
            merge_bn_w,
            merge_bn_b,
            merge_bn_m,
            merge_bn_v,
            eps,
        )
        # Return on the input device, in the same dtype as the reference (FP32).
        return out


SOLUTION = Solution
