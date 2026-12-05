# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for the split_transform_merge_block / four_bottleneck_stage case.

Quantizes each FP operand once at the operation boundary with a per-tensor symmetric scale
(amax / 127, ties-to-even rounding, clamp to [-127, 127]), dequantizes to float32, then runs
the exact Conv-BN-SiLU pipeline (main/bypass 1x1 conv -> BN -> SiLU, repeated bottleneck
1x1 + 3x3(pad=1) Conv-BN-SiLU with optional residual add, concat, 1x1 merge Conv-BN-SiLU)
entirely in float32.

All integer indices, control booleans/ints, and shape/dispatch logic remain in native types.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization
# ---------------------------------------------------------------------------


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize then dequantize to float32.

    - scale = max(abs(t)) / 127, or 1.0 when the tensor is all zero.
    - round-to-nearest, ties-to-even via torch.round (which implements ties-to-even).
    - Clamp to [-127, 127]; the -128 bucket is never used.
    """
    t_f32 = t.float()
    if not torch.isfinite(t_f32).all():
        raise ValueError("quantize: input tensor contains non-finite values")
    amax = t_f32.abs().max()
    if amax.item() == 0.0:
        # All zero; scale=1.0 preserves exact zeros.
        return t_f32  # still zeros
    scale = amax / 127.0
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0)
    return q * scale


# ---------------------------------------------------------------------------
# Conv-BN-SiLU building blocks operating on float32 dequantized tensors
# ---------------------------------------------------------------------------


def _inference_bn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Frozen BatchNorm2d (training=False) in float32."""
    return F.batch_norm(
        x,
        running_mean,
        running_var,
        weight,
        bias,
        training=False,
        eps=eps,
    )


def _conv_bn_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_var: torch.Tensor,
    eps: float,
    padding: int = 0,
) -> torch.Tensor:
    hidden = F.conv2d(x, weight, padding=padding)
    hidden = _inference_bn(hidden, bn_w, bn_b, bn_mean, bn_var, eps)
    return F.silu(hidden)


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class SplitTransformMergeInt8Solution:
    solution_id = "split_transform_merge_int8"

    def __init__(self, case_context):
        # No preprocessing: quantization is done once per run() call so that
        # every new activation (lateral) is quantized with its own scale.
        return None

    def forward(self, case_input):
        eps = float(case_input["bn_eps"])
        bottleneck_count = int(case_input["bottleneck_count"])
        bottleneck_shortcut = bool(case_input["bottleneck_shortcut"])

        # --- Quantize every floating-point operand once at the boundary ------
        # Activation
        lateral_q = _quantize_dequantize(case_input["lateral"])

        # Main 1x1 conv + BN
        main_w_q = _quantize_dequantize(case_input["main_weight"])
        main_bn_w_q = _quantize_dequantize(case_input["main_bn_weight"])
        main_bn_b_q = _quantize_dequantize(case_input["main_bn_bias"])
        main_bn_m_q = _quantize_dequantize(case_input["main_bn_mean"])
        main_bn_v_q = _quantize_dequantize(case_input["main_bn_var"])

        # Bypass 1x1 conv + BN
        bypass_w_q = _quantize_dequantize(case_input["bypass_weight"])
        bypass_bn_w_q = _quantize_dequantize(case_input["bypass_bn_weight"])
        bypass_bn_b_q = _quantize_dequantize(case_input["bypass_bn_bias"])
        bypass_bn_m_q = _quantize_dequantize(case_input["bypass_bn_mean"])
        bypass_bn_v_q = _quantize_dequantize(case_input["bypass_bn_var"])

        # Merge 1x1 conv + BN
        merge_w_q = _quantize_dequantize(case_input["merge_weight"])
        merge_bn_w_q = _quantize_dequantize(case_input["merge_bn_weight"])
        merge_bn_b_q = _quantize_dequantize(case_input["merge_bn_bias"])
        merge_bn_m_q = _quantize_dequantize(case_input["merge_bn_mean"])
        merge_bn_v_q = _quantize_dequantize(case_input["merge_bn_var"])

        # Per-bottleneck weights/BN params (already shaped (count, C, ...) or (count, C))
        btnk_in_w_q = _quantize_dequantize(case_input["bottleneck_in"])
        btnk_out_w_q = _quantize_dequantize(case_input["bottleneck_out"])
        btnk_in_bn_w_q = _quantize_dequantize(case_input["bottleneck_in_bn_weight"])
        btnk_in_bn_b_q = _quantize_dequantize(case_input["bottleneck_in_bn_bias"])
        btnk_in_bn_m_q = _quantize_dequantize(case_input["bottleneck_in_bn_mean"])
        btnk_in_bn_v_q = _quantize_dequantize(case_input["bottleneck_in_bn_var"])
        btnk_out_bn_w_q = _quantize_dequantize(case_input["bottleneck_out_bn_weight"])
        btnk_out_bn_b_q = _quantize_dequantize(case_input["bottleneck_out_bn_bias"])
        btnk_out_bn_m_q = _quantize_dequantize(case_input["bottleneck_out_bn_mean"])
        btnk_out_bn_v_q = _quantize_dequantize(case_input["bottleneck_out_bn_var"])

        # --- Forward pass in float32 on dequantized operands -----------------
        main = _conv_bn_silu(
            lateral_q,
            main_w_q,
            main_bn_w_q,
            main_bn_b_q,
            main_bn_m_q,
            main_bn_v_q,
            eps,
            padding=0,
        )
        bypass = _conv_bn_silu(
            lateral_q,
            bypass_w_q,
            bypass_bn_w_q,
            bypass_bn_b_q,
            bypass_bn_m_q,
            bypass_bn_v_q,
            eps,
            padding=0,
        )

        transformed = main
        for i in range(bottleneck_count):
            residual = transformed
            transformed = _conv_bn_silu(
                transformed,
                btnk_in_w_q[i],
                btnk_in_bn_w_q[i],
                btnk_in_bn_b_q[i],
                btnk_in_bn_m_q[i],
                btnk_in_bn_v_q[i],
                eps,
                padding=0,
            )
            transformed = _conv_bn_silu(
                transformed,
                btnk_out_w_q[i],
                btnk_out_bn_w_q[i],
                btnk_out_bn_b_q[i],
                btnk_out_bn_m_q[i],
                btnk_out_bn_v_q[i],
                eps,
                padding=1,
            )
            if bottleneck_shortcut:
                transformed = transformed + residual

        cat = torch.cat([transformed, bypass], dim=1)
        out = _conv_bn_silu(
            cat,
            merge_w_q,
            merge_bn_w_q,
            merge_bn_b_q,
            merge_bn_m_q,
            merge_bn_v_q,
            eps,
            padding=0,
        )

        # Return in the same dtype as the input activation (fp32 per spec reference_dtype).
        return out.to(case_input["lateral"].dtype)


SOLUTION = SplitTransformMergeInt8Solution
