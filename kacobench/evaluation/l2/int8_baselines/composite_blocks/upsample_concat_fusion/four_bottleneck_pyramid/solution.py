# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for upsample_concat_fusion / four_bottleneck_pyramid.

Per-tensor symmetric INT8 quantization at the operation boundary: each FP32 operand tensor is
quantized to INT8 (one scale per tensor, round-ties-to-even, -128 unused), dequantized back to
float32, then the full forward pass runs in float32 (Conv-BN folded for inference, SiLU activation,
nearest-neighbor upsample, concatenation, and a four-bottleneck CSP stack).
"""

import torch
import torch.nn.functional as F


def quantize_per_tensor_sym(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantization: returns a dequantized float32 tensor.

    - amax = max(abs(x)); for an all-zero tensor scale = 1.0.
    - q = round_ties_to_even(x / scale), clamped to [-127, 127], cast to int8.
    - Dequantized = q.float() * scale.
    """
    assert torch.isfinite(x).all(), "quantize_per_tensor_sym requires finite inputs"
    amax = x.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    q = torch.round(x / scale)  # PyTorch round uses ties-to-even (bankers rounding)
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


# Tensors that are FP32 numerical operands (each gets its own INT8 scale).
# Scalar/int/bool/str control values (bn_eps, bottleneck_count, bottleneck_shortcut, operation)
# are not quantized.
_TENSOR_KEYS = [
    "upper",
    "lateral",
    "upper_projection",
    "upper_projection_bn_weight",
    "upper_projection_bn_bias",
    "upper_projection_bn_mean",
    "upper_projection_bn_var",
    "merge_weight",
    "merge_bn_weight",
    "merge_bn_bias",
    "merge_bn_mean",
    "merge_bn_var",
    "main_weight",
    "main_bn_weight",
    "main_bn_bias",
    "main_bn_mean",
    "main_bn_var",
    "bypass_weight",
    "bypass_bn_weight",
    "bypass_bn_bias",
    "bypass_bn_mean",
    "bypass_bn_var",
    "bottleneck_in",
    "bottleneck_in_bn_weight",
    "bottleneck_in_bn_bias",
    "bottleneck_in_bn_mean",
    "bottleneck_in_bn_var",
    "bottleneck_out",
    "bottleneck_out_bn_weight",
    "bottleneck_out_bn_bias",
    "bottleneck_out_bn_mean",
    "bottleneck_out_bn_var",
]


def _fused_conv_bn_silu(x, w, bn_w, bn_b, bn_m, bn_v, eps, padding=0):
    """Fused Conv2d + BatchNorm (inference, running stats) + SiLU, all in float32."""
    scale = bn_w / torch.sqrt(bn_v + eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = bn_b - bn_m * scale
    x = F.conv2d(x, w_fused, b_fused, padding=padding)
    return F.silu(x)


def _fused_conv_bn(x, w, bn_w, bn_b, bn_m, bn_v, eps, padding=0):
    """Fused Conv2d + BatchNorm (inference, running stats), no activation, float32.

    Kept available for cases where a fused Conv-BN without the trailing SiLU is needed
    (e.g. residual pre-projections in variants of this block).  For this case every
    branch ends in SiLU.
    """
    scale = bn_w / torch.sqrt(bn_v + eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = bn_b - bn_m * scale
    return F.conv2d(x, w_fused, b_fused, padding=padding)


class Solution:
    solution_id = "int8_per_tensor_reference"

    def __init__(self, case_context):
        # No timed-region setup needed; quantization happens on every run() call
        # because the activations (upper, lateral) change per call and the contract
        # places quantization at the public operation boundary.
        pass

    def forward(self, case_input):
        eps = case_input["bn_eps"]
        n_bn = case_input["bottleneck_count"]
        shortcut = case_input["bottleneck_shortcut"]

        # --- 1. Quantize every FP32 operand tensor once at the boundary. ---------
        q = {k: quantize_per_tensor_sym(case_input[k]) for k in _TENSOR_KEYS}

        # Bring quantized tensors into local names (still on the input device, float32).
        upper = q["upper"]
        lateral = q["lateral"]

        up_w = q["upper_projection"]
        up_bn_w = q["upper_projection_bn_weight"]
        up_bn_b = q["upper_projection_bn_bias"]
        up_bn_m = q["upper_projection_bn_mean"]
        up_bn_v = q["upper_projection_bn_var"]

        mg_w = q["merge_weight"]
        mg_bn_w = q["merge_bn_weight"]
        mg_bn_b = q["merge_bn_bias"]
        mg_bn_m = q["merge_bn_mean"]
        mg_bn_v = q["merge_bn_var"]

        mn_w = q["main_weight"]
        mn_bn_w = q["main_bn_weight"]
        mn_bn_b = q["main_bn_bias"]
        mn_bn_m = q["main_bn_mean"]
        mn_bn_v = q["main_bn_var"]

        by_w = q["bypass_weight"]
        by_bn_w = q["bypass_bn_weight"]
        by_bn_b = q["bypass_bn_bias"]
        by_bn_m = q["bypass_bn_mean"]
        by_bn_v = q["bypass_bn_var"]

        bi_w = q["bottleneck_in"]  # (4, 160, 160, 1, 1)
        bi_bn_w = q["bottleneck_in_bn_weight"]  # (4, 160)
        bi_bn_b = q["bottleneck_in_bn_bias"]
        bi_bn_m = q["bottleneck_in_bn_mean"]
        bi_bn_v = q["bottleneck_in_bn_var"]

        bo_w = q["bottleneck_out"]  # (4, 160, 160, 3, 3)
        bo_bn_w = q["bottleneck_out_bn_weight"]  # (4, 160)
        bo_bn_b = q["bottleneck_out_bn_bias"]
        bo_bn_m = q["bottleneck_out_bn_mean"]
        bo_bn_v = q["bottleneck_out_bn_var"]

        # --- 2. Forward pass in float32 on dequantized operands. -----------------

        # 2a. Project upper: 1x1 conv + BN + SiLU  ->  (1, 320, 40, 40)
        x = _fused_conv_bn_silu(upper, up_w, up_bn_w, up_bn_b, up_bn_m, up_bn_v, eps)

        # 2b. Nearest-neighbor upsample 2x to lateral's spatial size -> (1, 320, 80, 80)
        x = F.interpolate(x, size=lateral.shape[-2:], mode="nearest")

        # 2c. Concatenate upsampled upper with lateral along channels -> (1, 640, 80, 80)
        x = torch.cat([x, lateral], dim=1)

        # 2d. CSP split: both main and bypass branches go through (conv+BN+SiLU).
        main = _fused_conv_bn_silu(x, mn_w, mn_bn_w, mn_bn_b, mn_bn_m, mn_bn_v, eps)
        bypass = _fused_conv_bn_silu(x, by_w, by_bn_w, by_bn_b, by_bn_m, by_bn_v, eps)

        # 2e. Bottleneck stack: each bottleneck is (1x1 conv+BN+SiLU) -> (3x3 conv+BN+SiLU),
        #     with an optional residual addition (disabled on this case).
        for i in range(n_bn):
            residual = main
            w1 = bi_w[i]
            main = _fused_conv_bn_silu(
                main, w1, bi_bn_w[i], bi_bn_b[i], bi_bn_m[i], bi_bn_v[i], eps, padding=0
            )
            w3 = bo_w[i]
            main = _fused_conv_bn_silu(
                main, w3, bo_bn_w[i], bo_bn_b[i], bo_bn_m[i], bo_bn_v[i], eps, padding=1
            )
            if shortcut:
                main = main + residual

        # 2f. Concatenate main with bypass -> (1, 320, 80, 80)
        x = torch.cat([main, bypass], dim=1)

        # 2g. Final merge 1x1 conv + BN + SiLU -> (1, 320, 80, 80)
        x = _fused_conv_bn_silu(x, mg_w, mg_bn_w, mg_bn_b, mg_bn_m, mg_bn_v, eps)

        return x


SOLUTION = Solution
