# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for multiscale_skip_feature_fusion / two_scale_features.

Per-tensor symmetric INT8 quantization: each floating-point operand is quantized
once at the public operation boundary with one scale per tensor, then dequantized
to float32 for the full residual-conv block. Intermediates stay in float32.
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize-then-dequantize to float32.

    scale = amax / 127   (with scale = 1.0 for an all-zero tensor)
    q = clamp(round_ties_to_even(x / scale), -127, 127)  # -128 unused
    Empty tensors pass through (e.g. unused skip projection params).
    """
    if t.numel() == 0:
        return t.to(torch.float32)
    assert torch.isfinite(t).all(), "non-finite tensor passed to quantizer"
    t_f32 = t.detach().to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale=1.0 keeps zeros exact.
        return torch.zeros_like(t_f32)
    scale = amax / 127.0
    # Round-to-nearest, ties-to-even is torch.round default.
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_reference"

    def __init__(self, case_context):
        # Nothing to preprocess: weights come per run() call in this case's ABI
        # (they are part of case_input, not fixed state).
        pass

    def forward(self, case_input):
        # ---- Pull discrete control values (NOT quantized) ----
        groups = int(case_input["groups"])
        eps = float(case_input["norm_eps"])
        skip_policy = str(case_input["skip_policy"])
        output_scale_factor = float(case_input["output_scale_factor"])

        # ---- Quantize every floating-point operand at the boundary ----
        decoder_feature = _quantize_dequantize(
            case_input["decoder_feature"]
        )  # (2,1280,8,8)
        encoder_skip = _quantize_dequantize(case_input["encoder_skip"])  # (2,1280,8,8)
        condition = _quantize_dequantize(case_input["condition"])  # (2,1280)

        norm1_weight = _quantize_dequantize(case_input["norm1_weight"])  # (2560,)
        norm1_bias = _quantize_dequantize(case_input["norm1_bias"])  # (2560,)
        norm2_weight = _quantize_dequantize(case_input["norm2_weight"])  # (1280,)
        norm2_bias = _quantize_dequantize(case_input["norm2_bias"])  # (1280,)
        conv1_weight = _quantize_dequantize(
            case_input["conv1_weight"]
        )  # (1280,2560,3,3)
        conv1_bias = _quantize_dequantize(case_input["conv1_bias"])  # (1280,)
        conv2_weight = _quantize_dequantize(
            case_input["conv2_weight"]
        )  # (1280,1280,3,3)
        conv2_bias = _quantize_dequantize(case_input["conv2_bias"])  # (1280,)
        condition_weight = _quantize_dequantize(
            case_input["condition_weight"]
        )  # (1280,1280)
        condition_bias = _quantize_dequantize(case_input["condition_bias"])  # (1280,)
        skip_weight = _quantize_dequantize(
            case_input["skip_weight"]
        )  # (1280,2560,1,1) or empty
        skip_bias = _quantize_dequantize(case_input["skip_bias"])  # (1280,) or empty

        # ---- Forward pass (all float32; no re-quantization of intermediates) ----
        # 1) Concatenate decoder upsampled feature with encoder skip.
        x = torch.cat([decoder_feature, encoder_skip], dim=1)  # (2,2560,8,8)

        # 2) GroupNorm -> SiLU -> Conv3x3 (pad=1)
        h = F.group_norm(x, groups, norm1_weight, norm1_bias, eps)
        h = F.conv2d(F.silu(h), conv1_weight, conv1_bias, padding=1)

        # 3) Timestep condition projection and injection
        cond = F.linear(F.silu(condition), condition_weight, condition_bias)
        h = h + cond[:, :, None, None]

        # 4) GroupNorm -> SiLU -> Conv3x3 (pad=1)
        h = F.group_norm(h, groups, norm2_weight, norm2_bias, eps)
        h = F.conv2d(F.silu(h), conv2_weight, conv2_bias, padding=1)

        # 5) Residual path
        if skip_policy == "identity":
            residual = x
        elif skip_policy == "conv1x1":
            residual = F.conv2d(x, skip_weight, skip_bias)
        else:
            raise ValueError(f"unsupported skip_policy: {skip_policy!r}")

        # 6) Output scale and dtype
        out = (residual + h) / output_scale_factor
        return out.to(torch.float16)


SOLUTION = Solution
