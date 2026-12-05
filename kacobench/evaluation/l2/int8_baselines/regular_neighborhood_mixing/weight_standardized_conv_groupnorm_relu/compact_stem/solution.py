# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference: weight_standardized_conv_groupnorm_relu (compact_stem).

Per-tensor symmetric INT8 quantization of FP operands at the public boundary,
then float32 math on dequantized values.
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize then dequantize.

    - amax = max(abs(tensor)); requires finite values
    - scale = amax / 127   (scale = 1.0 for all-zero tensors)
    - round-to-nearest, ties-to-even; clamp to [-127, 127]; int8
    - dequantize: q.float() * scale
    The -128 encoding is unused.
    """
    assert torch.isfinite(t).all(), "quantize requires finite inputs"
    t_fp32 = t.to(torch.float32)
    amax = t_fp32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # round-to-nearest ties-to-even is torch.round
    q = torch.clamp(torch.round(t_fp32 / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_reference"

    def __init__(self, case_context):
        # Optional preprocessing; nothing to do for a quality reference.
        pass

    def forward(self, case_input):
        # --- Extract inputs ---
        x = case_input["x"]
        raw_weight = case_input["raw_weight"]
        conv_bias = case_input["conv_bias"]
        gn_w = case_input["groupnorm_weight"]
        gn_b = case_input["groupnorm_bias"]
        groups = case_input["groups"]
        stride = case_input["stride"]
        std_eps = case_input["standardize_eps"]
        norm_eps = case_input["norm_eps"]
        # standardize_formula == "std_plus_eps" (verified from proxy)

        # --- Quantize each FP operand once at the public boundary, then dequantize ---
        x_qdq = _quantize_dequantize(x)
        w_qdq = _quantize_dequantize(raw_weight)
        conv_bias_qdq = _quantize_dequantize(conv_bias)
        gn_w_qdq = _quantize_dequantize(gn_w)
        gn_b_qdq = _quantize_dequantize(gn_b)

        # --- Weight standardization (in float32, on dequantized weight) ---
        # Per output channel: mean and population std over (C_in, kH, kW);
        # formula "std_plus_eps" => divide by (std + eps).
        w = w_qdq
        w_mean = w.mean(dim=(1, 2, 3), keepdim=True)
        w_var = w.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        w_std = torch.sqrt(w_var)
        w_stdized = (w - w_mean) / (w_std + std_eps)

        # --- Conv2d (3x3, stride=2, padding=1) ---
        out = F.conv2d(x_qdq, w_stdized, conv_bias_qdq, stride=stride, padding=1)

        # --- GroupNorm ---
        out = F.group_norm(out, groups, gn_w_qdq, gn_b_qdq, norm_eps)

        # --- ReLU ---
        out = F.relu(out)

        return out


SOLUTION = Solution
