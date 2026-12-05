# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference for time_conditioned_residual_conv.

Quantizes each floating-point operand at the public operation boundary to int8
using one per-tensor symmetric scale, dequantizes to float32, then executes
the SD-v1 ResnetBlock2D computation in float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize.

    - Requires finite inputs.
    - scale = amax / 127, or 1.0 when the tensor is all zero.
    - Round-to-nearest ties-to-even, clamp to [-127, 127] (-128 unused).
    - Returns a float32 tensor of the dequantized values on the same device.
    """
    if t.numel() == 0:
        return t.to(torch.float32)
    t_f32 = t.to(torch.float32)
    if not torch.all(torch.isfinite(t_f32)):
        raise ValueError("quantize: input contains non-finite values")
    amax = t_f32.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    # round-to-nearest ties-to-even via torch.round (bankers rounding)
    q = torch.round(t_f32 / scale)
    q = q.clamp(-127.0, 127.0)
    return q * scale


def _q(t: torch.Tensor) -> torch.Tensor:
    return _quantize_dequantize(t)


class Solution:
    solution_id = "int8_time_conditioned_residual_conv"

    def __init__(self, case_context):
        # Nothing persistent: we quantize once per run() call at the public boundary.
        return None

    def forward(self, case_input):
        # Pull inputs (tensors in fp16; scalars as python int/float/str)
        x = case_input["x"]
        condition = case_input["condition"]
        norm1_w = case_input["norm1_weight"]
        norm1_b = case_input["norm1_bias"]
        norm2_w = case_input["norm2_weight"]
        norm2_b = case_input["norm2_bias"]
        conv1_w = case_input["conv1_weight"]
        conv1_b = case_input["conv1_bias"]
        conv2_w = case_input["conv2_weight"]
        conv2_b = case_input["conv2_bias"]
        cond_w = case_input["condition_weight"]
        cond_b = case_input["condition_bias"]
        skip_w = case_input["skip_weight"]
        skip_b = case_input["skip_bias"]
        groups = int(case_input["groups"])
        eps = float(case_input["norm_eps"])
        skip_policy = str(case_input["skip_policy"])
        output_scale_factor = float(case_input["output_scale_factor"])

        # Quantize each operand at the public boundary (dequantized float32).
        x_q = _q(x)
        condition_q = _q(condition)
        norm1_w_q = _q(norm1_w)
        norm1_b_q = _q(norm1_b)
        norm2_w_q = _q(norm2_w)
        norm2_b_q = _q(norm2_b)
        conv1_w_q = _q(conv1_w)
        conv1_b_q = _q(conv1_b)
        conv2_w_q = _q(conv2_w)
        conv2_b_q = _q(conv2_b)
        cond_w_q = _q(cond_w)
        cond_b_q = _q(cond_b)

        # Save pre-norm residual for the skip (in_ch == out_ch -> identity here).
        # Compute in float32 for accuracy per the instruction "float32 for dot
        # products, reductions, accumulation, and intermediate arithmetic."
        if skip_policy == "identity":
            residual = x_q
            if x_q.shape[1] != conv1_w_q.shape[0]:
                # would-be shape mismatch guard; keep identity residual
                pass
        elif skip_policy == "conv1x1":
            skip_w_q = _q(skip_w)
            skip_b_q = _q(skip_b)
            residual = F.conv2d(x_q, skip_w_q, skip_b_q)
        else:
            raise ValueError(f"unsupported skip_policy: {skip_policy!r}")

        # --- Block -------------------------------------------------------------
        h = F.group_norm(x_q, groups, norm1_w_q, norm1_b_q, eps)
        h = F.silu(h)
        h = F.conv2d(h, conv1_w_q, conv1_b_q, padding=1)

        cond_update = F.linear(F.silu(condition_q), cond_w_q, cond_b_q)
        h = h + cond_update[:, :, None, None]

        h = F.group_norm(h, groups, norm2_w_q, norm2_b_q, eps)
        h = F.silu(h)
        h = F.conv2d(h, conv2_w_q, conv2_b_q, padding=1)

        out = (residual + h) / output_scale_factor
        return out.to(dtype=x.dtype)


SOLUTION = Solution
