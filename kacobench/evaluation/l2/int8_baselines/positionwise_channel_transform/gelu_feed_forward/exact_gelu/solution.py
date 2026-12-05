# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Readable per-tensor symmetric INT8 reference for gelu_feed_forward / exact_gelu.

Quantizes each floating-point operand at the public boundary with one per-tensor
scale (symmetric INT8, -128 unused, round-to-nearest ties-to-even), dequantizes
to float32, runs the two projections + exact GELU in float32, and casts the
result back to the input dtype (fp16).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize in float32.

    * Reads the tensor as float32.
    * amax = max(abs(t)); zero-tensor uses scale = 1.0.
    * q = round_ties_to_even(t / scale), clamped to [-127, 127], stored as int8.
    * Returns q.float() * scale (still float32).
    """
    t_f32 = t.to(torch.float32)
    if not torch.all(torch.isfinite(t_f32)):
        raise ValueError("quantize: input contains non-finite values")
    amax = t_f32.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    q = torch.round(t_f32 / scale)  # round-half-to-even is PyTorch default
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_per_tensor_gelu_ff"

    def __init__(self, case_context):
        # Pre-quantize/dequantize the fixed weights + biases so they are ready
        # across repeated run() calls where only `x` is refreshed.
        ci = case_context["case_input"]
        self._in_w_q = _quantize_dequantize(ci["in_weight"])
        self._in_b_q = _quantize_dequantize(ci["in_bias"])
        self._out_w_q = _quantize_dequantize(ci["out_weight"])
        self._out_b_q = _quantize_dequantize(ci["out_bias"])

    def forward(self, case_input):
        # Fresh per-call activation: quantize at the boundary.
        x = case_input["x"]
        orig_dtype = x.dtype

        in_w = self._in_w_q
        in_b = self._in_b_q
        out_w = self._out_w_q
        out_b = self._out_b_q
        x_q = _quantize_dequantize(x)

        # First linear: (1, 1500, 1280) -> (1, 1500, 5120), float32.
        hidden = F.linear(x_q, in_w, in_b)

        # Exact GELU: gelu(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
        hidden = F.gelu(hidden, approximate="none")

        # Second linear: (1, 1500, 5120) -> (1, 1500, 1280), float32.
        out = F.linear(hidden, out_w, out_b)

        # Return in the required dtype on the same device.
        return out.to(orig_dtype)


SOLUTION = _Solution
