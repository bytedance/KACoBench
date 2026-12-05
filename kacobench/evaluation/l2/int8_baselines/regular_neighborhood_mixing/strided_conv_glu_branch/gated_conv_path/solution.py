# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""
INT8 quality-reference for strided_glu_conv1d.

Per-tensor symmetric INT8 quantization of the fp32 operands (x, weight, bias),
then the native conv1d + GLU operation on dequantized fp32 values.
"""

import torch
import torch.nn.functional as F


def quantize_tensor(t: torch.Tensor) -> tuple:
    """
    Quantize a fp32 tensor to INT8 with per-tensor symmetric scale.
    Returns (q_int8, scale) where dequantized = q_int8.float() * scale.

    - amax = max(abs(t)) (finite inputs required)
    - scale = amax / 127   (scale = 1.0 for an all-zero tensor)
    - q = clamp(round_ties_to_even(t / scale), -127, 127) as int8
    - The -128 code point is unused.
    """
    assert torch.isfinite(t).all(), "quantize_tensor requires finite inputs"
    amax = t.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
        q = torch.zeros_like(t, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    # round-to-nearest, ties-to-even
    q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
    return q, scale


def dequantize_tensor(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


class Int8StridedGluConv1d:
    solution_id = "int8_strided_glu_conv1d"

    def __init__(self, case_context):
        # Preprocess fixed state: weight and bias are stable across calls.
        case_input = case_context["case_input"]
        self._weight = case_input["weight"]
        self._bias = case_input["bias"]
        self._stride = case_input["stride"]
        self._padding = case_input["padding"]
        self._groups = case_input["groups"]
        # Quantize weight and bias once up-front (per-tensor symmetric INT8).
        self._w_q, self._w_scale = quantize_tensor(self._weight)
        self._b_q, self._b_scale = quantize_tensor(self._bias)

    def forward(self, case_input):
        # Pick up per-input state; x is refreshed each call.
        x = case_input["x"]
        stride = case_input["stride"] if "stride" in case_input else self._stride
        padding = case_input["padding"] if "padding" in case_input else self._padding
        groups = case_input["groups"] if "groups" in case_input else self._groups

        # Quantize activation x per call (per-tensor symmetric INT8), then
        # dequantize all three operands back to fp32 for the native math.
        x_q, x_scale = quantize_tensor(x)
        x_dq = dequantize_tensor(x_q, x_scale)
        w_dq = dequantize_tensor(self._w_q, self._w_scale)
        b_dq = dequantize_tensor(self._b_q, self._b_scale)

        # Run native conv1d on dequantized fp32 operands.
        out = F.conv1d(x_dq, w_dq, b_dq, stride=stride, padding=padding, groups=groups)
        # Channel-GLU: split into V and G along the channel dim.
        V, G = out.chunk(2, dim=1)
        Y = V * torch.sigmoid(G)
        return Y


SOLUTION = Int8StridedGluConv1d
