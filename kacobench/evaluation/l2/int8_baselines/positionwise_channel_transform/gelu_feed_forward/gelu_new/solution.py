# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for gelu_feed_forward / gelu_new.

Quantizes the numerical operands (weights, biases, activations) to INT8 with a
per-tensor symmetric scale, dequantizes to float32, runs the native math
(linear -> gelu_new -> linear), and returns the fp32 result.
"""

import math
import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize/dequantize in float32.

    - Require finite inputs.
    - amax = max(abs(tensor)); scale = amax/127 (or 1.0 if amax==0).
    - Round-to-nearest ties-to-even; clamp to [-127, 127]; unused -128.
    - Return dequantized float32 tensor.
    """
    assert torch.isfinite(t).all(), "non-finite values in tensor to quantize"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # round-to-nearest ties-to-even is torch.round's default
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    """GELU with tanh approximation (aka 'gelu_new'), computed in float32.

    Matches F.gelu(x, approximate='tanh'):
        0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x * x * x)))


class Solution:
    solution_id = "int8_per_tensor_symmetric_gelu_ff"

    def __init__(self, case_context) -> None:
        self._built = False
        self._q_in_weight = None
        self._q_in_bias = None
        self._q_out_weight = None
        self._q_out_bias = None
        self._activation_variant = None

        ci = case_context["case_input"]
        self._activation_variant = str(ci["activation_variant"])
        # Quantize fixed parameters, one scale per tensor.
        self._q_in_weight = _quantize_dequantize(ci["in_weight"])
        self._q_in_bias = _quantize_dequantize(ci["in_bias"])
        self._q_out_weight = _quantize_dequantize(ci["out_weight"])
        self._q_out_bias = _quantize_dequantize(ci["out_bias"])
        self._built = True

    def forward(self, case_input) -> torch.Tensor:
        # Ensure build ran (if framework skips build, do it here).
        if not self._built:
            # fall back: quantize weights from this call's fixed state
            self._activation_variant = str(case_input["activation_variant"])
            self._q_in_weight = _quantize_dequantize(case_input["in_weight"])
            self._q_in_bias = _quantize_dequantize(case_input["in_bias"])
            self._q_out_weight = _quantize_dequantize(case_input["out_weight"])
            self._q_out_bias = _quantize_dequantize(case_input["out_bias"])
            self._built = True

        # Quantize the runtime activation tensor at the operation boundary.
        q_x = _quantize_dequantize(case_input["x"])

        # First linear: x @ W_in^T + b_in, all dequantized, float32 math.
        hidden = F.linear(q_x, self._q_in_weight, self._q_in_bias)

        # Activation.
        variant = self._activation_variant
        if variant == "exact":
            hidden = F.gelu(hidden, approximate="none")
        elif variant in ("gelu_new", "tanh"):
            hidden = _gelu_new(hidden)
        else:
            raise ValueError(f"unsupported activation variant: {variant}")

        # The activation output is an intermediate; per the instructions do NOT
        # requantize intermediate values. The INT8 path is only applied at the
        # operand boundary. Feed hidden (float32) directly into the next linear.
        out = F.linear(hidden, self._q_out_weight, self._q_out_bias)

        # Return in the required dtype (fp32) on the input device.
        return out.to(torch.float32)


SOLUTION = Solution
