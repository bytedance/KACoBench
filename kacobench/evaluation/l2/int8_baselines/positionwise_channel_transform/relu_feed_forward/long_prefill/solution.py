# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference implementation for relu_feed_forward.

Numerical contract (per task instructions):
- Quantize each floating-point operand once at the public boundary as one tensor
  with one symmetric INT8 scale.
- amax = max(abs(tensor)); scale = amax / 127 (scale = 1.0 for an all-zero tensor).
- q = clamp(round_ties_to_even(value / scale), -127, 127).to(int8); -128 unused.
- Dequantize: dq = q.float() * scale.
- Run the native matmul/bias/activation on the dequantized values in float32.
- Return the output tensor in the same dtype as the input ``x`` (on the same device).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize then dequantize to float32.

    Applies round-to-nearest ties-to-even (torch.round is ties-to-even).
    Does not use the -128 code. The result is a float32 tensor with the
    same shape as ``t`` on the same device.
    """
    assert torch.isfinite(t).all(), "non-finite input to INT8 quantizer"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale = 1.0; the dequantized value is exactly zero.
        return torch.zeros_like(t_f32)
    scale = amax / 127.0
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    dq = q.to(torch.float32) * scale
    return dq


class _Solution:
    solution_id = "int8_per_tensor_relu_ff"

    def __init__(self, case_context):
        # Weights/biases are stable across runs; pre-quantize them once here.
        # ``case_input`` may be missing (if the harness uses separate build/run
        # dicts); be defensive and quantize lazily in run() too.
        ci = case_context.get("case_input") if case_context else None
        self._cached = None
        if ci is not None and all(
            k in ci
            for k in (
                "in_weight",
                "in_bias",
                "out_weight",
                "out_bias",
                "operation",
                "activation_variant",
            )
        ):
            self._cached = self._preprocess(ci)

    @staticmethod
    def _preprocess(ci):
        in_w_dq = _quantize_dequantize(ci["in_weight"])
        in_b_dq = _quantize_dequantize(ci["in_bias"])
        out_w_dq = _quantize_dequantize(ci["out_weight"])
        out_b_dq = _quantize_dequantize(ci["out_bias"])
        return {
            "in_w": in_w_dq,
            "in_b": in_b_dq,
            "out_w": out_w_dq,
            "out_b": out_b_dq,
            "operation": ci["operation"],
            "activation_variant": ci["activation_variant"],
        }

    def forward(self, case_input):
        # x is refreshed per call; quantize it each run.
        if self._cached is not None:
            state = self._cached
        else:
            state = self._preprocess(case_input)

        x_dq = _quantize_dequantize(case_input["x"])

        # First linear: hidden = x @ W_in^T + b_in
        hidden = F.linear(x_dq, state["in_w"], state["in_b"])

        # Activation
        op = state["operation"]
        if op == "relu_feed_forward":
            hidden = torch.relu(hidden)
        elif op == "gelu_feed_forward":
            variant = state["activation_variant"]
            if variant == "gelu_new" or variant == "tanh":
                hidden = F.gelu(hidden, approximate="tanh")
            else:
                hidden = F.gelu(hidden, approximate="none")
        else:
            raise ValueError(f"unknown operation: {op!r}")

        # Second linear: out = hidden @ W_out^T + b_out
        out = F.linear(hidden, state["out_w"], state["out_b"])

        # Output dtype matches input x's dtype (fp16 on this case's inputs).
        return out.to(case_input["x"].dtype)


SOLUTION = _Solution
