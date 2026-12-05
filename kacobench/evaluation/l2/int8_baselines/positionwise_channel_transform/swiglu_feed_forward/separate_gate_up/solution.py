# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F


def quantize_per_tensor_sym(t: torch.Tensor):
    """
    Per-tensor symmetric INT8 quantization.
    Returns (dequantized_float32_tensor, scale, q_int8).
    The dequantized tensor is what we use for computation.
    """
    assert torch.isfinite(t).all(), "Input tensor contains non-finite values"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # Round-to-nearest, ties-to-even is PyTorch's default round()
    q = torch.clamp(torch.round(t_f32 / scale), -127, 127).to(torch.int8)
    # Dequantize
    t_dq = q.to(torch.float32) * scale
    return t_dq, scale, q


class SwiGLUINT8Solution:
    solution_id = "swiglu_int8_per_tensor"

    def __init__(self, case_context):
        self._gate_weight_dq = None
        self._up_weight_dq = None
        self._out_weight_dq = None

        case_input = case_context["case_input"]
        # Quantize each weight tensor independently (per-tensor)
        self._gate_weight_dq, _, _ = quantize_per_tensor_sym(case_input["gate_weight"])
        self._up_weight_dq, _, _ = quantize_per_tensor_sym(case_input["up_weight"])
        self._out_weight_dq, _, _ = quantize_per_tensor_sym(case_input["out_weight"])

    def forward(self, case_input):
        # Get x and quantize it at the operation boundary
        x = case_input["x"]
        orig_dtype = x.dtype
        x_dq, _, _ = quantize_per_tensor_sym(x)

        # Get dequantized weights (pre-computed in build, or compute now if build wasn't called)
        if self._gate_weight_dq is None:
            self._gate_weight_dq, _, _ = quantize_per_tensor_sym(
                case_input["gate_weight"]
            )
            self._up_weight_dq, _, _ = quantize_per_tensor_sym(case_input["up_weight"])
            self._out_weight_dq, _, _ = quantize_per_tensor_sym(
                case_input["out_weight"]
            )

        gw = self._gate_weight_dq
        uw = self._up_weight_dq
        ow = self._out_weight_dq

        # Ensure weights are on the same device as x
        if gw.device != x_dq.device:
            gw = gw.to(x_dq.device)
            uw = uw.to(x_dq.device)
            ow = ow.to(x_dq.device)

        # Compute in float32 using dequantized operands
        # gate projection: (1, 435, 3072) @ (3072, 8192) -> (1, 435, 8192)
        gate = F.linear(x_dq, gw)  # F.linear does x @ w.T
        # up projection
        up = F.linear(x_dq, uw)
        # SiLU gating: silu(gate) * up
        silu_gate = gate * torch.sigmoid(gate)
        activated = silu_gate * up
        # down projection: (1, 435, 8192) @ (8192, 3072) -> (1, 435, 3072)
        out = F.linear(activated, ow)

        # Return in the original dtype
        return out.to(orig_dtype)


SOLUTION = SwiGLUINT8Solution
