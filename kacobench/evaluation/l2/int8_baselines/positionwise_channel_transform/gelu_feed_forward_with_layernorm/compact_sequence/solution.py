# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F


def quantize_per_tensor_symmetric(tensor: torch.Tensor) -> torch.Tensor:
    """
    Quantize a floating-point tensor to INT8 using per-tensor symmetric quantization,
    then dequantize back to float32.

    - amax = max(abs(tensor))
    - scale = amax / 127  (or 1.0 for all-zero tensors)
    - q = clamp(round_ties_to_even(value / scale), -127, 127)  as int8
    - returns q.to(float32) * scale
    The -128 encoding is unused (symmetric range is [-127, 127]).
    """
    assert torch.isfinite(tensor).all(), "Non-finite values in tensor to quantize"
    tensor_f32 = tensor.to(torch.float32)
    amax = tensor_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    q = torch.clamp(torch.round(tensor_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class GeluFFNWithLayerNormSolution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # One-time preprocessing could go here (e.g., pre-quantize weights).
        # We keep build optional and simple; quantization happens at the run boundary.
        pass

    def forward(self, case_input):
        # Extract operands
        x = case_input["x"]
        in_weight = case_input["in_weight"]
        in_bias = case_input["in_bias"]
        inner_norm_weight = case_input["inner_norm_weight"]
        inner_norm_bias = case_input["inner_norm_bias"]
        norm_eps = case_input["norm_eps"]
        out_weight = case_input["out_weight"]
        out_bias = case_input["out_bias"]

        # Move everything to the same device as x
        device = x.device
        dtype = torch.float32

        x = x.to(device=device, dtype=dtype)
        in_weight = in_weight.to(device=device, dtype=dtype)
        in_bias = in_bias.to(device=device, dtype=dtype)
        inner_norm_weight = inner_norm_weight.to(device=device, dtype=dtype)
        inner_norm_bias = inner_norm_bias.to(device=device, dtype=dtype)
        out_weight = out_weight.to(device=device, dtype=dtype)
        out_bias = out_bias.to(device=device, dtype=dtype)

        # Quantize each floating-point operand once at the public boundary (per-tensor symmetric INT8)
        x_q = quantize_per_tensor_symmetric(x)
        in_weight_q = quantize_per_tensor_symmetric(in_weight)
        in_bias_q = quantize_per_tensor_symmetric(in_bias)
        inner_norm_weight_q = quantize_per_tensor_symmetric(inner_norm_weight)
        inner_norm_bias_q = quantize_per_tensor_symmetric(inner_norm_bias)
        out_weight_q = quantize_per_tensor_symmetric(out_weight)
        out_bias_q = quantize_per_tensor_symmetric(out_bias)

        # Run the native mathematical operation on dequantized operands in float32
        # 1. Bias-aware Linear: x @ in_weight.T + in_bias
        hidden = F.linear(x_q, in_weight_q, in_bias_q)

        # 2. GELU activation
        hidden = F.gelu(hidden)

        # 3. Intermediate LayerNorm over the channel dimension
        hidden = F.layer_norm(
            hidden,
            (in_weight_q.shape[0],),  # normalized shape = 8192
            weight=inner_norm_weight_q,
            bias=inner_norm_bias_q,
            eps=norm_eps,
        )

        # 4. Output Linear: hidden @ out_weight.T + out_bias
        output = F.linear(hidden, out_weight_q, out_bias_q)

        return output


SOLUTION = GeluFFNWithLayerNormSolution
