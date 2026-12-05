# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""
INT8 quality-reference implementation for two_stage_stride2_feature_compression (compact_grid).

Per-tensor symmetric INT8 quantization, quantizing operands once at the public boundary,
then running the native mathematical operation (F.conv2d, stride=2, padding=1, no bias)
on dequantized float32 values. Intermediate activations stay in float32.
"""

import torch
import torch.nn.functional as F


def _quantize_per_tensor_sym_int8(t: torch.Tensor) -> torch.Tensor:
    """
    Per-tensor symmetric INT8 quantization with round-to-nearest, ties-to-even.

    Returns a float32 tensor of the same shape, representing values that have been
    quantized to int8 and dequantized: value_int8 = q.float() * scale.
    -128 encoding is unused; we clamp to [-127, 127].
    """
    assert torch.isfinite(t).all(), "quantize: input must be finite"
    t_f32 = t.to(torch.float32).contiguous()
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale = 1.0; all values remain zero.
        scale = 1.0
        return torch.zeros_like(t_f32)
    scale = amax / 127.0
    # Quantize: scale, round ties to even, clamp to [-127, 127]
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    # Dequantize
    return q.to(torch.float32) * scale


class TwoStageStride2FeatureCompressionInt8:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # No persistent state needed; weights vary per run() call in L2.
        pass

    def forward(self, case_input):
        # Unpack inputs
        x = case_input["x"]
        first_weight = case_input["first_weight"]
        second_weight = case_input["second_weight"]

        # Inputs may be on CPU or CUDA; work on the input device.
        device = x.device

        # Cast weights to fp32 for quantization math; x is already fp32 per card.
        x_f32 = x.to(torch.float32)
        w1_f32 = first_weight.to(torch.float32)
        w2_f32 = second_weight.to(torch.float32)

        # Per-tensor symmetric INT8 quantize + dequantize each operand ONCE at the boundary.
        x_qdq = _quantize_per_tensor_sym_int8(x_f32)
        w1_qdq = _quantize_per_tensor_sym_int8(w1_f32)
        w2_qdq = _quantize_per_tensor_sym_int8(w2_f32)

        # First stride-2 convolution (padding=1 halves 32x32 -> 16x16).
        # Float32 accumulation per spec.
        h = F.conv2d(x_qdq, w1_qdq, bias=None, stride=2, padding=1)

        # Second stride-2 convolution (padding=1 halves 16x16 -> 8x8).
        out = F.conv2d(h, w2_qdq, bias=None, stride=2, padding=1)

        # The reference outputs bf16 (autocast), so match the expected output dtype.
        return out.to(torch.bfloat16)


SOLUTION = TwoStageStride2FeatureCompressionInt8
