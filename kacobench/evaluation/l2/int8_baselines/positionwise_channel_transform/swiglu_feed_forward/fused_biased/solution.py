# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""
INT8 per-tensor symmetric quantization reference for
swiglu_feed_forward / fused_biased (L2).

Quantizes each floating-point operand (x, fused_weight, fused_bias, out_weight, out_bias)
once with per-tensor symmetric INT8 (scale = amax/127, round-to-nearest ties-to-even,
clamp to [-127, 127]), dequantizes back to FP32, then runs the native math in FP32.
Intermediate results stay in FP32 (no re-quantization).
"""

import torch
import torch.nn.functional as F


def quantize_tensor(t: torch.Tensor):
    """
    Per-tensor symmetric INT8 quantization.

    Returns (q_int8, scale) where:
      amax  = max(abs(t))
      scale = amax / 127   if amax > 0
      scale = 1.0          if amax == 0 (all-zero tensor)
      q     = clamp(round_ties_to_even(t / scale), -127, 127)  as int8
    """
    assert t.dtype == torch.float32, f"expected fp32 tensor, got {t.dtype}"
    assert torch.isfinite(t).all(), "tensor contains non-finite values"

    amax = t.abs().max()
    if amax > 0:
        scale = amax / 127.0
    else:
        scale = torch.tensor(1.0, dtype=torch.float32, device=t.device)

    # torch.round uses round-to-nearest ties-to-even (bankers rounding)
    q = torch.round(t / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_tensor(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize: q (int8) -> float32 * scale."""
    return q.to(torch.float32) * scale


class SwiGLUFFNFusedBiasedINT8:
    solution_id = "swiglu_feed_forward_fused_biased_int8"

    def __init__(self, case_context):
        self._fused_weight_q = None
        self._fused_weight_scale = None
        self._fused_bias_q = None
        self._fused_bias_scale = None
        self._out_weight_q = None
        self._out_weight_scale = None
        self._out_bias_q = None
        self._out_bias_scale = None
        self._built = False

        case_input = case_context["case_input"]

        fused_weight = case_input["fused_weight"]
        fused_bias = case_input["fused_bias"]
        out_weight = case_input["out_weight"]
        out_bias = case_input["out_bias"]

        # Ensure weights are contiguous and on the correct device for the run
        self._fused_weight_q, self._fused_weight_scale = quantize_tensor(fused_weight)
        self._fused_bias_q, self._fused_bias_scale = quantize_tensor(fused_bias)
        self._out_weight_q, self._out_weight_scale = quantize_tensor(out_weight)
        self._out_bias_q, self._out_bias_scale = quantize_tensor(out_bias)

        self._built = True

    def forward(self, case_input):
        """Run the INT8-quantized SwiGLU feed-forward."""
        x = case_input["x"]
        # operation = case_input["operation"]  # 'swiglu_feed_forward_fused_biased'

        # If build() wasn't called (shouldn't happen, but be safe), quantize weights now.
        if not self._built:
            self._fused_weight_q, self._fused_weight_scale = quantize_tensor(
                case_input["fused_weight"]
            )
            self._fused_bias_q, self._fused_bias_scale = quantize_tensor(
                case_input["fused_bias"]
            )
            self._out_weight_q, self._out_weight_scale = quantize_tensor(
                case_input["out_weight"]
            )
            self._out_bias_q, self._out_bias_scale = quantize_tensor(
                case_input["out_bias"]
            )
            self._built = True

        # --- Quantize the runtime input x (once, at the public boundary) ---
        x_q, x_scale = quantize_tensor(x)

        # --- Dequantize all operands to FP32 ---
        x_dq = dequantize_tensor(x_q, x_scale)
        fused_weight_dq = dequantize_tensor(
            self._fused_weight_q, self._fused_weight_scale
        )
        fused_bias_dq = dequantize_tensor(self._fused_bias_q, self._fused_bias_scale)
        out_weight_dq = dequantize_tensor(self._out_weight_q, self._out_weight_scale)
        out_bias_dq = dequantize_tensor(self._out_bias_q, self._out_bias_scale)

        # --- Native math in FP32 (no re-quantization of intermediates) ---
        # 1. Fused projection: y = x @ W_fused^T + b_fused
        #    x: (1, 257, 1536), fused_weight: (8192, 1536) -> (1, 257, 8192)
        y = F.linear(x_dq, fused_weight_dq, fused_bias_dq)

        # 2. Split into gate (first 4096) and up (last 4096)
        gate, up = torch.split(y, 4096, dim=-1)

        # 3. SwiGLU: silu(gate) * up
        hidden = F.silu(gate) * up

        # 4. Output projection: out = hidden @ W_out^T + b_out
        #    hidden: (1, 257, 4096), out_weight: (1536, 4096) -> (1, 257, 1536)
        out = F.linear(hidden, out_weight_dq, out_bias_dq)

        return out


SOLUTION = SwiGLUFFNFusedBiasedINT8
