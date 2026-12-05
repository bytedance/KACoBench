# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for bidirectional_self_attention (plain_encode).

Quantizes floating-point operands at the public operation boundary, runs the native
`softmax(QK^T / sqrt(D) + additive_bias) V` attention on the dequantized float32 values,
and returns the output tensor in the input dtype.

Per-tensor symmetric INT8 scheme used uniformly across all quantized operands:
  - require finite inputs
  - amax = max(abs(tensor)); scale = amax / 127 if nonzero, else scale = 1.0
  - q = clamp(round_ties_to_even(value / scale), -127, 127).to(int8)
  - dequantized = q.to(float32) * scale
  - -128 encoding is never used
"""

from __future__ import annotations

import torch


def _quantize_dequantize(value: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize/dequantize.

    Returns a float32 tensor with the same shape as ``value`` holding the dequantized
    values after a round-trip through the INT8 grid defined above.
    """
    work = value.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(work).all().item()):
        raise ValueError("INT8 quantize input must be finite")
    amax = work.abs().amax()
    if bool((amax > 0).item()):
        scale = amax / 127.0
    else:
        scale = torch.ones_like(amax)
    # torch.round implements round-half-to-even (ties-to-even).
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # No persistent state: quantization happens once per run() call, at the public boundary.
        return None

    def forward(self, case_input):
        # --- Fetch operands -----------------------------------------------------
        q = case_input["q"]
        k = case_input["k"]
        v = case_input["v"]
        additive_bias = case_input["additive_bias"]
        out_dtype = q.dtype  # FP16 per card
        # (discrete-control keys like "operation"/"heads" are not floating-point operands)

        # --- One-time INT8 quantize/dequantize at the public boundary -----------
        q_dq = _quantize_dequantize(q)
        k_dq = _quantize_dequantize(k)
        v_dq = _quantize_dequantize(v)
        bias_dq = _quantize_dequantize(additive_bias)

        # --- Forward pass: float32 arithmetic on dequantized values -------------
        # Q, K, V are already laid out as [B, H, T, D] per card.md.
        d_k = q_dq.shape[-1]
        scale = d_k**-0.5

        # Attention scores: Q @ K^T / sqrt(D) + bias  →  softmax  →  @ V
        # All intermediate accumulation is performed in float32.
        scores = torch.matmul(q_dq, k_dq.transpose(-1, -2)) * scale
        scores = scores + bias_dq.to(dtype=torch.float32)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_dq)

        # Match the reference output dtype (FP16) as required by card.md.
        return out.to(dtype=out_dtype)


SOLUTION = _Solution
