# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for causal self-attention (full_self_attention).

Numerical path (simple, auditable, per-tensor symmetric INT8):
  1. Quantize Q, K, V independently at the op boundary:
       amax  = max(abs(tensor))  (assert finite)
       scale = amax / 127        (or 1.0 for all-zero)
       q     = clamp(round_ties_to_even(value/scale), -127, 127).to(int8)
       dq    = q.to(float32) * scale
  2. Run causal scaled dot-product attention on the dequantized tensors in float32:
       scores = Q @ K^T / sqrt(head_dim) + causal_mask    (if q_len > 1)
       A      = softmax(scores, dim=-1)
       out    = A @ V
  3. Cast back to the input dtype (FP16 per card) and return.

The mask is constructed as control metadata (not quantized). Dot products,
reductions, softmax accumulation and the A@V matmul all stay in float32.
Only Q, K, V are quantized; no intermediate requantization.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest integer, ties (0.5) round to the nearest even integer.

    Matches the ``round`` function in C/Python/numpy (banker's rounding).
    torch.round already implements ties-to-even, so this is a thin wrapper.
    """
    return torch.round(x)


def _quantize_per_tensor_sym_int8(t: torch.Tensor) -> torch.Tensor:
    """Quantize a finite floating-point tensor to INT8 using one scalar scale.

    Returns the DEQUANTIZED float32 tensor (per-tensor symmetric INT8 round-trip).
    - -128 is never produced (clamp to [-127, 127]).
    - All-zero input uses scale=1.0 so the output stays exactly zero.
    """
    assert torch.isfinite(t).all(), "quantize input must be finite"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
        dq = torch.zeros_like(t_f32)
    else:
        scale = amax / 127.0
        q = _round_ties_to_even(t_f32 / scale)
        q = q.clamp(-127.0, 127.0).to(torch.int8)
        dq = q.to(torch.float32) * scale
    return dq


class Int8SymmetricAttentionSolution:
    solution_id = "int8_per_tensor_symmetric_attention"

    def __init__(self, case_context):
        # No persistent state; all quantization happens per-run on refreshed q/k/v.
        return None

    def forward(self, case_input):
        q = case_input["q"]
        k = case_input["k"]
        v = case_input["v"]
        operation = case_input.get("operation", "full_self_attention")

        # Original device (the card requires output on the input device).
        device = q.device
        # Output dtype matches the input dtype (FP16 per card); reference returns
        # the input dtype as well.
        out_dtype = q.dtype

        # --- 1. Per-tensor symmetric INT8 quantization (op boundary) -------------
        # Q, K, V are the floating-point operands of the numerical computation.
        q_dq = _quantize_per_tensor_sym_int8(q)
        k_dq = _quantize_per_tensor_sym_int8(k)
        v_dq = _quantize_per_tensor_sym_int8(v)

        # --- 2. Causal SDPA math in float32 on dequantized operands -------------
        head_dim = q_dq.shape[-1]
        scale = 1.0 / math.sqrt(head_dim)
        q_len = q_dq.shape[-2]
        kv_len = k_dq.shape[-2]

        # scores: [B, H, S_q, S_k]
        # Q,K,V layout is [B, H, S, D] (matching the oracle).
        scores = torch.matmul(q_dq, k_dq.transpose(-1, -2)) * scale

        # Causal lower-triangular mask for prefill (q_len > 1). Decode (q_len==1)
        # attends to the full KV cache (no mask).
        if q_len > 1:
            q_pos = torch.arange(q_len, device=device, dtype=torch.int64).unsqueeze(-1)
            k_pos = torch.arange(kv_len, device=device, dtype=torch.int64).unsqueeze(0)
            visible = (k_pos <= q_pos).view(1, 1, q_len, kv_len)
            # Use the smallest finite fp32 value, matching the reference's
            # finfo(scores.dtype).min fill — softmax treats it as -inf.
            mask_val = torch.finfo(torch.float32).min
            scores = scores.masked_fill(~visible, mask_val)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_dq)

        # --- 3. Return in the expected dtype / device ----------------------------
        return out.to(out_dtype)


SOLUTION = Int8SymmetricAttentionSolution
