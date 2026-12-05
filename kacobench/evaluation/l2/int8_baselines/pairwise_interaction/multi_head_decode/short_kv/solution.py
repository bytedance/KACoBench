# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for decode_attention.

Quantizes Q, K, V once each at the public operation boundary using per-tensor
symmetric INT8 (scale = amax / 127; round-to-nearest ties-to-even; unused -128),
then runs scaled dot-product attention on the dequantized values in float32.
GQA broadcasts KV heads to Q heads when head counts differ. Decode steps
(q_len == 1) use no causal mask, per the case contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(x: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize in float32.

    - Rejects non-finite values.
    - scale = amax / 127, or 1.0 for an all-zero tensor.
    - Round-to-nearest, ties-to-even; clamps to [-127, 127].
    - Returns a float32 tensor of the same shape as x (on the same device).
    """
    xf = x.to(torch.float32)
    if not torch.isfinite(xf).all():
        raise ValueError("Non-finite value in quantization operand")
    amax = xf.abs().max()
    if amax == 0.0:
        scale = 1.0
        return torch.zeros_like(xf)
    scale = amax / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    # torch.round already uses ties-to-even ("bankers rounding")
    return q.to(torch.int8).to(torch.float32) * scale


class _Solution:
    solution_id = "int8_per_tensor_decode_attention"

    def __init__(self, case_context):
        # No persistent state: Q/K/V refresh every official call (per card.md),
        # and fixed fields (operation, heads, kv_heads, etc.) are read from case_input.
        return None

    def forward(self, case_input):
        q = case_input["q"]
        k = case_input["k"]
        v = case_input["v"]
        orig_dtype = q.dtype
        device = q.device

        # Make sure inputs are a dense, contiguous view for quantization.
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        # GQA broadcast: if K/V have fewer heads than Q, replicate them along dim=1.
        q_heads = q.shape[1]
        kv_heads = k.shape[1]
        if kv_heads != q_heads:
            assert q_heads % kv_heads == 0, (
                "Q heads must be divisible by KV heads for GQA"
            )
            rep = q_heads // kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        # One-shot INT8 quantize-dequantize of every numeric operand.
        q_dq = _quantize_dequantize(q)
        k_dq = _quantize_dequantize(k)
        v_dq = _quantize_dequantize(v)

        # Scaled dot-product attention, executed in float32.
        head_dim = q.shape[-1]
        scale = head_dim**-0.5

        # scores: (B, H, q_len, kv_len)
        scores = torch.matmul(q_dq, k_dq.transpose(-1, -2)) * scale

        # Decode step (q_len == 1): attend to the full KV cache — no mask.
        # Prefill (q_len > 1): apply causal lower-triangular mask.
        q_len = q.shape[2]
        if q_len > 1:
            kv_len = k.shape[2]
            query_positions = torch.arange(q_len, device=device).unsqueeze(-1)
            key_positions = torch.arange(kv_len, device=device).unsqueeze(0)
            mask = key_positions <= query_positions
            scores = scores.masked_fill(
                ~mask.view(1, 1, q_len, kv_len),
                torch.finfo(torch.float32).min,
            )

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_dq)

        # Match the reference's output dtype (fp16 / bf16) and original shape.
        return out.to(orig_dtype)


SOLUTION = _Solution
