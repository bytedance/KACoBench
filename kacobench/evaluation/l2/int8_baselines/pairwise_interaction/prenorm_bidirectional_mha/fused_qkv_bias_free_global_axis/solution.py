# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference for prenorm_bidirectional_mha_fused_qkv_bias_free.

This is a simple, auditable INT8 numerical path:

1. Finite floating-point operands crossing the public operation boundary are
   quantized to INT8 with one per-tensor symmetric scale (amax/127). Attention
   mask ``-inf`` sentinels are preserved exactly.
2. Weights (qkv_weight, out_weight, norm_weight, norm_bias) are quantized once
   in build(); per-call activations (hidden, additive_bias) are quantized once
   at the start of run().
3. The forward computation (LayerNorm, QKV projection, attention softmax,
   output projection) runs in float32 on dequantized values.
4. No intermediate requantization, no per-channel scales, no calibration.

The math mirrors the reference oracle exactly:
    x = LayerNorm(hidden, norm_weight, norm_bias, eps)
    QKV = linear(x, qkv_weight)            # bias-free
    Q, K, V = split(QKV, 3, dim=-1)
    scores = Q @ K^T / sqrt(d) + additive_bias
    probs = softmax(scores, dim=-1)
    context = probs @ V
    out = linear(context, out_weight)      # bias-free
    return out
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_per_tensor_symmetric(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Quantize a float tensor to int8 using symmetric per-tensor scaling.

    scale = amax / 127   (or 1.0 for all-zero tensors)
    q = clamp(round_ties_to_even(value / scale), -127, 127)   # -128 unused
    """
    assert torch.isfinite(t).all(), "quantize requires finite inputs"
    t_f32 = t.detach().to(torch.float32)
    amax = t_f32.abs().max().item()
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(t_f32, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    # round-to-nearest, ties-to-even (PyTorch's round uses ties-to-even)
    q = torch.round(t_f32 / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _quantize_dequantize_additive_bias(t: torch.Tensor) -> torch.Tensor:
    """Quantize finite bias entries while preserving attention-mask ``-inf``."""
    assert not torch.isnan(t).any(), "additive bias contains NaN"
    assert not torch.isposinf(t).any(), "additive bias contains +inf"
    finite = torch.isfinite(t)
    result = t.detach().to(torch.float32).clone()
    if finite.any():
        q, scale = _quantize_per_tensor_symmetric(t[finite])
        result[finite] = _dequantize(q, scale)
    return result


class Solution:
    solution_id = "int8_per_tensor_prenorm_bidirectional_mha_fused_qkv_bias_free"

    def __init__(self, case_context) -> None:
        # Quantized weights populated by build().
        self._qw: dict[str, tuple[torch.Tensor, float]] = {}

        ci = case_context["case_input"]
        # Quantize every constant floating-point operand.
        self._qw = {}
        for name in ("qkv_weight", "out_weight", "norm_weight", "norm_bias"):
            w = ci[name]
            self._qw[name] = _quantize_per_tensor_symmetric(w)

    def forward(self, case_input: dict) -> torch.Tensor:
        # --- 1) Retrieve dequantized weights (build-time quantized). ---
        qkv_weight = _dequantize(*self._qw["qkv_weight"])
        out_weight = _dequantize(*self._qw["out_weight"])
        norm_weight = _dequantize(*self._qw["norm_weight"])
        norm_bias = _dequantize(*self._qw["norm_bias"])

        # --- 2) Quantize per-call floating-point operands at the boundary, then dequantize. ---
        hidden = case_input["hidden"]
        additive_bias = case_input["additive_bias"]
        heads = int(case_input["heads"])
        eps = float(case_input["norm_eps"])

        q_hidden, s_hidden = _quantize_per_tensor_symmetric(hidden)
        hidden_dq = _dequantize(q_hidden, s_hidden)

        bias_dq = _quantize_dequantize_additive_bias(additive_bias)

        # Ensure weights live on the same device as the activation.
        dev = hidden_dq.device
        qkv_weight = qkv_weight.to(dev)
        out_weight = out_weight.to(dev)
        norm_weight = norm_weight.to(dev)
        norm_bias = norm_bias.to(dev)
        bias_dq = bias_dq.to(dev)

        # --- 3) Forward pass in float32 on dequantized operands. ---
        # Pre-LayerNorm (biased).
        x = F.layer_norm(
            hidden_dq,
            (hidden_dq.shape[-1],),
            weight=norm_weight,
            bias=norm_bias,
            eps=eps,
        )

        # Fused bias-free QKV projection.
        qkv = F.linear(x, qkv_weight, None)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to (B, heads, T, D).
        bsz, tsz, _ = q.shape
        dim = q.shape[-1] // heads
        q = q.view(bsz, tsz, heads, dim).transpose(1, 2)
        k = k.view(bsz, tsz, heads, dim).transpose(1, 2)
        v = v.view(bsz, tsz, heads, dim).transpose(1, 2)

        # Full bidirectional attention with additive bias.
        scale_attn = dim**-0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale_attn
        scores = scores + bias_dq.to(scores.dtype)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        context = torch.matmul(probs, v)

        # Merge heads and bias-free output projection.
        context = context.transpose(1, 2).reshape(bsz, tsz, heads * dim)
        out = F.linear(context, out_weight, None)

        # Return in the dtype expected by the contract (the reference returns
        # in the call's tensor dtype; the oracle casts to `dtype` which matches
        # the input tensor dtype).
        return out.to(case_input["hidden"].dtype)


SOLUTION = Solution
