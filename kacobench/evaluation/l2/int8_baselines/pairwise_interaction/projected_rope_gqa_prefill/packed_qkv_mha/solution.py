# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for projected_rope_packed_qkv_prefill (MHA).

Quantizes every floating-point operand once (weights/biases/rope tables in build(),
per-run activation hidden in run()) with one scalar scale per tensor, dequantizes
to FP32, runs the native math in FP32, then returns BF16 branch output (pre-residual).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization helpers
# ---------------------------------------------------------------------------


def quantize_tensor(t: torch.Tensor):
    """Quantize a floating-point tensor to int8 with one per-tensor symmetric scale.

    Returns (q_int8, scale_fp32) where scale = amax/127 (or 1.0 for all-zero), and
    q = clamp(round(value / scale), -127, 127) with ties-to-even rounding.
    """
    assert torch.isfinite(t).all(), "quantize_tensor requires finite inputs"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=t.device)
        q = torch.zeros_like(t_f32, dtype=torch.int8)
    else:
        scale = (amax / 127.0).to(torch.float32)
        q = torch.round(t_f32 / scale)
        q = q.clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_tensor(q: torch.Tensor, scale) -> torch.Tensor:
    """Dequantize int8 tensor to FP32."""
    if not isinstance(scale, torch.Tensor):
        scale = torch.tensor(scale, dtype=torch.float32, device=q.device)
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class INT8Solution:
    solution_id = "int8_per_tensor_reference"

    def __init__(self, case_context) -> None:
        self._ready = False

        ci = case_context["case_input"]
        self._quantize_fixed(ci)

    def _quantize_fixed(self, case_input) -> None:
        def qtake(name):
            t = case_input[name]
            return quantize_tensor(t)

        (self.norm_weight_q, self.norm_weight_scale) = qtake("norm_weight")
        (self.packed_qkv_weight_q, self.packed_qkv_weight_scale) = qtake(
            "packed_qkv_weight"
        )
        (self.packed_qkv_bias_q, self.packed_qkv_bias_scale) = qtake("packed_qkv_bias")
        (self.o_weight_q, self.o_weight_scale) = qtake("o_weight")
        (self.rope_cos_q, self.rope_cos_scale) = qtake("rope_cos")
        (self.rope_sin_q, self.rope_sin_scale) = qtake("rope_sin")
        self._ready_device = case_input["hidden"].device
        self._ready = True

    # ----- build: quantize fixed weights / biases / rope tables once ---------

    # ----- run ---------------------------------------------------------------
    def forward(self, case_input) -> torch.Tensor:
        # ---- pull scalar inputs ----
        attention_scale = float(case_input["attention_scale"])
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        norm_eps = float(case_input["norm_eps"])
        hidden = case_input["hidden"]  # BF16, (1, T, C)
        device = hidden.device
        dtype_out = hidden.dtype  # BF16

        if (not self._ready) or (self._ready_device != device):
            self._quantize_fixed(case_input)

        T = hidden.shape[1]
        C = hidden.shape[2]
        head_dim = C // heads

        # ---- quantize activation hidden (per-tensor symmetric int8) ----
        hidden_q, hidden_scale = quantize_tensor(hidden)
        x = dequantize_tensor(hidden_q, hidden_scale)  # FP32 (1,T,C)

        # ---- dequantize fixed tensors (all in FP32) ----
        norm_w = dequantize_tensor(self.norm_weight_q, self.norm_weight_scale)  # (C,)
        qkv_w = dequantize_tensor(
            self.packed_qkv_weight_q, self.packed_qkv_weight_scale
        )  # (3C, C)
        qkv_b = dequantize_tensor(
            self.packed_qkv_bias_q, self.packed_qkv_bias_scale
        )  # (3C,)
        o_w = dequantize_tensor(self.o_weight_q, self.o_weight_scale)  # (C, C)
        rcos = dequantize_tensor(
            self.rope_cos_q, self.rope_cos_scale
        )  # (T, D=head_dim)
        rsin = dequantize_tensor(self.rope_sin_q, self.rope_sin_scale)  # (T, D)

        # ---- RMSNorm (FP32) ----
        # RMSNorm(x) = (x / rsqrt(mean(x^2) + eps)) * weight
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        normed = (
            x_f32 * torch.rsqrt(var + norm_eps) * norm_w.to(torch.float32)
        )  # (1,T,C) FP32

        # ---- Packed biased QKV projection (linear) ----
        qkv = F.linear(normed, qkv_w, qkv_b)  # (1,T,3C) FP32
        q, k, v = qkv.chunk(3, dim=-1)  # each (1,T,C) for MHA
        q = q.view(1, T, heads, head_dim).transpose(1, 2)  # (1,H,T,D)
        k = k.view(1, T, kv_heads, head_dim).transpose(1, 2)  # (1,KV,T,D)
        v = v.view(1, T, kv_heads, head_dim).transpose(1, 2)  # (1,KV,T,D)

        # ---- FP32 full-width split-half RoPE ----
        # rope_cos/sin are (T, head_dim) where the two halves are identical in
        # the provided table. _rope applies the NeoX split-half rotation:
        #   rotated = [-x[..., D/2:], x[..., :D/2]]
        #   y = x*cos + rotated*sin
        rotary_dim = rcos.shape[-1]  # == head_dim here (full-width)
        cos_b = rcos.view(1, 1, T, rotary_dim).to(torch.float32)
        sin_b = rsin.view(1, 1, T, rotary_dim).to(torch.float32)

        def apply_rope(t):
            half = rotary_dim // 2
            rot = torch.cat([-t[..., half:rotary_dim], t[..., :half]], dim=-1)
            rotated_full = t[..., :rotary_dim] * cos_b + rot * sin_b
            return torch.cat([rotated_full, t[..., rotary_dim:]], dim=-1)

        q = apply_rope(q)
        k = apply_rope(k)

        # ---- GQA head-repeat (MHA: no-op since kv_heads == heads) ----
        if kv_heads != heads:
            rep = heads // kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        # ---- Causal MHA (FP32) ----
        scores = torch.matmul(q, k.transpose(-2, -1)) * attention_scale
        causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.view(1, 1, T, T), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        context = torch.matmul(probs, v)  # (1,H,T,D)
        merged = context.transpose(1, 2).contiguous().view(1, T, C)

        # ---- Bias-free output projection ----
        branch = F.linear(merged, o_w, None)  # (1,T,C) FP32

        # ---- Return BF16 branch output (BEFORE residual add, per contract) ----
        return branch.to(dtype=dtype_out)


SOLUTION = INT8Solution
