# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for projected_rope_separate_qkv_decode_cache_update.

Per-tensor symmetric INT8 quantization: each floating-point operand (weights and
activations used in numerical computation) is quantized to int8 with one scalar
scale per tensor at the public operation boundary.  Math runs on dequantized
float32 values, then the output is cast back to bf16 to match the contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization helpers
# ---------------------------------------------------------------------------


def _quantize_tensor(x: torch.Tensor):
    """Quantize a finite floating-point tensor to int8 with per-tensor scale.

    Returns (q, scale) where q is int8 and scale is a Python float such that
    dequantized = q.float() * scale reconstructs the symmetrically-quantized
    values.  -128 is unused; zero tensors use scale = 1.0.
    """
    assert torch.isfinite(x).all(), "quantize requires finite inputs"
    xf = x.float().contiguous()
    amax = xf.abs().max().item()
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(xf, dtype=torch.int8)
    else:
        scale = amax / 127.0
        # round-to-nearest, ties-to-even is torch.round's default
        q = torch.clamp(torch.round(xf / scale), -127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Numerics (all in float32 on dequantized values)
# ---------------------------------------------------------------------------


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # x, weight are float32
    in_dtype = x.dtype  # expect float32
    xf = x.float()
    var = xf.square().mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    return (normed * weight.float()).to(in_dtype)


def _rope_full(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE over the full last dimension (rotary_dim == x.shape[-1])."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Bias-free linear: x @ weight^T, float32."""
    return F.linear(x, weight)


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class Int8SeparateQKVMhaSolution:
    solution_id = "int8_separate_qkv_mha_ref"

    def __init__(self, case_context) -> None:
        self._built = False
        # Quantized (int8) weights + scalar scales
        self._qw = {"q": None, "k": None, "v": None, "o": None}
        self._qs = {"q": None, "k": None, "v": None, "o": None}
        self._norm_w_q = None
        self._norm_w_s = None
        self._rope_cos_q = None
        self._rope_cos_s = None
        self._rope_sin_q = None
        self._rope_sin_s = None

        ci = case_context["case_input"]
        device = ci["hidden"].device

        def grab(name):
            return ci[name].detach().to(device)

        # Quantize weights (fixed state) once, on the input device.
        for key in ("q", "k", "v", "o"):
            w = grab(f"{key}_weight")
            q, s = _quantize_tensor(w)
            self._qw[key] = q
            self._qs[key] = s

        nw = grab("norm_weight")
        self._norm_w_q, self._norm_w_s = _quantize_tensor(nw)

        rc = grab("rope_cos")
        self._rope_cos_q, self._rope_cos_s = _quantize_tensor(rc)

        rs = grab("rope_sin")
        self._rope_sin_q, self._rope_sin_s = _quantize_tensor(rs)

        self._built = True

    def forward(self, case_input) -> torch.Tensor:
        # --- Read scalar / integer metadata (do not quantize discrete control) ---
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])
        device = case_input["hidden"].device

        # --- Move / ensure device contiguity for runtime tensors ---
        hidden = case_input["hidden"].detach().to(device)
        prior_k = case_input["prior_k"].detach().to(device)
        prior_v = case_input["prior_v"].detach().to(device)

        # --- Quantize runtime activations at the public boundary ---
        hidden_q, hidden_s = _quantize_tensor(hidden)
        prior_k_q, prior_k_s = _quantize_tensor(prior_k)
        prior_v_q, prior_v_s = _quantize_tensor(prior_v)

        # --- Dequantize everything to float32 for math ---
        h = _dequantize(hidden_q, hidden_s)
        pk = _dequantize(prior_k_q, prior_k_s)
        pv = _dequantize(prior_v_q, prior_v_s)

        q_weight = _dequantize(self._qw["q"], self._qs["q"])
        k_weight = _dequantize(self._qw["k"], self._qs["k"])
        v_weight = _dequantize(self._qw["v"], self._qs["v"])
        o_weight = _dequantize(self._qw["o"], self._qs["o"])
        norm_w = _dequantize(self._norm_w_q, self._norm_w_s)
        rope_cos = _dequantize(self._rope_cos_q, self._rope_cos_s)
        rope_sin = _dequantize(self._rope_sin_q, self._rope_sin_s)

        B, T, H = h.shape
        # Head geometry inferred from projection output / heads count, matching reference.
        head_dim = q_weight.shape[0] // heads
        assert kv_heads == heads, "this MHA case has kv_heads == heads"

        # --- RMSNorm ---
        normed = _rms_norm(h, norm_w, norm_eps)

        # --- QKV projections (bias-free) ---
        q = _linear(normed, q_weight).view(B, T, heads, head_dim).transpose(1, 2)
        k = _linear(normed, k_weight).view(B, T, kv_heads, head_dim).transpose(1, 2)
        v = _linear(normed, v_weight).view(B, T, kv_heads, head_dim).transpose(1, 2)

        # --- RoPE on the full head_dim (rotary_dim == cos.shape[-1] == head_dim here) ---
        # rope_cos/sin are stored as (1, 1, rotary_dim); reshape to broadcast over (B,H,T,D).
        rotary_dim = rope_cos.shape[-1]
        cos = rope_cos.view(1, 1, T, rotary_dim)
        sin = rope_sin.view(1, 1, T, rotary_dim)
        # Partial RoPE: rotate the leading rotary_dim subspace, leave trailing dims alone.
        q_rot = _rope_full(q[..., :rotary_dim], cos, sin)
        k_rot = _rope_full(k[..., :rotary_dim], cos, sin)
        if rotary_dim < head_dim:
            q = torch.cat([q_rot, q[..., rotary_dim:]], dim=-1)
            k = torch.cat([k_rot, k[..., rotary_dim:]], dim=-1)
        else:
            q = q_rot
            k = k_rot

        # --- Append to KV cache ---
        updated_k = torch.cat([pk, k], dim=2)
        updated_v = torch.cat([pv, v], dim=2)

        # --- GQA expansion: repeat KV heads -> query heads ---
        repeat = heads // kv_heads
        keys = updated_k.repeat_interleave(repeat, dim=1)
        values = updated_v.repeat_interleave(repeat, dim=1)

        # --- Attention (single-token decode: no causal mask needed, Q length is 1) ---
        # Use explicit float32 matmul-softmax-matmul (deterministic, no fused kernels).
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, values)

        # --- Output projection ---
        merged = context.transpose(1, 2).reshape(B, T, -1)
        branch = _linear(merged, o_weight)

        # --- Concatenate outputs (matching reference return contract) and cast to bf16 ---
        out = torch.cat(
            [
                branch.reshape(-1),
                updated_k.reshape(-1),
                updated_v.reshape(-1),
            ]
        ).to(torch.bfloat16)
        return out


SOLUTION = Int8SeparateQKVMhaSolution
