# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality reference for qwen18_decoder_layer_decode_cache_update.

Quantizes every floating-point operand used for numerical computation once at the public
boundary with a single scale per tensor (symmetric, range [-127, 127], -128 unused,
round-ties-to-even), dequantizes to float32, then runs the native Qwen-1.8B decoder
layer math in float32 and returns the concatenated bf16 output (hidden output, new K, new V).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization helpers.
# ---------------------------------------------------------------------------


def _quantize_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Quantize a finite floating-point tensor to int8 with one scalar scale.

    scale = amax / 127 for a nonzero tensor, scale = 1.0 for an all-zero tensor.
    q = clamp(round_ties_to_even(value / scale), -127, 127) as int8.
    """
    assert torch.isfinite(x).all(), "quantization requires finite inputs"
    amax = x.detach().float().abs().max().item()
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(x, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    q = torch.clamp(torch.round(x.float() / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize_per_tensor(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Reference math kernels (all in float32), mirroring frozen_l2_qwen_decoder.py.
# ---------------------------------------------------------------------------


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return norm * weight.float()


def _rope_fp32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Full-width split-half RoPE in float32."""
    xf = x.float()
    half = xf.shape[-1] // 2
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return xf * cos.float() + rotated * sin.float()


def _linear_fp32(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """F.linear but operating on float32 dequantized tensors."""
    out = x.float() @ weight.float().t()
    if bias is not None:
        out = out + bias.float()
    return out


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class Qwen18DecoderInt8Solution:
    solution_id = "qwen18_decoder_layer_int8_ref"

    def __init__(self, case_context) -> None:
        # Pre-quantized fixed-state tensors (populated in build).
        self._fixed_q: dict[str, torch.Tensor] = {}
        self._fixed_scale: dict[str, float] = {}
        self._heads: int = 0
        self._norm_eps: float = 0.0
        self._attention_scale: float = 0.0
        self._device: torch.device | None = None
        self._out_dtype: torch.dtype = torch.bfloat16

        ci = case_context["case_input"]
        self._device = ci["hidden"].device
        self._heads = int(ci["heads"])
        self._norm_eps = float(ci["norm_eps"])
        self._attention_scale = float(ci["attention_scale"])

        # All fixed floating-point state tensors (the rest are scalars / runtime).
        fixed_tensor_keys = [
            "attention_out_weight",
            "ffn_out_weight",
            "norm1_weight",
            "norm2_weight",
            "packed_qkv_bias",
            "packed_qkv_weight",
            "rope_cos",
            "rope_sin",
            "w1_weight",
            "w2_weight",
        ]
        for key in fixed_tensor_keys:
            t = ci[key]
            q, s = _quantize_per_tensor(t)
            # Keep int8 tensors on the same device so dequant is a no-op copy.
            self._fixed_q[key] = q.to(self._device)
            self._fixed_scale[key] = s

    # -- build: pre-quantize all fixed operator-state tensors -----------------

    # -- run: quantize runtime tensors, dequantize all, execute in fp32 ------
    def forward(self, case_input: dict[str, Any]) -> torch.Tensor:
        dev = self._device

        # --- 1. Quantize runtime operands (hidden, prior_k, prior_v) ---------
        hidden = case_input["hidden"]
        prior_k = case_input["prior_k"]
        prior_v = case_input["prior_v"]

        q_hidden, s_hidden = _quantize_per_tensor(hidden)
        q_prior_k, s_prior_k = _quantize_per_tensor(prior_k)
        q_prior_v, s_prior_v = _quantize_per_tensor(prior_v)

        # --- 2. Dequantize every operand to float32 on device ---------------
        def fd(key: str) -> torch.Tensor:
            return _dequantize_per_tensor(
                self._fixed_q[key], self._fixed_scale[key]
            ).to(dev)

        hidden_f = _dequantize_per_tensor(q_hidden.to(dev), s_hidden)
        prior_k_f = _dequantize_per_tensor(q_prior_k.to(dev), s_prior_k)
        prior_v_f = _dequantize_per_tensor(q_prior_v.to(dev), s_prior_v)

        norm1_w_f = fd("norm1_weight")
        norm2_w_f = fd("norm2_weight")
        qkv_w_f = fd("packed_qkv_weight")
        qkv_b_f = fd("packed_qkv_bias")
        attn_out_w_f = fd("attention_out_weight")
        w1_w_f = fd("w1_weight")
        w2_w_f = fd("w2_weight")
        ffn_out_w_f = fd("ffn_out_weight")
        rope_cos_f = fd("rope_cos")
        rope_sin_f = fd("rope_sin")

        heads = self._heads
        eps = self._norm_eps
        attn_scale = self._attention_scale

        # --- 3. Execute decoder layer in float32 ----------------------------
        # RMSNorm 1
        normed = _rms_norm_fp32(hidden_f, norm1_w_f, eps)

        # Packed QKV projection with bias
        qkv = _linear_fp32(normed, qkv_w_f, qkv_b_f)
        q, k, v = qkv.chunk(3, dim=-1)

        B, T, H_dim = hidden_f.shape
        dim = H_dim // heads
        q = q.view(B, T, heads, dim).transpose(1, 2)
        k = k.view(B, T, heads, dim).transpose(1, 2)
        v = v.view(B, T, heads, dim).transpose(1, 2)

        # RoPE (full-width split-half, fp32). rope_cos/sin are (1, H_dim);
        # reshape to (1,1,T,dim) for broadcast against (B,heads,T,dim).
        cos_t = rope_cos_f.view(1, 1, T, dim)
        sin_t = rope_sin_f.view(1, 1, T, dim)
        q = _rope_fp32(q, cos_t, sin_t)
        k = _rope_fp32(k, cos_t, sin_t)

        # Append to KV cache
        k = torch.cat((prior_k_f, k), dim=2)
        v = torch.cat((prior_v_f, v), dim=2)

        # Causal MHA (single-query decode: no causal mask needed because only one query
        # attends to all prior keys + its own key, which is trivially causal).
        scores = torch.matmul(q, k.transpose(-1, -2)) * attn_scale
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)
        context = context.transpose(1, 2).reshape(B, T, H_dim)

        # Attention output projection (bias-free) + residual
        attn_update = _linear_fp32(context, attn_out_w_f, None)
        after_attn = hidden_f + attn_update

        # RMSNorm 2
        ffn_in = _rms_norm_fp32(after_attn, norm2_w_f, eps)

        # SwiGLU FFN: w1 * SiLU(w2), then down projection (all bias-free) + residual.
        g1 = _linear_fp32(ffn_in, w1_w_f, None)
        g2 = _linear_fp32(ffn_in, w2_w_f, None)
        ffn_hidden = g1 * F.silu(g2)
        ffn_out = _linear_fp32(ffn_hidden, ffn_out_w_f, None)
        output = after_attn + ffn_out

        # --- 4. Cast back to bf16 and return flattened concat ---------------
        output_bf = output.to(self._out_dtype)
        k_bf = k.to(self._out_dtype)
        v_bf = v.to(self._out_dtype)
        return torch.cat((output_bf.reshape(-1), k_bf.reshape(-1), v_bf.reshape(-1)))


SOLUTION = Qwen18DecoderInt8Solution
