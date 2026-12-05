# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference for Qwen-1.8B decoder-layer decode.

Quantizes every floating-point operand once at the public operation boundary
with per-tensor symmetric INT8 (scale = amax/127, round-ties-to-even, clamp
to [-127, 127]), dequantizes to float32, and runs the forward pass in float32.
Final outputs are cast back to BF16 to match the reference contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Symmetric per-tensor INT8 quantization with round-ties-to-even.

    Returns (q_int8, scale) where scale = amax/127 (or 1.0 for an all-zero
    tensor), and q = clamp(rint(x/scale), -127, 127) cast to int8. The -128
    code is intentionally unused.
    """
    xf = x.float()
    if not torch.all(xf.isfinite()):
        raise ValueError("quantize input must be finite")
    amax = float(xf.abs().max().item())
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(xf, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def _dequant(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm operating entirely in float32; x and weight are fp32."""
    var = x.square().mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def _split_half_rope_fp32(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Full-width split-half RoPE in fp32. rotated = [-x2, x1]."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def _linear_fp32(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """F.linear in fp32.  weight is [out, in]; x @ weight.T + bias."""
    y = torch.matmul(x, weight.t())
    if bias is not None:
        y = y + bias
    return y


class Qwen18DecoderInt8Solution:
    solution_id = "qwen18_decoder_layer_int8_ref"

    def __init__(self, case_context) -> None:
        """Pre-quantize every fixed floating-point operand (weights + rope tables)."""
        ci = case_context["case_input"]
        self.heads = int(ci["heads"])
        self.norm_eps = float(ci["norm_eps"])
        self.attention_scale = float(ci["attention_scale"])
        self.operation = str(ci["operation"])

        # Quantize fixed weights/biases (bf16 inputs) — per tensor, symmetric INT8.
        self.q_attn_out_w, self.s_attn_out_w = _quantize_per_tensor(
            ci["attention_out_weight"]
        )
        self.q_packed_qkv_w, self.s_packed_qkv_w = _quantize_per_tensor(
            ci["packed_qkv_weight"]
        )
        self.q_packed_qkv_b, self.s_packed_qkv_b = _quantize_per_tensor(
            ci["packed_qkv_bias"]
        )
        self.q_ffn_out_w, self.s_ffn_out_w = _quantize_per_tensor(ci["ffn_out_weight"])
        self.q_norm1_w, self.s_norm1_w = _quantize_per_tensor(ci["norm1_weight"])
        self.q_norm2_w, self.s_norm2_w = _quantize_per_tensor(ci["norm2_weight"])
        self.q_w1_w, self.s_w1_w = _quantize_per_tensor(ci["w1_weight"])
        self.q_w2_w, self.s_w2_w = _quantize_per_tensor(ci["w2_weight"])

        # Rope tables are FP32 — quantize them too (operands used in math).
        self.q_rope_cos, self.s_rope_cos = _quantize_per_tensor(ci["rope_cos"])
        self.q_rope_sin, self.s_rope_sin = _quantize_per_tensor(ci["rope_sin"])

    def _qkv_linear(self, x: torch.Tensor) -> torch.Tensor:
        """Fused packed-QKV linear in fp32 on dequantized operands,
        with bias added.  Returns fp32 tensor of shape [..., 3*H]."""
        w = _dequant(self.q_packed_qkv_w, self.s_packed_qkv_w)  # [3H, H]
        b = _dequant(self.q_packed_qkv_b, self.s_packed_qkv_b)  # [3H]
        return _linear_fp32(x, w, b)

    def _attention_out_linear(self, x: torch.Tensor) -> torch.Tensor:
        w = _dequant(self.q_attn_out_w, self.s_attn_out_w)  # [H, H]
        return _linear_fp32(x, w)

    def _ffn_w1(self, x: torch.Tensor) -> torch.Tensor:
        w = _dequant(self.q_w1_w, self.s_w1_w)  # [I, H]
        return _linear_fp32(x, w)

    def _ffn_w2(self, x: torch.Tensor) -> torch.Tensor:
        w = _dequant(self.q_w2_w, self.s_w2_w)  # [I, H]
        return _linear_fp32(x, w)

    def _ffn_out(self, x: torch.Tensor) -> torch.Tensor:
        w = _dequant(self.q_ffn_out_w, self.s_ffn_out_w)  # [H, I]
        return _linear_fp32(x, w)

    def forward(self, case_input) -> torch.Tensor:
        # --- Quantize runtime-varying inputs at the public boundary ------
        q_hidden, s_hidden = _quantize_per_tensor(case_input["hidden"])
        q_prior_k, s_prior_k = _quantize_per_tensor(case_input["prior_k"])
        q_prior_v, s_prior_v = _quantize_per_tensor(case_input["prior_v"])

        # --- Dequantize everything to fp32 for the numerics --------------
        hidden_f = _dequant(q_hidden, s_hidden)  # [B, T, H]  (T=1)
        prior_k_f = _dequant(q_prior_k, s_prior_k)  # [B, H, L, D]
        prior_v_f = _dequant(q_prior_v, s_prior_v)
        norm1_w = _dequant(self.q_norm1_w, self.s_norm1_w)
        norm2_w = _dequant(self.q_norm2_w, self.s_norm2_w)
        rope_cos = _dequant(self.q_rope_cos, self.s_rope_cos)
        rope_sin = _dequant(self.q_rope_sin, self.s_rope_sin)

        B, T, H = hidden_f.shape
        heads = self.heads
        D = H // heads
        eps = self.norm_eps
        scale = self.attention_scale

        # --- RMSNorm 1 ---------------------------------------------------
        normed = _rms_norm_fp32(hidden_f, norm1_w, eps)  # [B, T, H]

        # --- Packed QKV linear -> split -> reshape to [B, heads, T, D] ---
        qkv = self._qkv_linear(normed)  # [B, T, 3H]
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, T, H]
        q = q.view(B, T, heads, D).transpose(1, 2)  # [B, heads, T, D]
        k = k.view(B, T, heads, D).transpose(1, 2)
        v = v.view(B, T, heads, D).transpose(1, 2)

        # --- RoPE (full-width split-half, fp32) --------------------------
        cos_b = rope_cos.view(1, 1, T, D)
        sin_b = rope_sin.view(1, 1, T, D)
        q = _split_half_rope_fp32(q, cos_b, sin_b)
        k = _split_half_rope_fp32(k, cos_b, sin_b)

        # --- Append current k, v to cache (decode) -----------------------
        k = torch.cat((prior_k_f, k), dim=2)  # [B, heads, L+T, D]
        v = torch.cat((prior_v_f, v), dim=2)

        # --- Causal MHA (single query, no causal mask needed) ------------
        # scores = q @ k^T * scale   in fp32
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [B, heads, T, L+T]
        probs = torch.softmax(scores, dim=-1)  # fp32
        context = torch.matmul(probs, v)  # [B, heads, T, D]  fp32
        context = context.transpose(1, 2).reshape(B, T, H)  # [B, T, H]

        # --- Output projection + residual 1 ------------------------------
        attn_update = self._attention_out_linear(context)  # [B, T, H]
        after_attn = hidden_f + attn_update  # residual in fp32

        # --- RMSNorm 2 ---------------------------------------------------
        ffn_in = _rms_norm_fp32(after_attn, norm2_w, eps)

        # --- SwiGLU FFN: w1 * silu(w2) then ffn_out ---------------------
        w1 = self._ffn_w1(ffn_in)  # [B, T, I]
        w2 = self._ffn_w2(ffn_in)
        ffn_hidden = w1 * F.silu(w2)
        ffn_update = self._ffn_out(ffn_hidden)  # [B, T, H]
        output = after_attn + ffn_update  # [B, T, H]

        # --- Concatenate flat(output), flat(k), flat(v) as in reference --
        # Reference returns bf16 flat concatenation.  We cast to bf16.
        out_bf16 = output.to(torch.bfloat16)
        k_bf16 = k.to(torch.bfloat16)
        v_bf16 = v.to(torch.bfloat16)
        return torch.cat((out_bf16.reshape(-1), k_bf16.reshape(-1), v_bf16.reshape(-1)))


SOLUTION = Qwen18DecoderInt8Solution
