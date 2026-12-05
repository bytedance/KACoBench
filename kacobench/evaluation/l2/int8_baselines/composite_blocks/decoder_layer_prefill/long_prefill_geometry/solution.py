# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference implementation for Qwen-1.8B decoder-layer prefill.

Quantizes each floating-point operand (weights and activation) once at the public
operation boundary with one scale per tensor, dequantizes to float32, then runs
the layer in float32. Returns the final hidden in the input dtype (BF16) on the
input device.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Per-tensor symmetric INT8 quantize / dequantize.                            #
# --------------------------------------------------------------------------- #
def _quantize_tensor(t: torch.Tensor):
    """Quantize a finite floating-point tensor to INT8 with one scalar scale.

    Returns (q_int8, scale) where scale is a Python float.
    - amax = max(abs(t)) over the whole tensor
    - scale = amax / 127 if amax > 0 else 1.0
    - q = clamp(round_ties_to_even(t / scale), -127, 127) cast to int8
    -128 is never used.
    """
    assert torch.isfinite(t).all(), "quantize input must be finite"
    t_f32 = t.detach().to(torch.float32)
    amax = t_f32.abs().max().item()
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(t_f32, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    # round-to-nearest ties-to-even is PyTorch's default rounding mode for .round()
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


# --------------------------------------------------------------------------- #
# Layer components in float32.                                                #
# --------------------------------------------------------------------------- #
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x: (B, T, H) float32; weight: (H,) float32. Returns float32 same shape."""
    var = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    xn = x.to(torch.float32) * torch.rsqrt(var + eps)
    return xn * weight.to(torch.float32)


def _split_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Full-width split-half (NeoX-style) RoPE applied in float32.

    x:   (B, H, T, D) float32, D is the full head dim (cos/sin cover it fully).
    cos: (T, D) float32
    sin: (T, D) float32

    rotate_half(x) = [-x[..., D/2:], x[..., :D/2]]
    x_rot = x*cos + rotate_half(x)*sin
    Returns same shape/dtype as x.
    """
    d = x.shape[-1]
    d2 = d // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    rh = torch.cat([-x2, x1], dim=-1)
    # cos/sin are (T, D) -> view as (1, 1, T, D) for broadcast over (B, H, T, D)
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    return x * c + rh * s


def _causal_softmax(scores: torch.Tensor) -> torch.Tensor:
    """scores: (B, H, T, T) float32. Applies causal mask then softmax in float32."""
    T = scores.shape[-1]
    # lower-triangular mask (including diagonal)
    mask = torch.ones(T, T, dtype=torch.bool, device=scores.device).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    return F.softmax(scores, dim=-1, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# Solution.                                                                   #
# --------------------------------------------------------------------------- #
class Qwen18DecoderLayerInt8:
    solution_id = "qwen18_decoder_layer_prefill_int8_ref"

    def __init__(self, case_context):
        # Pre-quantize the fixed weights on the input device.
        ci = case_context["case_input"]
        device = ci["hidden"].device
        self.device = device
        self.norm_eps = float(ci["norm_eps"])
        self.heads = int(ci["heads"])
        self.attention_scale = float(ci["attention_scale"])
        self.head_dim = ci["hidden"].shape[-1] // self.heads  # 2048/16=128

        def _qt(t):
            t = t.to(device)
            q, s = _quantize_tensor(t)
            return q, s

        (self.q_norm1_w, self.s_norm1_w) = _qt(ci["norm1_weight"])
        (self.q_norm2_w, self.s_norm2_w) = _qt(ci["norm2_weight"])
        (self.q_packed_qkv_w, self.s_packed_qkv_w) = _qt(ci["packed_qkv_weight"])
        (self.q_packed_qkv_b, self.s_packed_qkv_b) = _qt(ci["packed_qkv_bias"])
        (self.q_attn_out_w, self.s_attn_out_w) = _qt(ci["attention_out_weight"])
        (self.q_w1_w, self.s_w1_w) = _qt(ci["w1_weight"])
        (self.q_w2_w, self.s_w2_w) = _qt(ci["w2_weight"])
        (self.q_ffn_out_w, self.s_ffn_out_w) = _qt(ci["ffn_out_weight"])
        # RoPE tables are FP32 fixed state (not in activation_keys); quantize them too.
        (self.q_rope_cos, self.s_rope_cos) = _qt(ci["rope_cos"])
        (self.q_rope_sin, self.s_rope_sin) = _qt(ci["rope_sin"])

    def forward(self, case_input):
        device = case_input["hidden"].device
        heads = self.heads
        head_dim = self.head_dim
        eps = self.norm_eps
        attn_scale = self.attention_scale
        out_dtype = case_input["hidden"].dtype  # BF16
        B, T, H = case_input["hidden"].shape

        # ---- Quantize the fresh activation (hidden) at the op boundary. ----
        q_hidden, s_hidden = _quantize_tensor(case_input["hidden"])
        x = _dequantize(q_hidden, s_hidden)  # (B,T,H) float32
        residual = x.clone()

        # ---- Dequantize fixed weights once. ----
        norm1_w = _dequantize(self.q_norm1_w, self.s_norm1_w)
        norm2_w = _dequantize(self.q_norm2_w, self.s_norm2_w)
        packed_qkv_w = _dequantize(self.q_packed_qkv_w, self.s_packed_qkv_w)  # (3H, H)
        packed_qkv_b = _dequantize(self.q_packed_qkv_b, self.s_packed_qkv_b)  # (3H,)
        attn_out_w = _dequantize(self.q_attn_out_w, self.s_attn_out_w)  # (H, H)
        w1_w = _dequantize(self.q_w1_w, self.s_w1_w)  # (I, H)
        w2_w = _dequantize(self.q_w2_w, self.s_w2_w)  # (I, H)
        ffn_out_w = _dequantize(self.q_ffn_out_w, self.s_ffn_out_w)  # (H, I)

        # RoPE tables are dequantized to float32 for the FP32 RoPE computation.
        rope_cos = _dequantize(self.q_rope_cos, self.s_rope_cos)
        rope_sin = _dequantize(self.q_rope_sin, self.s_rope_sin)

        # =================================================================== #
        # Attention block.                                                    #
        # =================================================================== #
        xn = _rms_norm(x, norm1_w, eps)  # (B,T,H) f32

        # Packed QKV projection (linear: out = x @ W^T + b, W is (out, in)).
        qkv = F.linear(xn, packed_qkv_w, packed_qkv_b)  # (B,T,3H) f32
        q, k, v = qkv.split(H, dim=-1)  # each (B,T,H)

        # Reshape to (B, heads, T, head_dim)
        q = q.view(B, T, heads, head_dim).transpose(1, 2).contiguous()  # (B,H,T,D)
        k = k.view(B, T, heads, head_dim).transpose(1, 2).contiguous()
        v = v.view(B, T, heads, head_dim).transpose(1, 2).contiguous()

        # FP32 full-width split-half RoPE, restored to Q/K dtype (which is f32 here).
        q = _split_half_rope(q, rope_cos, rope_sin)
        k = _split_half_rope(k, rope_cos, rope_sin)

        # Causal MHA in float32.
        scores = torch.matmul(q, k.transpose(-2, -1)) * attn_scale  # (B,H,T,T)
        probs = _causal_softmax(scores)  # (B,H,T,T) f32
        context = torch.matmul(probs, v)  # (B,H,T,D)
        context = context.transpose(1, 2).contiguous().view(B, T, H)  # (B,T,H)

        # Bias-free output projection + residual.
        attn_out = F.linear(context, attn_out_w, None)  # (B,T,H)
        x = residual + attn_out  # residual add in f32
        residual = x.clone()

        # =================================================================== #
        # FFN block (SwiGLU).                                                 #
        # =================================================================== #
        xn = _rms_norm(x, norm2_w, eps)  # (B,T,H)

        # w1 and w2 are both (intermediate, H); card says "w1 * SiLU(w2)", i.e.
        # the SiLU is applied to w2's output and the result multiplies w1's output.
        up = F.linear(xn, w1_w, None)  # (B,T,I)
        gate = F.linear(xn, w2_w, None)  # (B,T,I)
        h = up * F.silu(gate)  # (B,T,I)

        # Bias-free down projection.
        ffn_out = F.linear(h, ffn_out_w, None)  # (B,T,H)
        x = residual + ffn_out

        # Return on the input device in the original BF16 dtype.
        return x.to(out_dtype)


SOLUTION = Qwen18DecoderLayerInt8
