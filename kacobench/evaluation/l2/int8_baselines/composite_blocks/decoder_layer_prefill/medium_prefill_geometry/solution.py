# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality reference for qwen18_decoder_layer_prefill.

Quantizes every floating-point operand once at the public operation boundary
(weights in build(), activations in run()), dequantizes to float32, runs the
complete Qwen-1.8B decoder layer in float32, and returns the bf16 output.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_per_tensor(x: torch.Tensor):
    """Symmetric per-tensor INT8 quantization with ties-to-even rounding.

    Returns (q_int8, scale) where scale is a Python float. For all-zero tensors
    scale is 1.0 per spec. -128 is unused (clamp to [-127, 127]).
    """
    assert x.is_floating_point(), "only float tensors are quantized"
    work = x.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(work).all().item()):
        raise ValueError("quantize: input is non-finite")
    amax = float(work.abs().amax().item())
    if amax > 0.0:
        scale = amax / 127.0
    else:
        scale = 1.0
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm: x * rsqrt(mean(x^2, -1) + eps) * weight. All in float32."""
    xf = x.to(torch.float32)
    var = xf.square().mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    return normed * weight.to(torch.float32)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Full-width split-half RoPE in float32.

    x: (B, H, S, D) cos/sin: broadcastable to x (provided as (S, D) reshaped).
    The rotated half is [-x2, x1] (split-half rotate_half).
    """
    xf = x.to(torch.float32)
    half = xf.shape[-1] // 2
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return xf * cos.to(torch.float32) + rotated * sin.to(torch.float32)


def _linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """F.linear in float32."""
    w = weight.to(torch.float32)
    out = F.linear(x.to(torch.float32), w)
    if bias is not None:
        out = out + bias.to(torch.float32)
    return out


class Qwen18DecoderInt8Solution:
    solution_id = "qwen18_decoder_layer_int8_ref"

    def __init__(self, case_context) -> None:
        # Cached quantized (int8, scale) pairs for fixed-state tensors populated by build().
        self._fixed: dict[str, tuple[torch.Tensor, float]] = {}
        self._attention_scale: float = 0.0
        self._norm_eps: float = 0.0
        self._heads: int = 0
        self._built = False

        ci = case_context["case_input"]
        device = ci["hidden"].device

        def qq(name: str):
            return _quantize_per_tensor(ci[name].to(device))

        # All fixed operator-state floating-point tensors are quantized once here.
        for name in (
            "norm1_weight",
            "packed_qkv_weight",
            "packed_qkv_bias",
            "attention_out_weight",
            "norm2_weight",
            "w1_weight",
            "w2_weight",
            "ffn_out_weight",
            "rope_cos",
            "rope_sin",
        ):
            self._fixed[name] = qq(name)

        self._attention_scale = float(ci["attention_scale"])
        self._norm_eps = float(ci["norm_eps"])
        self._heads = int(ci["heads"])
        self._built = True

    def forward(self, case_input) -> torch.Tensor:
        # Pull fixed quantized state (build may have been skipped in simple tests;
        # in that event, quantize fixed state lazily from case_input itself).
        if not self._built:
            self.build({"case_input": case_input})

        device = case_input["hidden"].device
        heads = self._heads
        eps = self._norm_eps
        attn_scale = self._attention_scale

        def dq(name: str) -> torch.Tensor:
            q, s = self._fixed[name]
            return _dequantize(q.to(device), s)

        norm1_w = dq("norm1_weight")
        qkv_w = dq("packed_qkv_weight")
        qkv_b = dq("packed_qkv_bias")
        o_w = dq("attention_out_weight")
        norm2_w = dq("norm2_weight")
        w1_w = dq("w1_weight")
        w2_w = dq("w2_weight")
        ffn_out_w = dq("ffn_out_weight")
        rope_cos = dq("rope_cos")
        rope_sin = dq("rope_sin")

        # Quantize the runtime activation once at the boundary, then dequantize to fp32.
        hidden_q, hidden_s = _quantize_per_tensor(case_input["hidden"])
        hidden = _dequantize(hidden_q.to(device), hidden_s)

        B, S, H = hidden.shape
        D = H // heads

        # ---- RMSNorm 1 ----
        normed = _rms_norm(hidden, norm1_w, eps)

        # ---- Packed QKV projection with bias ----
        qkv = _linear(normed, qkv_w, qkv_b)  # (B, S, 3H)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to (B, heads, S, D)
        q = q.view(B, S, heads, D).transpose(1, 2).contiguous()
        k = k.view(B, S, heads, D).transpose(1, 2).contiguous()
        v = v.view(B, S, heads, D).transpose(1, 2).contiguous()

        # ---- RoPE on Q and K only (full-width split-half, FP32, restored to fp32) ----
        # rope_cos/sin are (S, D) -> (1, 1, S, D)
        cos_t = rope_cos.view(1, 1, S, D)
        sin_t = rope_sin.view(1, 1, S, D)
        q = _rope(q, cos_t, sin_t)
        k = _rope(k, cos_t, sin_t)

        # ---- Causal MHA ----
        # scores in fp32
        scores = torch.matmul(q, k.transpose(-1, -2)) * attn_scale  # (B, heads, S, S)
        causal = torch.tril(torch.ones(S, S, device=device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.view(1, 1, S, S), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)  # (B, heads, S, D)
        context = context.transpose(1, 2).contiguous().view(B, S, H)

        # ---- Output projection (no bias) + residual ----
        attn_update = _linear(context, o_w, None)
        after_attn = hidden + attn_update

        # ---- RMSNorm 2 ----
        ffn_in = _rms_norm(after_attn, norm2_w, eps)

        # ---- SwiGLU FFN: w1 * silu(w2) ----
        w1 = _linear(ffn_in, w1_w, None)
        w2 = _linear(ffn_in, w2_w, None)
        ffn_gate = w1 * F.silu(w2)
        ffn_out = _linear(ffn_gate, ffn_out_w, None)

        output = after_attn + ffn_out

        # Return in the contract dtype (bf16, matching hidden.dtype).
        return output.to(case_input["hidden"].dtype)


SOLUTION = Qwen18DecoderInt8Solution
