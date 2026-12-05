# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for the Qwen-1.8B decoder-layer prefill.

Per-tensor symmetric INT8 with round-ties-to-even, -128 unused. Weights (and the
fixed RoPE tables) are quantized once in ``build``; the per-call activation
``hidden`` is quantized once at the entry to ``run``. All arithmetic is then
performed in float32 on the dequantized values — no re-quantization of
intermediates.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 helpers
# ---------------------------------------------------------------------------


def _quantize_tensor(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Quantize a finite floating-point tensor to int8 with one scalar scale.

    Returns ``(q_int8, scale)`` where ``scale = amax / 127`` (or 1.0 for an
    all-zero tensor) and ``q = round_ties_to_even(x / scale)`` clamped to
    ``[-127, 127]``.  The -128 code point is intentionally unused.
    """
    assert torch.isfinite(x).all(), "quantize input must be finite"
    amax = float(x.abs().max().item())
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(x, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    # scale_q = value/scale; round half to even (banker's rounding); torch.round
    # uses ties-to-even by default.
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    """Dequantize an int8 tensor back to float32 via ``q * scale``."""
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Decoder-layer math on float32 (dequantized) operands
# ---------------------------------------------------------------------------


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm: x * rsqrt(mean(x^2, -1) + eps) * weight  (float32 in/out)."""
    xf = x.float()
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return normed * weight.float()


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Full-width split-half RoPE in float32."""
    half = x.shape[-1] // 2
    xf = x.float()
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return xf * cos.float() + rotated * sin.float()


def _linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """``F.linear`` on float32 inputs (weight is ``[out, in]``)."""
    return F.linear(x.float(), weight.float(), None if bias is None else bias.float())


# ---------------------------------------------------------------------------
# SOLUTION
# ---------------------------------------------------------------------------


class Qwen18DecoderInt8Solution:
    solution_id = "qwen18_decoder_prefill_int8"

    def __init__(self, case_context) -> None:
        # Quantized (q_int8, scale) pairs for every fixed FP tensor in the
        # contract, populated by ``build``.
        self._w_qkv_q: torch.Tensor | None = None
        self._w_qkv_scale: float = 1.0
        self._b_qkv_q: torch.Tensor | None = None
        self._b_qkv_scale: float = 1.0
        self._w_o_q: torch.Tensor | None = None
        self._w_o_scale: float = 1.0
        self._w1_q: torch.Tensor | None = None
        self._w1_scale: float = 1.0
        self._w2_q: torch.Tensor | None = None
        self._w2_scale: float = 1.0
        self._w_down_q: torch.Tensor | None = None
        self._w_down_scale: float = 1.0
        self._n1_q: torch.Tensor | None = None
        self._n1_scale: float = 1.0
        self._n2_q: torch.Tensor | None = None
        self._n2_scale: float = 1.0
        self._rc_q: torch.Tensor | None = None
        self._rc_scale: float = 1.0
        self._rs_q: torch.Tensor | None = None
        self._rs_scale: float = 1.0

        ci = case_context["case_input"]

        def qq(name: str) -> tuple[torch.Tensor, float]:
            return _quantize_tensor(ci[name].detach())

        self._w_qkv_q, self._w_qkv_scale = qq("packed_qkv_weight")
        self._b_qkv_q, self._b_qkv_scale = qq("packed_qkv_bias")
        self._w_o_q, self._w_o_scale = qq("attention_out_weight")
        self._w1_q, self._w1_scale = qq("w1_weight")
        self._w2_q, self._w2_scale = qq("w2_weight")
        self._w_down_q, self._w_down_scale = qq("ffn_out_weight")
        self._n1_q, self._n1_scale = qq("norm1_weight")
        self._n2_q, self._n2_scale = qq("norm2_weight")
        self._rc_q, self._rc_scale = qq("rope_cos")
        self._rs_q, self._rs_scale = qq("rope_sin")

    # ---- build: quantize fixed weights / RoPE tables once -----------------

    # ---- run --------------------------------------------------------------
    def forward(self, case_input: dict[str, Any]) -> torch.Tensor:
        # --- dequantize fixed tensors (weights / RoPE) into float32 --------
        w_qkv = _dequantize(self._w_qkv_q, self._w_qkv_scale)
        b_qkv = _dequantize(self._b_qkv_q, self._b_qkv_scale)
        w_o = _dequantize(self._w_o_q, self._w_o_scale)
        w1 = _dequantize(self._w1_q, self._w1_scale)
        w2 = _dequantize(self._w2_q, self._w2_scale)
        w_dn = _dequantize(self._w_down_q, self._w_down_scale)
        n1 = _dequantize(self._n1_q, self._n1_scale)
        n2 = _dequantize(self._n2_q, self._n2_scale)
        rc = _dequantize(self._rc_q, self._rc_scale)
        rs = _dequantize(self._rs_q, self._rs_scale)

        # --- scalar / control inputs (not quantized) -----------------------
        heads = int(case_input["heads"])
        attn_s = float(case_input["attention_scale"])
        eps = float(case_input["norm_eps"])

        # --- per-call activation: quantize once at the op boundary ---------
        hidden_in = case_input["hidden"]
        h_q, h_scale = _quantize_tensor(hidden_in.detach())
        hidden = _dequantize(h_q, h_scale)  # float32

        # The output must live on the input device and match the reference
        # dtype (BF16 per spec.json); we compute in float32 and cast at the end.
        out_dtype = hidden_in.dtype
        device = hidden_in.device

        # ===================================================================
        # Attention sub-block
        # ===================================================================
        normed = _rms_norm(hidden, n1, eps)  # (B, S, H)
        qkv = _linear(normed, w_qkv, b_qkv)  # (B, S, 3H)
        q, k, v = qkv.chunk(3, dim=-1)

        B, S, H = hidden.shape
        D = H // heads
        q = q.view(B, S, heads, D).transpose(1, 2)  # (B, heads, S, D)
        k = k.view(B, S, heads, D).transpose(1, 2)
        v = v.view(B, S, heads, D).transpose(1, 2)

        cos_t = rc.to(device).view(1, 1, S, D)
        sin_t = rs.to(device).view(1, 1, S, D)
        q = _rope(q, cos_t, sin_t)
        k = _rope(k, cos_t, sin_t)

        scores = torch.matmul(q, k.transpose(-1, -2)) * attn_s  # (B, heads, S, S)
        causal = torch.tril(torch.ones(S, S, device=device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.view(1, 1, S, S), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)  # (B, heads, S, D)
        context = context.transpose(1, 2).reshape(B, S, H)
        attn_update = _linear(context, w_o, None)
        after_attn = hidden + attn_update

        # ===================================================================
        # FFN sub-block  (w1 * SiLU(w2), then down-proj)
        # ===================================================================
        ffn_in = _rms_norm(after_attn, n2, eps)
        g1 = _linear(ffn_in, w1, None)
        g2 = _linear(ffn_in, w2, None)
        hidden_out = after_attn + _linear(g1 * F.silu(g2), w_dn, None)

        return hidden_out.to(out_dtype)


SOLUTION = Qwen18DecoderInt8Solution
