# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference for the Qwen-1.8B decoder layer (decode).

Quantizes every floating-point operand at the public operation boundary using one
scale per tensor (amax / 127), round-to-nearest ties-to-even, clamps to [-127, 127]
(-128 unused), and dequantizes back to float32. The layer's math then runs in plain
float32 so that the only numerical effect is the INT8 quantization error on the
boundary tensors, exactly as specified.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Per-tensor symmetric INT8 quantize / dequantize, no fused kernels.
# --------------------------------------------------------------------------- #
def _qdq(x: torch.Tensor) -> torch.Tensor:
    """Quantize-dequantize a tensor with per-tensor symmetric INT8.

    * requires finite values;
    * amax = max(abs(x));
    * scale = amax / 127  (1.0 for all-zero tensors);
    * q = clamp(round_ties_to_even(x / scale), -127, 127) as int8;
    * return q.float() * scale  (float32, same shape).
    """
    xf = x.float()
    if not torch.isfinite(xf).all():
        raise ValueError("non-finite value passed to INT8 quantizer")
    amax = xf.abs().max().item()
    if amax == 0.0:
        # All-zero tensor: scale=1.0 keeps it exactly zero after rounding.
        return xf  # still zeros, in float32
    scale = amax / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    return q * scale


# --------------------------------------------------------------------------- #
# Layer primitives (plain float32, mirroring kacobench frozen reference).
# --------------------------------------------------------------------------- #
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return norm * weight.float()


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Full-width split-half RoPE in FP32 (returns float32)."""
    xf = x.float()
    half = xf.shape[-1] // 2
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return xf * cos.float() + rotated * sin.float()


class Qwen18DecoderInt8Solution:
    solution_id = "qwen18_decoder_int8"

    # Fixed state pre-quantized at build() time.
    _fixed_qdq: dict[str, torch.Tensor] | None = None
    _norm_eps: float = 1e-6
    _attention_scale: float = 1.0

    def __init__(self, case_context: dict) -> None:
        ci = case_context["case_input"]
        # Pull fixed (non-refreshed) fields and pre-QDQ them once on the input device.
        dev = ci["norm1_weight"].device
        self._norm_eps = float(ci["norm_eps"])
        self._attention_scale = float(ci["attention_scale"])
        # Weights / biases are quantized once (per-tensor symmetric INT8).
        # rope_cos / rope_sin are also numerical operands (FP32 tables), quantize too.
        self._fixed_qdq = {
            "norm1_weight": _qdq(ci["norm1_weight"]),
            "norm2_weight": _qdq(ci["norm2_weight"]),
            "packed_qkv_weight": _qdq(ci["packed_qkv_weight"]),
            "packed_qkv_bias": _qdq(ci["packed_qkv_bias"]),
            "attention_out_weight": _qdq(ci["attention_out_weight"]),
            "w1_weight": _qdq(ci["w1_weight"]),
            "w2_weight": _qdq(ci["w2_weight"]),
            "ffn_out_weight": _qdq(ci["ffn_out_weight"]),
            "rope_cos": _qdq(ci["rope_cos"]),
            "rope_sin": _qdq(ci["rope_sin"]),
        }

    def forward(self, case_input: dict) -> torch.Tensor:
        fixed = self._fixed_qdq
        if fixed is None:
            # First call without build (shouldn't happen in harness, but be safe).
            self.build({"case_input": case_input, "meta": {}})
            fixed = self._fixed_qdq

        dev = case_input["hidden"].device
        dtype_out = case_input["hidden"].dtype  # bf16 per spec

        # --- Quantize refreshed runtime tensors at the boundary ---
        hidden_q = _qdq(case_input["hidden"])  # (B, 1, H)
        prior_k_q = _qdq(case_input["prior_k"])  # (B, heads, prior, D)
        prior_v_q = _qdq(case_input["prior_v"])  # (B, heads, prior, D)

        heads = int(case_input["heads"])
        H = hidden_q.shape[-1]
        D = H // heads

        # --- RMSNorm 1 ---
        normed = _rms_norm(hidden_q, fixed["norm1_weight"], self._norm_eps)

        # --- Packed biased QKV projection ---
        # F.linear(x, W, b) = x @ W.T + b; weights are already QDQ'd float32.
        qkv = F.linear(normed, fixed["packed_qkv_weight"], fixed["packed_qkv_bias"])
        q, k, v = qkv.chunk(3, dim=-1)

        # --- Reshape to (B, heads, 1, D) ---
        bsz, tgt, _ = q.shape
        q = q.view(bsz, tgt, heads, D).transpose(1, 2)
        k = k.view(bsz, tgt, heads, D).transpose(1, 2)
        v = v.view(bsz, tgt, heads, D).transpose(1, 2)

        # --- RoPE (full-width split-half, FP32) ---
        cos = fixed["rope_cos"].view(1, 1, tgt, D)
        sin = fixed["rope_sin"].view(1, 1, tgt, D)
        q = _rope(q, cos, sin)
        k = _rope(k, cos, sin)

        # --- Append to KV cache ---
        k_full = torch.cat((prior_k_q.to(q.dtype), k), dim=2)
        v_full = torch.cat((prior_v_q.to(v.dtype), v), dim=2)

        # --- Causal MHA (decode: single query, no causal mask needed) ---
        scores = torch.matmul(q, k_full.transpose(-1, -2)) * self._attention_scale
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v_full)
        context = context.transpose(1, 2).reshape(bsz, tgt, H)

        # --- Attention output projection (no bias) + residual ---
        attn_update = F.linear(context, fixed["attention_out_weight"])
        after_attention = hidden_q + attn_update

        # --- RMSNorm 2 ---
        ffn_input = _rms_norm(after_attention, fixed["norm2_weight"], self._norm_eps)

        # --- SwiGLU FFN: w1 * SiLU(w2), then output proj (both no bias) + residual ---
        w1 = F.linear(ffn_input, fixed["w1_weight"])
        w2 = F.linear(ffn_input, fixed["w2_weight"])
        ffn_gate = w1 * F.silu(w2)
        ffn_out = F.linear(ffn_gate, fixed["ffn_out_weight"])
        output = after_attention + ffn_out

        # --- Concat flattened (output, k_full, v_full), restore to input dtype ---
        out_cat = torch.cat(
            (output.reshape(-1), k_full.reshape(-1), v_full.reshape(-1))
        )
        return out_cat.to(dtype_out)


SOLUTION = Qwen18DecoderInt8Solution
