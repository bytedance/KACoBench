# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference for projected_qknorm_gqa_decode.

Quantizes every floating-point operand (weights in build, activations in run) to
int8 with one scale per tensor using round-to-nearest ties-to-even, clamps to
[-127, 127] (-128 unused), dequantizes to float32, then performs the native
math (projections, RMS norms, RoPE, attention softmax, output projection and
branch RMS norm) in float32. Returns the required flat bf16 tensor.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize(t: torch.Tensor):
    """Symmetric per-tensor INT8 quantize. Returns (q_int8, scale_float32).

    - Requires finite inputs.
    - amax = max(abs(t))
    - scale = amax / 127 if amax > 0 else 1.0
    - q = clamp(round_ties_to_even(t/scale), -127, 127) cast to int8
    """
    assert torch.isfinite(t).all(), "non-finite input to quantizer"
    t_f32 = t.detach().to(torch.float32)
    amax = t_f32.abs().max()
    if amax.item() == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=t.device)
        q = torch.zeros_like(t_f32, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q, scale.to(torch.float32)


def _dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS norm along last dim, all FP32. weight is already FP32 dequantized."""
    xf = x.to(torch.float32)
    rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return xf * rms * weight.to(torch.float32)


def _rope_f32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Full (rotary_dim == head_dim) RoPE on FP32 tensors shaped for broadcast."""
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context) -> None:
        self._built = False
        self._wq = None  # (q_int8, scale)
        self._wk = None
        self._wv = None
        self._wo = None
        self._qnorm = None
        self._knorm = None
        self._branch_norm = None
        self._device = None

        ci = case_context["case_input"]
        self._device = ci["q_weight"].device
        # Quantize all weight tensors once.
        self._wq = _quantize(ci["q_weight"])
        self._wk = _quantize(ci["k_weight"])
        self._wv = _quantize(ci["v_weight"])
        self._wo = _quantize(ci["o_weight"])
        self._qnorm = _quantize(ci["q_norm_weight"])
        self._knorm = _quantize(ci["k_norm_weight"])
        self._branch_norm = _quantize(ci["branch_norm_weight"])
        self._built = True

    def forward(self, case_input) -> torch.Tensor:
        if not self._built:
            # Fallback if build was not called (shouldn't happen in harness).
            self.build({"case_input": case_input})

        dev = self._device
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attn_scale = float(case_input["attention_scale"])
        eps = float(case_input["norm_eps"])

        # --- Quantize per-run floating-point operands -----------------------
        hidden_q, hidden_s = _quantize(case_input["hidden"])
        prior_k_q, prior_k_s = _quantize(case_input["prior_k"])
        prior_v_q, prior_v_s = _quantize(case_input["prior_v"])
        rc_q, rc_s = _quantize(case_input["rope_cos"])
        rs_q, rs_s = _quantize(case_input["rope_sin"])

        # --- Dequantize everything to FP32 for the native math --------------
        # Weights dequantized on the fly (one scale multiply each).
        q_w = _dequantize(*self._wq)
        k_w = _dequantize(*self._wk)
        v_w = _dequantize(*self._wv)
        o_w = _dequantize(*self._wo)
        qn_w = _dequantize(*self._qnorm)
        kn_w = _dequantize(*self._knorm)
        bn_w = _dequantize(*self._branch_norm)

        hidden = _dequantize(hidden_q, hidden_s)
        prior_k = _dequantize(prior_k_q, prior_k_s)
        prior_v = _dequantize(prior_v_q, prior_v_s)
        cos = _dequantize(rc_q, rc_s)
        sin = _dequantize(rs_q, rs_s)

        # --- Match the reference operation ----------------------------------
        # No input norm: normed = hidden.
        normed = hidden
        B, T, _ = normed.shape  # T == 1 for decode
        # head dim comes from q_norm_weight (numel == 64)
        dim = qn_w.numel()

        # Linear projections (bias-free) → float32 matmul.
        q = torch.matmul(normed, q_w.t())  # (B, T, heads*dim)
        k = torch.matmul(normed, k_w.t())  # (B, T, kv_heads*dim)
        v = torch.matmul(normed, v_w.t())  # (B, T, kv_heads*dim)

        q = q.view(B, T, heads, dim).transpose(1, 2)  # (B, heads, T, dim)
        k = k.view(B, T, kv_heads, dim).transpose(1, 2)  # (B, kv_heads, T, dim)
        v = v.view(B, T, kv_heads, dim).transpose(1, 2)  # (B, kv_heads, T, dim)

        # Per-head Q/K RMS norm.
        q = _rms_norm_f32(q, qn_w, eps)
        k = _rms_norm_f32(k, kn_w, eps)

        # RoPE — rotary_dim equals rope_cos last dim, which is 64 == dim here
        # (full-width rotation). Broadcast cos/sin from (1,1,T,D) over (B,H,T,D).
        cos_b = cos.view(1, 1, T, cos.shape[-1])
        sin_b = sin.view(1, 1, T, sin.shape[-1])
        q = _rope_f32(q, cos_b, sin_b)
        k = _rope_f32(k, cos_b, sin_b)

        # Append to cache along sequence (dim=2 in (B,H,S,D)).
        updated_k = torch.cat([prior_k, k], dim=2)
        updated_v = torch.cat([prior_v, v], dim=2)

        # GQA: expand KV heads up to query heads via repeat_interleave.
        repeat = heads // kv_heads
        keys = updated_k.repeat_interleave(repeat, dim=1)
        values = updated_v.repeat_interleave(repeat, dim=1)

        # Attention scores. T == 1 for decode → no causal mask needed.
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attn_scale
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(torch.float32)
        context = torch.matmul(probs, values)  # (B, heads, T, dim)

        merged = context.transpose(1, 2).reshape(B, T, heads * dim)

        # Output projection (bias-free).
        branch = torch.matmul(merged, o_w.t())  # (B, T, hidden)

        # Branch RMS norm.
        branch = _rms_norm_f32(branch, bn_w, eps)

        # Pack outputs in the reference order: branch, updated_k, updated_v.
        out = torch.cat(
            [
                branch.reshape(-1),
                updated_k.reshape(-1),
                updated_v.reshape(-1),
            ]
        ).to(torch.bfloat16)
        return out


SOLUTION = Solution
