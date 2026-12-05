# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference for projected_rope_separate_qkv_prefill (separate_qkv_gqa).

Per-tensor symmetric INT8 quantization is applied once at the public operation
boundary to every floating-point operand (weights, hidden activations, rotary
tables, and optional Q/K/V biases). The native operation is then executed in
float32 and returned in the input dtype.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _qdq(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize-then-dequantize (round ties to even).

    * amax = max(abs(tensor)). scale = amax / 127 (or 1.0 for all-zero tensors).
    * q = clamp(round(value / scale), -127, 127) as int8; the -128 bin is unused.
    * Returns q.float() * scale.
    """
    assert t.is_floating_point()
    w = t.detach().to(torch.float32)
    if not torch.isfinite(w).all():
        raise ValueError("INT8 quantize input is non-finite")
    amax = w.abs().amax()
    scale = (
        amax / 127.0
        if bool((amax > 0).item())
        else torch.tensor(1.0, dtype=torch.float32, device=w.device)
    )
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


def _maybe_qdq(v):
    if isinstance(v, torch.Tensor) and v.is_floating_point():
        return _qdq(v)
    return v


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    return (
        xf
        * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        * weight.to(torch.float32)
    )


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def _partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rot = _rope(
        x[..., :rotary_dim].to(torch.float32),
        cos.to(torch.float32),
        sin.to(torch.float32),
    )
    if rotary_dim < x.shape[-1]:
        return torch.cat([rot, x[..., rotary_dim:].to(torch.float32)], dim=-1)
    return rot


class Solution:
    solution_id = "int8_symmetric_separate_qkv_gqa_prefill"

    def __init__(self, case_context):
        return None

    def forward(self, case_input):
        # ---- Scalar / discrete inputs (not quantized) ----
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])
        assert case_input["operation"] == "projected_rope_separate_qkv_prefill"

        in_dtype = case_input["hidden"].dtype

        # ---- Floating-point operands: QDQ once at the boundary ----
        hidden = _qdq(case_input["hidden"]).to(torch.float32)
        norm_w = _qdq(case_input["norm_weight"]).to(torch.float32)
        q_w = _qdq(case_input["q_weight"]).to(torch.float32)
        k_w = _qdq(case_input["k_weight"]).to(torch.float32)
        v_w = _qdq(case_input["v_weight"]).to(torch.float32)
        o_w = _qdq(case_input["o_weight"]).to(torch.float32)
        rope_cos = _qdq(case_input["rope_cos"]).to(torch.float32)
        rope_sin = _qdq(case_input["rope_sin"]).to(torch.float32)
        q_b = _maybe_qdq(case_input.get("q_bias"))
        k_b = _maybe_qdq(case_input.get("k_bias"))
        v_b = _maybe_qdq(case_input.get("v_bias"))
        o_b = _maybe_qdq(case_input.get("o_bias"))
        if q_b is not None:
            q_b = q_b.to(torch.float32)
        if k_b is not None:
            k_b = k_b.to(torch.float32)
        if v_b is not None:
            v_b = v_b.to(torch.float32)
        if o_b is not None:
            o_b = o_b.to(torch.float32)

        # ---- 1. RMSNorm ----
        normed = _rms_norm(hidden, norm_w, norm_eps)  # (1, S, H)

        # ---- 2. Q / K / V projections (bias-free or with bias as present) ----
        q = F.linear(normed, q_w, q_b)
        k = F.linear(normed, k_w, k_b)
        v = F.linear(normed, v_w, v_b)

        B, S, _ = hidden.shape
        head_dim = q.shape[-1] // heads

        # ---- 3. Reshape to (B, heads, S, head_dim) ----
        q = q.view(B, S, heads, head_dim).transpose(1, 2)
        k = k.view(B, S, kv_heads, head_dim).transpose(1, 2)
        v = v.view(B, S, kv_heads, head_dim).transpose(1, 2)

        # ---- 4. Partial RoPE ----
        rotary_dim = rope_cos.shape[-1]
        # rope_cos/sin may arrive as (S, D) or (1, S, D); broadcast over batch & heads.
        if rope_cos.dim() == 2:
            cos_b = rope_cos.view(1, 1, S, rotary_dim)
            sin_b = rope_sin.view(1, 1, S, rotary_dim)
        elif rope_cos.dim() == 3:
            cos_b = rope_cos.view(1, 1, rope_cos.shape[-2], rotary_dim)
            sin_b = rope_sin.view(1, 1, rope_sin.shape[-2], rotary_dim)
        else:
            cos_b = rope_cos
            sin_b = rope_sin
        q = _partial_rope(q, cos_b, sin_b)
        k = _partial_rope(k, cos_b, sin_b)

        # ---- 5. GQA repeat-interleave K/V ----
        repeat = heads // kv_heads
        keys = k.repeat_interleave(repeat, dim=1)
        values = v.repeat_interleave(repeat, dim=1)

        # ---- 6. Causal scaled dot-product attention, explicit float32 math ----
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        causal = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.view(1, 1, S, S), float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(torch.float32)
        context = torch.matmul(probs, values.to(torch.float32))

        # ---- 7. Merge heads ----
        merged = context.transpose(1, 2).reshape(B, S, heads * head_dim)

        # ---- 8. Output projection ----
        out = F.linear(merged.to(torch.float32), o_w, o_b)

        return out.to(in_dtype)


SOLUTION = Solution
