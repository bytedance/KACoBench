# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""
Per-tensor symmetric INT8 reference implementation for
output_gated_projected_gqa_decode (single-token).

Quantizes each floating-point operand (weights in build; activations and
fixed-size runtime tensors in run) with one scale per tensor, then runs the
full computation in float32 on the dequantized values, returning the BF16
flattened (branch, updated_k, updated_v) vector required by the case.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_per_tensor_sym(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a floating-point tensor to INT8 with per-tensor symmetric scale.

    Returns (q_int8, scale_float32). For an all-zero tensor scale is 1.0.
    Uses round-to-nearest, ties-to-even, clamps to [-127, 127] (-128 unused).
    """
    assert torch.isfinite(x).all(), "quantize requires finite inputs"
    xf = x.detach().to(torch.float32)
    amax = xf.abs().max()
    if amax.item() == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=x.device)
        q = torch.zeros_like(xf, dtype=torch.int8)
    else:
        scale = (amax / 127.0).to(torch.float32)
        qf = torch.round(
            xf / scale
        )  # round half to even (banker's rounding) in PyTorch
        qf = qf.clamp(-127, 127)
        q = qf.to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm on last dim; x and weight are float32, returns float32."""
    xf = x.to(torch.float32)
    var = xf.square().mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    return normed * weight.to(torch.float32)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def _partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotated = _rope(
        x[..., :rotary_dim].to(torch.float32),
        cos.to(torch.float32),
        sin.to(torch.float32),
    )
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


class OutputGatedProjectedGqaDecodeInt8:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context) -> None:
        self._w_q = None  # dict name -> (q_int8, scale)
        self._built = False

        ci = case_context.get("case_input", case_context)
        # The build-time case_input for the L2 pairwise proxy contains every
        # weight key; we quantize all weight/bias-like BF16 tensors here.
        weight_keys = (
            "norm_weight",
            "q_weight",
            "k_weight",
            "v_weight",
            "q_norm_weight",
            "k_norm_weight",
            "output_gate_weight",
            "o_weight",
        )
        quantized = {}
        for k in weight_keys:
            if k in ci and isinstance(ci[k], torch.Tensor):
                quantized[k] = _quantize_per_tensor_sym(ci[k])
        self._w_q = quantized
        self._built = True

    # --- build: quantize all static weight tensors once -------------------

    # --- run --------------------------------------------------------------
    def forward(self, case_input: dict) -> torch.Tensor:
        dev = case_input["hidden"].device
        op_dtype = torch.bfloat16  # reference output dtype

        # --- pull scalar / int metadata (not quantized) --------------------
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attn_scale = float(case_input["attention_scale"])
        eps = float(case_input["norm_eps"])

        # --- quantize runtime floating-point operands ---------------------
        # Each gets one scale; dequantize once and keep in float32 thereafter.
        q_hidden, s_hidden = _quantize_per_tensor_sym(case_input["hidden"])
        q_prior_k, s_prior_k = _quantize_per_tensor_sym(case_input["prior_k"])
        q_prior_v, s_prior_v = _quantize_per_tensor_sym(case_input["prior_v"])
        q_cos, s_cos = _quantize_per_tensor_sym(case_input["rope_cos"])
        q_sin, s_sin = _quantize_per_tensor_sym(case_input["rope_sin"])

        hidden_f = _dequantize(q_hidden, s_hidden)  # (1,1,1024) f32
        prior_k_f = _dequantize(q_prior_k, s_prior_k)  # (1,2,38,256) f32
        prior_v_f = _dequantize(q_prior_v, s_prior_v)  # (1,2,38,256) f32
        cos_f = _dequantize(q_cos, s_cos)  # (1,1,64) f32
        sin_f = _dequantize(q_sin, s_sin)  # (1,1,64) f32

        # --- dequantize static weights (from build) -----------------------
        w = {k: _dequantize(q, s) for k, (q, s) in self._w_q.items()}

        # --- 1. RMSNorm on hidden -----------------------------------------
        normed = _rms_norm(hidden_f, w["norm_weight"], eps)  # (1,1,1024) f32

        # --- 2. Q/K/V projections ----------------------------------------
        # F.linear(input, weight) does input @ weight.T; weights are (out, in).
        q = F.linear(normed, w["q_weight"])  # (1,1,2048)
        k = F.linear(normed, w["k_weight"])  # (1,1,512)
        v = F.linear(normed, w["v_weight"])  # (1,1,512)

        head_dim = q.shape[-1] // heads  # 256
        q = q.view(1, 1, heads, head_dim).transpose(1, 2)  # (1,8,1,256)
        k = k.view(1, 1, kv_heads, head_dim).transpose(1, 2)  # (1,2,1,256)
        v = v.view(1, 1, kv_heads, head_dim).transpose(1, 2)  # (1,2,1,256)

        # --- 3. Q/K RMSNorm (per-head) ------------------------------------
        q = _rms_norm(q, w["q_norm_weight"], eps)
        k = _rms_norm(k, w["k_norm_weight"], eps)

        # --- 4. Partial RoPE ----------------------------------------------
        rotary_dim = cos_f.shape[-1]  # 64
        cos_b = cos_f.view(1, 1, hidden_f.shape[1], rotary_dim)
        sin_b = sin_f.view(1, 1, hidden_f.shape[1], rotary_dim)
        q = _partial_rope(q, cos_b, sin_b)
        k = _partial_rope(k, cos_b, sin_b)

        # --- 5. Update KV cache -------------------------------------------
        updated_k = torch.cat([prior_k_f, k], dim=2)  # (1,2,39,256)
        updated_v = torch.cat([prior_v_f, v], dim=2)  # (1,2,39,256)

        # --- 6. GQA: repeat K/V to match Q heads --------------------------
        repeat = heads // kv_heads
        keys = updated_k.repeat_interleave(repeat, dim=1)  # (1,8,39,256)
        values = updated_v.repeat_interleave(repeat, dim=1)  # (1,8,39,256)

        # --- 7. Attention (single query token -> no causal mask) ----------
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attn_scale  # (1,8,1,39)
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(torch.float32)
        context = torch.matmul(probs, values)  # (1,8,1,256)

        # --- 8. Merge heads + output gate + output projection -------------
        merged = context.transpose(1, 2).reshape(1, hidden_f.shape[1], -1)  # (1,1,2048)
        gate = torch.sigmoid(F.linear(normed, w["output_gate_weight"]))
        merged = merged * gate
        branch = F.linear(merged, w["o_weight"])  # (1,1,1024)

        # --- 9. Flatten (branch, updated_k, updated_v) and cast to BF16 ----
        out = torch.cat(
            [branch.reshape(-1), updated_k.reshape(-1), updated_v.reshape(-1)]
        ).to(op_dtype)
        return out


SOLUTION = OutputGatedProjectedGqaDecodeInt8
