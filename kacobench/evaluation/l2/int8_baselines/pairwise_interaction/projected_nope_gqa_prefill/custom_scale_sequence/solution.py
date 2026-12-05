# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference for projected_nope_gqa_prefill.

Quantizes each floating-point operand (hidden, norm_weight, q/k/v/o weights)
once at the public operation boundary with one per-tensor scale, then
dequantizes into float32 and runs the full computation in float32 before
returning the bf16 result.
"""

import torch
import torch.nn.functional as F


def _quantize_per_tensor_sym_int8(x_fp32: torch.Tensor):
    """Symmetric per-tensor INT8 quantization with ties-to-even rounding.

    Returns (q_int8, scale). Zero tensors get scale = 1.0 (0 -> 0).
    """
    work = x_fp32.to(torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("quantize: input contains non-finite values")
    amax = work.abs().max()
    if amax == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=work.device)
        q = torch.zeros_like(work, dtype=torch.int8)
        return q, scale
    scale = (amax / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale


def _rms_norm_fp32(x, weight, eps):
    """RMSNorm in float32: x * rsqrt(mean(x^2) + eps) * weight."""
    xf = x.to(torch.float32)
    mean_sq = xf.square().mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(mean_sq + float(eps)) * weight.to(torch.float32)


class _Solution:
    solution_id = "int8_per_tensor_projected_nope_gqa_prefill"

    def __init__(self, case_context):
        self._built = False
        # Cached (quantized) weights from build()
        self._qw_q = None
        self._qw_s = None
        self._kw_q = None
        self._kw_s = None
        self._vw_q = None
        self._vw_s = None
        self._ow_q = None
        self._ow_s = None
        self._nw_q = None
        self._nw_s = None

        # Pre-quantize the weight tensors that are stable across calls.
        ci = case_context["case_input"]
        device = ci["q_weight"].device

        # Cast weights to float32 from bf16 then quantize.
        def qz(t):
            return _quantize_per_tensor_sym_int8(t.to(torch.float32).to(device))

        self._qw_q, self._qw_s = qz(ci["q_weight"])
        self._kw_q, self._kw_s = qz(ci["k_weight"])
        self._vw_q, self._vw_s = qz(ci["v_weight"])
        self._ow_q, self._ow_s = qz(ci["o_weight"])
        self._nw_q, self._nw_s = qz(ci["norm_weight"])
        self._built = True

    def forward(self, case_input):
        # Build was not called for some reason - quantize on the fly.
        if not self._built:
            # Quantize weights from this input (fallback).
            def qz(t):
                return _quantize_per_tensor_sym_int8(t.to(torch.float32))

            self._qw_q, self._qw_s = qz(case_input["q_weight"])
            self._kw_q, self._kw_s = qz(case_input["k_weight"])
            self._vw_q, self._vw_s = qz(case_input["v_weight"])
            self._ow_q, self._ow_s = qz(case_input["o_weight"])
            self._nw_q, self._nw_s = qz(case_input["norm_weight"])
            self._built = True

        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attn_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])

        # --- Quantize activation at the boundary ---
        hidden = case_input["hidden"]
        hidden_f32 = hidden.to(torch.float32)
        h_q, h_s = _quantize_per_tensor_sym_int8(hidden_f32)

        # --- Dequantize everything into float32 for computation ---
        h_dq = _dequantize(h_q, h_s)  # (B, T, C)
        nw_dq = _dequantize(self._nw_q, self._nw_s)  # (C,)
        qw_dq = _dequantize(self._qw_q, self._qw_s)  # (C, C)
        kw_dq = _dequantize(self._kw_q, self._kw_s)  # (kv_h*D, C)
        vw_dq = _dequantize(self._vw_q, self._vw_s)  # (kv_h*D, C)
        ow_dq = _dequantize(self._ow_q, self._ow_s)  # (C, C)

        B, T, C = h_dq.shape
        head_dim = qw_dq.shape[0] // heads

        # 1. RMSNorm in float32
        xn = _rms_norm_fp32(h_dq, nw_dq, norm_eps)  # (B, T, C)

        # 2. QKV projections via float32 linear (no bias)
        # F.linear(x, w) = x @ w.T
        Q = F.linear(xn, qw_dq)  # (B, T, heads*D)
        K = F.linear(xn, kw_dq)  # (B, T, kv_heads*D)
        V = F.linear(xn, vw_dq)  # (B, T, kv_heads*D)

        # Reshape to (B, heads, T, D)
        Q = Q.view(B, T, heads, head_dim).transpose(1, 2)
        K = K.view(B, T, kv_heads, head_dim).transpose(1, 2)
        V = V.view(B, T, kv_heads, head_dim).transpose(1, 2)

        # 3. GQA: expand K, V to all heads
        repeat = heads // kv_heads
        K_exp = K.repeat_interleave(repeat, dim=1)  # (B, heads, T, D)
        V_exp = V.repeat_interleave(repeat, dim=1)  # (B, heads, T, D)

        # 4. Causal attention scores
        # Q @ K^T * scale
        scores = (
            torch.matmul(Q, K_exp.transpose(-1, -2)) * attn_scale
        )  # (B, heads, T, T)
        causal_mask = torch.tril(torch.ones(T, T, device=Q.device, dtype=torch.bool))
        # Mask future positions
        scores = scores.masked_fill(~causal_mask.view(1, 1, T, T), float("-inf"))

        # 5. Softmax in float32
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(torch.float32)

        # 6. Weighted sum of values
        context = torch.matmul(probs, V_exp)  # (B, heads, T, D)

        # 7. Merge heads back to (B, T, C)
        merged = context.transpose(1, 2).reshape(B, T, heads * head_dim)

        # 8. Output projection
        out = F.linear(merged, ow_dq)  # (B, T, C)

        # 9. Return bf16 to match contract
        return out.to(torch.bfloat16)


SOLUTION = _Solution
