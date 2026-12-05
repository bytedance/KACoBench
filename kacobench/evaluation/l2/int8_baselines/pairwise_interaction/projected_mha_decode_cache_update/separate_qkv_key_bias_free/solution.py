# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for projected_mha_decode_cache_update_key_bias_free.

Quantizes each floating-point operand once with a single per-tensor symmetric scale
(amax / 127, scale=1 for all-zero tensors), rounds ties to even with no -128 bin,
runs the full LayerNorm -> Q/K/V projections -> causal single-token attention ->
output projection -> cache append in float32 on the dequantized values, and returns
the flat (branch, updated_k, updated_v) concatenation in the input dtype.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Per-tensor symmetric INT8 quantization. Returns (int8 tensor, scale)."""
    tf = t.detach().float()
    if not torch.isfinite(tf).all():
        raise ValueError("non-finite values in quantization input")
    amax = float(tf.abs().max().item())
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(t, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    q = torch.clamp(torch.round(tf / scale), -127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


class _QuantizedTensor:
    __slots__ = ("q", "scale")

    def __init__(self, t: torch.Tensor):
        self.q, self.scale = _quantize(t)

    def dequant(self) -> torch.Tensor:
        return _dequantize(self.q, self.scale)


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context) -> None:
        self._w_q = None
        self._w_k = None
        self._w_v = None
        self._w_o = None
        self._b_q = None
        self._b_v = None
        self._b_o = None
        self._nw = None
        self._nb = None

        ci = case_context["case_input"]
        # Pre-quantize the weight/bias tensors that are stable across run() calls.
        self._w_q = _QuantizedTensor(ci["q_weight"])
        self._w_k = _QuantizedTensor(ci["k_weight"])  # no k_bias per key_bias_free
        self._w_v = _QuantizedTensor(ci["v_weight"])
        self._w_o = _QuantizedTensor(ci["o_weight"])
        self._b_q = _QuantizedTensor(ci["q_bias"])
        self._b_v = _QuantizedTensor(ci["v_bias"])
        self._b_o = _QuantizedTensor(ci["o_bias"])
        self._nw = _QuantizedTensor(ci["norm_weight"])
        self._nb = _QuantizedTensor(ci["norm_bias"])

    def forward(self, case_input):
        # --- Pull scalars / integer metadata (do NOT quantize discrete control). ---
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])
        out_dtype = case_input["hidden"].dtype
        device = case_input["hidden"].device

        # --- Quantize activation operands once at the public boundary. ---------
        # Build() may not have been called (optional), so quantize weights lazily too.
        w_q = self._w_q or _QuantizedTensor(case_input["q_weight"])
        w_k = self._w_k or _QuantizedTensor(case_input["k_weight"])
        w_v = self._w_v or _QuantizedTensor(case_input["v_weight"])
        w_o = self._w_o or _QuantizedTensor(case_input["o_weight"])
        b_q = self._b_q or _QuantizedTensor(case_input["q_bias"])
        b_v = self._b_v or _QuantizedTensor(case_input["v_bias"])
        b_o = self._b_o or _QuantizedTensor(case_input["o_bias"])
        nw = self._nw or _QuantizedTensor(case_input["norm_weight"])
        nb = self._nb or _QuantizedTensor(case_input["norm_bias"])

        act_hidden = _QuantizedTensor(case_input["hidden"])
        act_prior_k = _QuantizedTensor(case_input["prior_k"])
        act_prior_v = _QuantizedTensor(case_input["prior_v"])

        # --- Dequantize everything to float32 and run the math in FP32. --------
        hidden_f = act_hidden.dequant()
        prior_k_f = act_prior_k.dequant()
        prior_v_f = act_prior_v.dequant()

        q_w = w_q.dequant()
        k_w = w_k.dequant()
        v_w = w_v.dequant()
        o_w = w_o.dequant()
        q_b = b_q.dequant()
        v_b = b_v.dequant()
        o_b = b_o.dequant()
        norm_w = nw.dequant()
        norm_b = nb.dequant()

        # LayerNorm on the input hidden state (B, 1, H).
        normed = F.layer_norm(
            hidden_f,
            (hidden_f.shape[-1],),
            weight=norm_w,
            bias=norm_b,
            eps=norm_eps,
        )

        # Infer head dim from Q weight out-features and declared head count.
        # K and V projections use the same per-head width (matches the reference).
        head_dim = q_w.shape[0] // heads
        if heads % kv_heads != 0:
            raise ValueError("heads must be divisible by kv_heads")

        # Q/K/V projections. K has no bias per key_bias_free.
        q = F.linear(normed, q_w, q_b)
        k = F.linear(normed, k_w, None)
        v = F.linear(normed, v_w, v_b)

        B = hidden_f.shape[0]
        S = hidden_f.shape[1]  # == 1 for decode

        q = q.view(B, S, heads, head_dim).transpose(1, 2)  # (B, heads, 1, D)
        k = k.view(B, S, kv_heads, head_dim).transpose(1, 2)  # (B, kv_heads, 1, D)
        v = v.view(B, S, kv_heads, head_dim).transpose(1, 2)  # (B, kv_heads, 1, D)

        # Append current K/V to the cache.
        updated_k = torch.cat([prior_k_f, k], dim=2)  # (B, kv_heads, T+1, D)
        updated_v = torch.cat([prior_v_f, v], dim=2)

        # Repeat K/V for GQA (when kv_heads < heads). For MHA this is identity.
        repeat = heads // kv_heads
        keys = updated_k.repeat_interleave(repeat, dim=1) if repeat > 1 else updated_k
        values = updated_v.repeat_interleave(repeat, dim=1) if repeat > 1 else updated_v

        # Attention scores. Decode: q is (B, heads, 1, D), keys is (B, heads, T+1, D).
        scores = (
            torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        )  # (B, heads, 1, T+1)
        # Single-token decode (S == 1): no causal mask needed — every past key is visible.
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, values)  # (B, heads, 1, D)

        # Merge heads back.
        merged = context.transpose(1, 2).reshape(B, S, -1)  # (B, 1, heads*D)

        # Output projection with bias.
        branch = F.linear(merged, o_w, o_b)  # (B, 1, hidden)

        # Concatenate flat branch, updated_k, updated_v and cast to the output dtype.
        out = torch.cat(
            [branch.reshape(-1), updated_k.reshape(-1), updated_v.reshape(-1)]
        ).to(out_dtype)
        return out


SOLUTION = Solution
