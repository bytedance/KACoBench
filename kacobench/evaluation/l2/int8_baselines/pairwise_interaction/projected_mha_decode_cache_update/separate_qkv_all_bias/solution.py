# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for projected_mha_decode_cache_update / separate_qkv_all_bias.

Per-tensor symmetric INT8 quantization (round-to-nearest, ties-to-even; scale = amax / 127;
saturation to [-127, 127]; -128 unused). Weights and biases are quantized once in build();
runtime tensors (hidden, prior_k, prior_v) are quantized once per run() call. All math
(linear projections, LayerNorm, attention softmax, matmuls) is done in float32 on the
dequantized values, and the output is cast back to the input dtype.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_tensor(x: torch.Tensor):
    """Symmetric per-tensor INT8 quantize. Returns (q_int8, scale_float32).

    - Requires finite values.
    - For an all-zero tensor scale = 1.0 (so dequant = 0 trivially).
    - Round-to-nearest ties-to-even; clamp to [-127, 127]. -128 unused.
    """
    assert torch.isfinite(x).all(), "quantize requires finite inputs"
    x_f32 = x.to(torch.float32)
    amax = x_f32.abs().max()
    if amax.item() == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=x.device)
        q = torch.zeros_like(x_f32, dtype=torch.int8)
        return q, scale
    scale = (amax / 127.0).to(torch.float32)
    # round-to-nearest ties-to-even: torch.round does this by default.
    q = torch.clamp(torch.round(x_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_proj_mha_decode_cache_update"

    def __init__(self, case_context):
        self._built = False
        # Cached quantized weights/biases (set in build).
        self._qw = {}

        ci = case_context["case_input"]
        device = ci["hidden"].device

        def qt(name):
            return _quantize_tensor(ci[name])

        # Per-tensor symmetric INT8 for weights and biases.
        for name in (
            "norm_weight",
            "norm_bias",
            "q_weight",
            "q_bias",
            "k_weight",
            "k_bias",
            "v_weight",
            "v_bias",
            "o_weight",
            "o_bias",
        ):
            self._qw[name] = tuple(t.to(device) for t in qt(name))

        # Cache scalar hyperparameters as python floats (not quantized).
        self._norm_eps = float(ci["norm_eps"])
        self._attention_scale = float(ci["attention_scale"])
        self._heads = int(ci["heads"])
        self._kv_heads = int(ci["kv_heads"])
        self._built = True

    def forward(self, case_input):
        if not self._built:
            # Fallback build if run invoked without explicit build (e.g., in some harnesses).
            self.build({"case_input": case_input, "meta": {}})

        ci = case_input
        device = ci["hidden"].device
        orig_dtype = ci["hidden"].dtype

        heads = self._heads
        kv_heads = self._kv_heads
        attn_scale = self._attention_scale
        norm_eps = self._norm_eps

        # --- Quantize runtime operands (one scale per tensor) ---
        hidden_q, hidden_s = _quantize_tensor(ci["hidden"])
        prior_k_q, prior_k_s = _quantize_tensor(ci["prior_k"])
        prior_v_q, prior_v_s = _quantize_tensor(ci["prior_v"])

        # --- Dequantize *all* numerical operands to float32 ---
        hidden = _dequantize(hidden_q, hidden_s)
        prior_k = _dequantize(prior_k_q, prior_k_s)
        prior_v = _dequantize(prior_v_q, prior_v_s)

        norm_w = _dequantize(*self._qw["norm_weight"])
        norm_b = _dequantize(*self._qw["norm_bias"])
        q_w = _dequantize(*self._qw["q_weight"])
        q_b = _dequantize(*self._qw["q_bias"])
        k_w = _dequantize(*self._qw["k_weight"])
        k_b = _dequantize(*self._qw["k_bias"])
        v_w = _dequantize(*self._qw["v_weight"])
        v_b = _dequantize(*self._qw["v_bias"])
        o_w = _dequantize(*self._qw["o_weight"])
        o_b = _dequantize(*self._qw["o_bias"])

        # --- Forward pass in float32 ---
        # LayerNorm on last dim (768).
        normed = F.layer_norm(
            hidden,
            (hidden.shape[-1],),
            weight=norm_w,
            bias=norm_b,
            eps=norm_eps,
        )

        H = heads
        KVH = kv_heads
        B = hidden.shape[0]
        S = hidden.shape[1]  # = 1 for decode
        D = q_w.shape[0] // H  # head dim = 64

        # Q/K/V projections (F.linear does x @ W.T + b in float32 since inputs are float32).
        q = F.linear(normed, q_w, q_b).view(B, S, H, D).transpose(1, 2)
        k = F.linear(normed, k_w, k_b).view(B, S, KVH, D).transpose(1, 2)
        v = F.linear(normed, v_w, v_b).view(B, S, KVH, D).transpose(1, 2)

        # Append current K/V to prior cache.
        updated_k = torch.cat([prior_k, k], dim=2)
        updated_v = torch.cat([prior_v, v], dim=2)

        # GQA repeat: broadcast KV heads to query heads.
        repeat = H // KVH
        if repeat > 1:
            keys = updated_k.repeat_interleave(repeat, dim=1)
            values = updated_v.repeat_interleave(repeat, dim=1)
        else:
            keys = updated_k
            values = updated_v

        # Scaled dot-product attention (decode: q sequence length == 1, no causal mask needed).
        # Use float32 throughout.
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attn_scale
        # softmax is numerically fine in float32.
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, values)

        # Merge heads back.
        merged = context.transpose(1, 2).reshape(B, S, H * D)

        # Output projection.
        branch = F.linear(merged, o_w, o_b)

        # Return concatenation (flat) cast to the original input dtype, matching the reference
        # contract: torch.cat([branch.reshape(-1), updated_k.reshape(-1), updated_v.reshape(-1)]).
        out = torch.cat(
            [
                branch.reshape(-1),
                updated_k.reshape(-1),
                updated_v.reshape(-1),
            ]
        ).to(orig_dtype)
        return out


SOLUTION = _Solution
