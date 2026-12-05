# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 symmetric per-tensor reference for gated_delta_mixer_decode (single-token state update).

Quantizes each floating-point operand (weights in build, activations/state in run) to INT8
with one symmetric scale per tensor. Dequantizes to float32 once at the operation boundary and
runs the native Qwen3.5-style gated-delta mixer math (RMSNorm → qkv/beta/decay/z linear
projections → causal depthwise conv with SiLU → gated-delta recurrence with L2-normalized
keys/queries → post RMSNorm with gating → output projection). Returns the packed flat tensor
(branch, conv_state, recurrent_state) in float32 matching the reference contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# INT8 symmetric per-tensor quantization helpers
# ---------------------------------------------------------------------------


def _quantize(t: torch.Tensor):
    """Quantize a finite float tensor to INT8 with one symmetric per-tensor scale.

    Returns (q_int8, scale) where scale is a Python float. For an all-zero tensor
    scale = 1.0 (per task spec). Round-to-nearest, ties-to-even; clamps to [-127, 127]
    so the -128 code is unused.
    """
    assert torch.isfinite(t).all(), "quantize requires finite inputs"
    tf = t.detach().to(torch.float32)
    amax = tf.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
        q = torch.zeros_like(tf, dtype=torch.int8)
    else:
        scale = (amax / 127.0).item()
        q = torch.clamp(torch.round(tf / scale), -127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Numerical subroutines (all in float32, after dequantization)
# ---------------------------------------------------------------------------


def _rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    norm = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return norm * weight.to(torch.float32)


def _linear_f32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x: (..., in), w: (out, in) -> (..., out). Both float32."""
    return F.linear(x, w)


def _qwen_causal_conv_f32(
    projected: torch.Tensor, weight: torch.Tensor, prior_state: torch.Tensor
):
    """Qwen3.5 depthwise causal conv1d with K-wide state and SiLU; single-token decode path.

    projected:    (B, 1, C) float32 — single token (L=1)
    weight:       (C, K) float32
    prior_state:  (B, C, K) float32 — the K most recent raw input entries prior to this token
                  (oldest first, newest last). We append the new token, convolve the K+1 window
                  to get this step's output, then shift to keep the last K entries as new state.

    Mirror of ``_qwen_causal_conv`` from the reference for the decode (L=1) case.
    """
    raw = projected.transpose(1, 2)  # (B, C, 1)
    kernel = int(weight.shape[-1])  # 4
    # prior_state has shape (B, C, K) — per build_persistent_state_case the decode conv_state is
    # exactly K wide (matches _qwen_causal_conv which stores the last K raw entries).
    history = torch.cat([prior_state, raw], dim=-1)  # (B, C, K+1)
    new_state = history[:, :, -kernel:]  # keep the last K (drop oldest)
    # Convolve: groups=C; output length = (K+1) - K + 1 = 2; we want the last timestep.
    out = F.conv1d(
        history,
        weight.unsqueeze(1),  # (C, 1, K)
        groups=raw.shape[1],
    )[:, :, -raw.shape[-1] :]  # last L=1 entries
    out = F.silu(out).transpose(1, 2)  # (B, 1, C)
    return out, new_state


def _gated_delta_f32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
):
    """Single-token gated-delta recurrence; mirrors ``_gated_delta``.

    q,k,v: (B, 1, H, Dk) / (B, 1, H, Dk) / (B, 1, H, Dv) float32
    decay: (B, 1, H) float32 — multiplicative per-step factor (already exp(g))
    beta:  (B, 1, H) float32
    state: (B, H, Dk, Dv) float32
    Returns (y, new_state) with y: (B, 1, H, Dv) float32.
    """
    sf = state.to(torch.float32)
    scale = q.shape[-1] ** -0.5

    t = 0
    kt = F.normalize(k[:, t], dim=-1)
    qt = F.normalize(q[:, t], dim=-1) * scale
    vt = v[:, t]
    sf = decay[:, t].unsqueeze(-1).unsqueeze(-1) * sf
    prediction = torch.einsum("bhkv,bhk->bhv", sf, kt)
    error = vt - prediction
    delta = beta[:, t].unsqueeze(-1) * error
    sf = sf + torch.einsum("bhk,bhv->bhkv", kt, delta)
    yt = torch.einsum("bhkv,bhk->bhv", sf, qt)
    y = yt.unsqueeze(1)
    return y, sf


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class Int8Solution:
    solution_id = "int8_gated_delta_mixer_decode"

    def __init__(self, case_context):
        self._weights_q = {}
        self._weights_s = {}

        # Pre-quantize all fixed BF16 weights once.
        ci = case_context["case_input"]
        weight_names = [
            "a_log",
            "beta_weight",
            "conv_weight",
            "decay_weight",
            "dt_bias",
            "gated_norm_weight",
            "norm_weight",
            "out_weight",
            "qkv_weight",
            "z_weight",
        ]
        for name in weight_names:
            t = ci[name]
            if not isinstance(t, torch.Tensor):
                continue
            q, s = _quantize(t)
            self._weights_q[name] = q
            self._weights_s[name] = s

    def forward(self, case_input):
        dev = case_input["hidden"].device
        op = case_input["operation"]
        assert op == "gated_delta_mixer_decode"

        key_heads = int(case_input["key_heads"])
        value_heads = int(case_input["value_heads"])
        key_dim = int(case_input["key_head_dim"])
        value_dim = int(case_input["value_head_dim"])
        eps = float(case_input["norm_eps"])

        # ---- Dequantize weights (pre-quantized in build) to float32 on device ----
        def w(name):
            return _dequantize(self._weights_q[name].to(dev), self._weights_s[name])

        a_log = w("a_log")
        beta_weight = w("beta_weight")
        conv_weight = w("conv_weight")
        decay_weight = w("decay_weight")
        dt_bias = w("dt_bias")
        gated_norm_weight = w("gated_norm_weight")
        norm_weight = w("norm_weight")
        out_weight = w("out_weight")
        qkv_weight = w("qkv_weight")
        z_weight = w("z_weight")

        # ---- Quantize per-run activation/state operands at the boundary, then dequantize ----
        def qdq(t):
            q, s = _quantize(t)
            return _dequantize(q.to(dev), s)

        hidden_f32 = qdq(case_input["hidden"])
        conv_state_f32 = qdq(case_input["conv_state"])
        recurrent_state_f32 = qdq(case_input["recurrent_state"])

        # ---- Forward pass in float32 on dequantized operands ----
        hidden = _rms_norm_f32(hidden_f32, norm_weight, eps)  # (B,1,H)

        # qkv projection + causal depthwise conv
        qkv = _linear_f32(hidden, qkv_weight)  # (B,1,C)
        qkv, new_conv_state = _qwen_causal_conv_f32(qkv, conv_weight, conv_state_f32)

        k_total = key_heads * key_dim
        v_total = value_heads * value_dim
        q, k, v = torch.split(qkv, (k_total, k_total, v_total), dim=-1)
        q = q.view(q.shape[0], q.shape[1], key_heads, key_dim)
        k = k.view(k.shape[0], k.shape[1], key_heads, key_dim)
        v = v.view(v.shape[0], v.shape[1], value_heads, value_dim)
        repeat = value_heads // key_heads
        if repeat > 1:
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)

        beta = torch.sigmoid(_linear_f32(hidden, beta_weight))  # (B,1,VH)
        raw_decay = _linear_f32(hidden, decay_weight)  # (B,1,VH)
        g = -torch.exp(a_log).view(1, 1, -1) * F.softplus(
            raw_decay + dt_bias.view(1, 1, -1)
        )
        decay = torch.exp(g)

        y, new_state = _gated_delta_f32(q, k, v, decay, beta, recurrent_state_f32)

        z = _linear_f32(hidden, z_weight).view(
            hidden.shape[0], hidden.shape[1], value_heads, value_dim
        )

        # Post gated RMSNorm (over value_head_dim) + SiLU gate + out projection
        yf = y
        y_norm = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + eps)
        y_norm = y_norm * gated_norm_weight.view(1, 1, 1, -1)
        gated = y_norm * F.silu(z)
        branch = _linear_f32(
            gated.reshape(hidden.shape[0], hidden.shape[1], -1), out_weight
        )

        # ---- Pack outputs exactly like _pack(branch, conv_state, state) from reference:
        # any float32 part forces the whole concatenation into float32; new_state is float32.
        parts = [branch.reshape(-1), new_conv_state.reshape(-1), new_state.reshape(-1)]
        return torch.cat(parts).to(torch.float32)


SOLUTION = Int8Solution
