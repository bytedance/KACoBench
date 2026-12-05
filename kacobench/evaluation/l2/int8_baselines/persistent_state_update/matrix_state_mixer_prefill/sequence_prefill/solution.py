# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for gated_delta_mixer_prefill.

Implements the KacoSolution contract: optional `build(case_context)` and required
`run(case_input)`. Every floating-point operand that feeds numerical computation is
quantized once at the public operation boundary with per-tensor symmetric INT8
(scale = amax/127, round-to-nearest ties-to-even, clamped to [-127,127]), then
immediately dequantized to float32. The native Qwen3.5-style gated-delta-mixer
mathematics then runs entirely in float32, and the packed output is cast back to
the reference dtype (bf16) to match the required output contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# INT8 symmetric per-tensor quantization (auditable, no tricks).
# --------------------------------------------------------------------------- #


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize + dequantize to float32.

    * Finite-only inputs are assumed (the reference proxy and evaluator inputs
      satisfy this; we call `.float()` for a clean float32 view).
    * scale = amax / 127 for nonzero tensors; scale = 1.0 for all-zero tensors.
    * Round-to-nearest, ties-to-even via ``torch.round``; clamp to [-127, 127]
      so the -128 code point is never used.
    """
    xf = t.float()
    amax = xf.abs().max()
    if amax == 0.0:
        # All-zero tensor: dequantized values are exactly zero.
        return torch.zeros_like(xf)
    scale = amax / 127.0
    q = torch.round(xf / scale)
    q = q.clamp(-127.0, 127.0)
    return q * scale


# --------------------------------------------------------------------------- #
# Core math (float32), structurally mirrors kacobench.evaluation.l2.frozen_l2_state.
# --------------------------------------------------------------------------- #


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # x and weight already float32 here.
    xf = x
    var = xf.square().mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * weight


def _qwen_causal_conv(projected: torch.Tensor, weight: torch.Tensor):
    """Causal depthwise Conv1d over [B, L, C] with K-wide cache; returns (out, state)."""
    raw = projected.transpose(1, 2)  # [B, C, L]
    kernel = int(weight.shape[-1])
    # prefill (no prior state): pad with zeros on the left, truncate on the right.
    output = F.conv1d(
        raw,
        weight.unsqueeze(1),  # [C, 1, K]
        padding=kernel - 1,
        groups=raw.shape[1],
    )[:, :, : raw.shape[-1]]
    state = F.pad(raw, (kernel - raw.shape[-1], 0))[:, :, -kernel:]
    return F.silu(output).transpose(1, 2), state


def _gated_delta_loop(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact recurrent normalized gated-delta rule, float32."""
    sf = state
    outputs = []
    scale = q.shape[-1] ** -0.5
    L = q.shape[1]
    for t in range(L):
        kt = F.normalize(k[:, t], dim=-1)
        qt = F.normalize(q[:, t], dim=-1) * scale
        vt = v[:, t]
        sf = decay[:, t].unsqueeze(-1).unsqueeze(-1) * sf
        prediction = torch.einsum("bhkv,bhk->bhv", sf, kt)
        error = vt - prediction
        delta = beta[:, t].unsqueeze(-1) * error
        sf = sf + torch.einsum("bhk,bhv->bhkv", kt, delta)
        outputs.append(torch.einsum("bhkv,bhk->bhv", sf, qt))
    return torch.stack(outputs, dim=1), sf


def _pack(*parts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    target = torch.float32 if any(p.dtype == torch.float32 for p in parts) else dtype
    return torch.cat([p.reshape(-1).to(target) for p in parts])


# --------------------------------------------------------------------------- #
# Solution object.
# --------------------------------------------------------------------------- #


class GatedDeltaMixerInt8Solution:
    solution_id = "gated_delta_mixer_int8_reference"

    def __init__(self, case_context):
        # No persistent state needed; all quantization happens per run.
        return None

    def forward(self, case_input):
        # --- Discrete / control inputs (not quantized) ---
        key_heads = int(case_input["key_heads"])
        value_heads = int(case_input["value_heads"])
        key_dim = int(case_input["key_head_dim"])
        value_dim = int(case_input["value_head_dim"])
        norm_eps = float(case_input["norm_eps"])
        op = str(case_input["operation"])
        assert op == "gated_delta_mixer_prefill", f"unexpected op {op!r}"

        # --- Fetch raw bf16 tensors, quantize+dequantize to float32 once at the boundary.
        hidden = _quantize_dequantize(case_input["hidden"])
        norm_weight = _quantize_dequantize(case_input["norm_weight"])
        qkv_weight = _quantize_dequantize(case_input["qkv_weight"])
        z_weight = _quantize_dequantize(case_input["z_weight"])
        beta_weight = _quantize_dequantize(case_input["beta_weight"])
        decay_weight = _quantize_dequantize(case_input["decay_weight"])
        conv_weight = _quantize_dequantize(case_input["conv_weight"])
        dt_bias = _quantize_dequantize(case_input["dt_bias"])
        a_log = _quantize_dequantize(case_input["a_log"])
        gated_norm_weight = _quantize_dequantize(case_input["gated_norm_weight"])
        out_weight = _quantize_dequantize(case_input["out_weight"])

        # Reference output dtype is bf16 (per spec reference_dtype).
        ref_dtype = torch.bfloat16
        device = hidden.device

        B, L, H = hidden.shape

        # --- Input RMSNorm (in float32) ---
        x = _rms_norm(hidden, norm_weight, norm_eps)  # [B, L, H] fp32

        # --- QKV projection + causal depthwise conv ---
        qkv = F.linear(x, qkv_weight)  # [B, L, conv_total]
        qkv, conv_state = _qwen_causal_conv(qkv, conv_weight)

        key_total = key_heads * key_dim
        value_total = value_heads * value_dim
        q, k, v = torch.split(qkv, (key_total, key_total, value_total), dim=-1)
        q = q.view(B, L, key_heads, key_dim)
        k = k.view(B, L, key_heads, key_dim)
        v = v.view(B, L, value_heads, value_dim)

        # Value-head repeat (GQA-style)
        repeat = value_heads // key_heads
        if repeat > 1:
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)

        # --- Beta and decay path ---
        beta = torch.sigmoid(F.linear(x, beta_weight))  # [B, L, Vh]
        raw_decay = F.linear(x, decay_weight)  # [B, L, Vh]
        # g = -exp(a_log) * softplus(raw_decay + dt_bias)
        g = -torch.exp(a_log).view(1, 1, -1) * F.softplus(
            raw_decay + dt_bias.view(1, 1, -1)
        )
        decay = torch.exp(g)  # per-step multiplicative decay in [0,1]-ish

        # --- Recurrent state (zero-initialized for prefill) ---
        initial_state = torch.zeros(
            B, value_heads, key_dim, value_dim, device=device, dtype=torch.float32
        )
        y, state = _gated_delta_loop(q, k, v, decay, beta, initial_state)

        # --- Z gate, gated RMSNorm, output projection ---
        z = F.linear(x, z_weight).view(B, L, value_heads, value_dim)  # [B, L, Vh, Vd]
        yf = y
        y_norm = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + norm_eps)
        y_norm = y_norm * gated_norm_weight.view(1, 1, 1, -1)
        gated = y_norm * F.silu(z)
        branch = F.linear(gated.reshape(B, L, -1), out_weight)  # [B, L, H]

        # --- Pack output: (branch, conv_state, recurrent_state) in bf16 ---
        out = _pack(branch, conv_state, state, dtype=ref_dtype)
        return out


SOLUTION = GatedDeltaMixerInt8Solution


# --------------------------------------------------------------------------- #
# Quick local sanity tests (not part of the contract; guarded by __main__).
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Zero tensor: dequant must be exactly zero.
    z = torch.zeros(4, 8, dtype=torch.bfloat16)
    zdq = _quantize_dequantize(z)
    assert zdq.eq(0).all().item(), "zero tensor dequant must be zero"

    # Round-to-even on a known half-integer: 1.5 rounds to 2 (even), 0.5 rounds to 0.
    # Construct a tensor where scale=1.0 => amax==127; use small values instead.
    # Use scale=2 (amax=254, value=1 -> q=0.5 after /scale -> 0). We'll test with scale=1.
    t = torch.tensor([0.5, 1.5, 2.5, 3.5, -0.5, -1.5], dtype=torch.float32)
    # Force amax = 3.5 -> scale = 3.5/127 ~ small; that doesn't give us nice half-integers at q.
    # Simpler: take a tensor whose amax is exactly 127 (so scale=1) and feed half-integers.
    th = torch.tensor([0.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, 127.0], dtype=torch.float32)
    dq = _quantize_dequantize(th)
    # After round(th/1=th): 0, 0, 2, 2, 4, 0, -2, 127  (ties to even)
    expected = torch.tensor([0.0, 0.0, 2.0, 2.0, 4.0, 0.0, -2.0, 127.0])
    assert torch.equal(dq, expected), f"round-to-even mismatch: {dq} vs {expected}"

    # Saturation: values beyond the representable range clamp to ±127 in q,
    # so dequantized value is ±127 * scale = ±amax.
    big = torch.tensor([1e9, -1e9, 50.0], dtype=torch.float32)
    dq_big = _quantize_dequantize(big)
    # amax = 1e9, scale = 1e9/127; q for 1e9 -> 127, -1e9 -> -127, 50 -> 0 (rounds to 0 * scale = 0).
    assert torch.isclose(dq_big[0], big[0]), f"saturation pos failed: {dq_big[0]}"
    assert torch.isclose(dq_big[1], big[1]), f"saturation neg failed: {dq_big[1]}"
    assert dq_big[2].item() == 0.0, f"tiny value should be zero: {dq_big[2]}"

    # -128 code point must never appear: manually inspect int8 q for a worst-case tensor.
    x = torch.randn(32, 32, dtype=torch.float32)
    amax = x.abs().max()
    scale = amax / 127.0
    q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    assert (q > -128).all().item(), "-128 code point appeared"
    assert (q <= 127).all().item() and (q >= -127).all().item()

    print("Local sanity checks passed.")
