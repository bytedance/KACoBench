# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Readable INT8 quality-reference for `channelwise_state_scan` (Mamba-1 per-channel SSM).

Per-tensor symmetric INT8 quantization with one scalar scale per tensor. All
numerical operands (a, b, c, d_skip, dt, dt_bias, initial_state, x, z) are
quantized once at the public operation boundary; the recurrence runs in float32
on the dequantized values. Discrete control (shapes, loop bounds, op string)
is never quantized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 helpers (round-to-nearest, ties-to-even)
# ---------------------------------------------------------------------------


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize -> dequantize, returning float32.

    * Requires finite inputs.
    * scale = amax / 127, or 1.0 when the tensor is all zeros.
    * q = clamp(round_ties_to_even(t / scale), -127, 127)  (the -128 bin is unused)
    * returns q.float() * scale
    """
    tf = t.detach().to(torch.float32)
    if not torch.isfinite(tf).all():
        raise ValueError("quantize_dequantize: input contains non-finite values")
    amax = tf.abs().max()
    if amax.item() == 0.0:
        # All-zero tensor: no signal, use scale 1.0 (dequantized is zeros too).
        return tf  # already zeros
    scale = amax / 127.0
    # torch.round implements round-half-to-even ("banker's rounding")
    q = torch.clamp(torch.round(tf / scale), -127.0, 127.0)
    return q * scale


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class _Solution:
    solution_id = "int8_channelwise_state_scan"

    def __init__(self, case_context) -> None:
        # No persistent state to precompute; build is optional and unused.
        return None

    def forward(self, case_input) -> torch.Tensor:
        op = case_input["operation"]
        if op != "channelwise_state_scan":
            raise ValueError(f"unsupported operation: {op!r}")

        # --- 1. Cast to float32 and quantize-dequantize each operand -----------
        # Fixed parameters (a, d_skip, dt_bias) come in every call; quantize each once.
        a_q = _quantize_dequantize(case_input["a"])  # (H, N)
        d_skip_q = _quantize_dequantize(case_input["d_skip"])  # (H,)
        dt_bias_q = _quantize_dequantize(case_input["dt_bias"])  # (H,)

        # Per-call dynamic inputs.
        x_q = _quantize_dequantize(case_input["x"])  # (B, L, H), fp16 input
        dt_q = _quantize_dequantize(case_input["dt"])  # (B, L, H), fp16 input
        b_q = _quantize_dequantize(case_input["b"])  # (B, L, N), fp16 input
        c_q = _quantize_dequantize(case_input["c"])  # (B, L, N), fp16 input
        z_q = _quantize_dequantize(case_input["z"])  # (B, L, H), fp16 input
        state_q = _quantize_dequantize(case_input["initial_state"])  # (B, H, N)

        # --- 2. Mamba-1 per-channel selective scan in float32 ------------------
        # Recurrence (reference semantics from frozen_l2_state._mamba1_scan):
        #   for t in range(L):
        #     dtt      = softplus(dt[t] + dt_bias)          # (B, H)
        #     Abar     = exp(dtt[...,None] * a[None,:,:])   # (B, H, N)
        #     s        = Abar * s + dtt[...,None] * b[t,:,None,:] * x[t,:,:,None]
        #     y[t]     = (s * c[t,:,None,:]).sum(-1) + d_skip * x[t]
        #     y[t]    *= silu(z[t])
        B, L, H = x_q.shape
        N = b_q.shape[-1]
        device = x_q.device
        dtype = torch.float32

        # Validate geometry (discrete / not quantized).
        if b_q.ndim != 3 or c_q.ndim != 3 or b_q.shape != c_q.shape:
            raise ValueError("B/C must share [B, L, N] geometry")
        if dt_q.shape != x_q.shape or z_q.shape != x_q.shape:
            raise ValueError("dt/z must share [B, L, H] geometry with x")
        if state_q.shape != (B, H, N):
            raise ValueError("state must be [B, H, N]")
        if a_q.shape != (H, N) or d_skip_q.shape != (H,) or dt_bias_q.shape != (H,):
            raise ValueError("a/d_skip/dt_bias shape mismatch")

        s = state_q.clone()  # (B, H, N) fp32; mutated per step
        outputs = torch.empty((B, L, H), device=device, dtype=dtype)

        a_view = a_q.unsqueeze(0)  # (1, H, N)
        d_skip_view = d_skip_q.unsqueeze(0)  # (1, H)
        dt_bias_view = dt_bias_q.view(1, -1)  # (1, H)

        for t in range(L):
            xt = x_q[:, t, :]  # (B, H)
            dtt = F.softplus(dt_q[:, t, :] + dt_bias_view)  # (B, H)
            bt = b_q[:, t, :]  # (B, N)
            ct = c_q[:, t, :]  # (B, N)
            zt = z_q[:, t, :]  # (B, H)

            # transition: exp(dt * a)  shape (B, H, N)
            Abar = torch.exp(dtt.unsqueeze(-1) * a_view)
            # state update
            s = Abar * s + dtt.unsqueeze(-1) * bt.unsqueeze(1) * xt.unsqueeze(-1)
            # output: s . c + d_skip * x
            yt = (s * ct.unsqueeze(1)).sum(dim=-1) + d_skip_view * xt
            yt = yt * F.silu(zt)
            outputs[:, t, :] = yt

        # --- 3. Pack exactly as the reference does: flat concatenation of -----
        # y (cast to x's original dtype) and final state (fp32); _pack promotes
        # to fp32 because state is fp32.
        x_orig_dtype = case_input["x"].dtype
        y_out = outputs.to(x_orig_dtype)
        # Final state stays fp32 (matches reference).
        out_flat = torch.cat([y_out.reshape(-1).to(torch.float32), s.reshape(-1)])
        return out_flat


SOLUTION = _Solution
