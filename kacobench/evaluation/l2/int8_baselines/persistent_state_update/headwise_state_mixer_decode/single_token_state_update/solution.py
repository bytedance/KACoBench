# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 reference implementation for mamba2_mixer_decode (single-token state update).

Per-tensor symmetric INT8 quantization at the public operation boundary: every
floating-point operand that participates in numerical computation is quantized
to INT8 with one scale per tensor, dequantized back to float32, and the native
mathematical operation runs in float32. Integer/control metadata (heads, dims,
chunk_size, eps, etc.) is left untouched.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# INT8 per-tensor symmetric quantize -> dequantize helper.
# --------------------------------------------------------------------------- #
def qdq(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize with round-ties-to-even, then dequantize.

    Returns a float32 tensor with the same shape as ``x`` on the same device.
    The -128 code is unused; values are clamped to [-127, 127].
    """
    xf = x.detach().to(torch.float32)
    if not torch.isfinite(xf).all():
        raise ValueError("quantize: input contains non-finite values")
    amax = xf.abs().max()
    if amax == 0.0:
        # All-zero tensor: dequantized is zeros (scale=1.0 chosen arbitrarily,
        # since 0/1*1 = 0 exactly).
        return torch.zeros_like(xf)
    scale = amax / 127.0
    q = torch.round(xf / scale)  # round-to-nearest, ties-to-even
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


# --------------------------------------------------------------------------- #
# KacoSolution
# --------------------------------------------------------------------------- #
class _Solution:
    solution_id = "int8_mamba2_decode"

    # No build-time work: every tensor is quantized at the run() boundary since
    # weights are supplied fresh in case_input for this case.
    def __init__(self, case_context) -> None:
        return None

    def forward(self, case_input):
        # ---- Pull integer / control metadata (NOT quantized). -----------------
        heads = int(case_input["heads"])
        head_dim = int(case_input["head_dim"])
        state_size = int(case_input["state_size"])
        num_groups = int(case_input["num_groups"])
        kernel_size = int(case_input["kernel_size"])
        # chunk_size is a structural control for the chunked scan; for the
        # single-token case it does not change the math but we read it to
        # respect the contract.
        _chunk_size = int(case_input["chunk_size"])
        norm_eps = float(case_input["norm_eps"])

        # ---- Quantize every floating-point operand at the public boundary. ----
        # Each operand is one tensor with one scale; dequantized values are fp32.
        hidden = qdq(case_input["hidden"])  # (1,1,768)
        norm_w = qdq(case_input["norm_weight"])  # (768,)
        in_w = qdq(case_input["in_weight"])  # (3376,768)
        conv_w = qdq(case_input["conv_weight"])  # (conv_dim, K)
        conv_bias = qdq(case_input["conv_bias"])  # (conv_dim,)
        out_w = qdq(case_input["out_weight"])  # (768, inner)
        a = qdq(case_input["a"])  # (heads,)   (FP32 in)
        d_skip = qdq(case_input["d_skip"])  # (heads,)
        dt_bias = qdq(case_input["dt_bias"])  # (heads,)
        post_gate_nw = qdq(case_input["post_gate_norm"])  # (inner,)
        conv_state = qdq(case_input["conv_state"])  # (1,conv_dim,K)
        rec_state = qdq(case_input["recurrent_state"])  # (1,heads,head_dim,state_size)

        # ---- Geometry derived from quantized (shape-preserving) tensors. ------
        inner = heads * head_dim
        conv_dim = conv_w.shape[0]

        # ---- RMSNorm (input projection path). --------------------------------
        # _rms_norm: normalized = x * rsqrt(mean(x^2, -1) + eps); result is in
        # weight dtype in the reference but we stay in float32 throughout.
        hf = hidden
        var = hf.square().mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + norm_eps)
        h_norm = hf * rstd * norm_w

        # ---- in_proj (F.linear) ----------------------------------------------
        # F.linear(x, W) = x @ W^T; we do it explicitly in float32.
        # h_norm shape (1,1,768); in_w shape (3376,768).
        projected = h_norm @ in_w.t()  # (1,1,3376)

        # ---- Split into gate, xbc, dt ----------------------------------------
        gate = projected[..., :inner]
        xbc = projected[..., inner : inner + conv_dim]
        dt_raw = projected[..., inner + conv_dim :]

        # ---- Granite causal depthwise conv1d, decode path (L=1) --------------
        # Transpose to [B, C, L] for conv1d.
        raw = xbc.transpose(1, 2)  # (1, conv_dim, 1)
        # history = cat([prior_state, raw], dim=-1) -> (1, conv_dim, K+1)
        history = torch.cat([conv_state, raw], dim=-1)
        new_conv_state = history[:, :, -kernel_size:]  # updated K-wide state
        # Depthwise conv1d: groups=C; weight viewed as (C,1,K).
        w_c = conv_w.unsqueeze(1)  # (conv_dim, 1, K)
        conv_out = F.conv1d(history, w_c, conv_bias, groups=conv_dim)
        # Take the last L=1 output positions and SiLU it.
        conv_out = F.silu(conv_out[:, :, -raw.shape[-1] :])  # (1, conv_dim, 1)
        xbc_post = conv_out.transpose(1, 2)  # (1, 1, conv_dim)

        # ---- Split xbc into x, b, c ------------------------------------------
        x_t = xbc_post[..., :inner]
        b_t = xbc_post[..., inner : inner + num_groups * state_size]
        c_t = xbc_post[..., inner + num_groups * state_size :]

        b_t = b_t.view(1, 1, num_groups, state_size)
        c_t = c_t.view(1, 1, num_groups, state_size)
        x_h = x_t.view(1, 1, heads, head_dim)
        z_h = gate.view(1, 1, heads, head_dim)

        # ---- Single-token Mamba-2 / SSD recurrence. --------------------------
        # Single token: we don't need the chunked kernel.
        # dtt = softplus(dt_raw + dt_bias), shape (1,1,heads)
        dtt = F.softplus(dt_raw + dt_bias.view(1, 1, -1))
        # Repeat b/c from groups to heads.
        group_repeat = heads // num_groups
        b_h = b_t.repeat_interleave(group_repeat, dim=2)  # (1,1,heads,state)
        c_h = c_t.repeat_interleave(group_repeat, dim=2)

        # transition = exp(dtt * a), shape (1,1,heads)
        transition = torch.exp(dtt * a.view(1, 1, -1))
        # state update: s = transition * s_prev + dtt * (x outer b)
        # rec_state shape (1,heads,head_dim,state)
        # transition, dtt are (1,1,heads); broadcast over batch=1 and position=1.
        prev_s = rec_state
        update = dtt.squeeze(1).unsqueeze(-1).unsqueeze(-1) * (
            x_h.squeeze(1).unsqueeze(-1) * b_h.squeeze(1).unsqueeze(-2)
        )  # (1,heads,head_dim,state)
        new_s = transition.squeeze(1).unsqueeze(-1).unsqueeze(-1) * prev_s + update

        # output y = (s * c).sum(-1) + d_skip * x; then gate with silu(z)
        y = (new_s * c_h.squeeze(1).unsqueeze(-2)).sum(dim=-1)  # (1,heads,head_dim)
        y = y + d_skip.view(1, -1, 1) * x_h.squeeze(1)
        y = y * F.silu(z_h.squeeze(1))  # (1,heads,head_dim)

        # ---- Gate-then-RMSNorm (post_gate_norm) ------------------------------
        y_flat = y.reshape(1, 1, inner)
        var_y = y_flat.square().mean(dim=-1, keepdim=True)
        rstd_y = torch.rsqrt(var_y + norm_eps)
        y_norm = y_flat * rstd_y * post_gate_nw
        # Reference casts y_norm to hidden.dtype (bf16) before out_proj.
        # Since the output is concatenated in float32 via _pack (because
        # recurrent_state is float32), and the INT8 numerical path uses fp32
        # arithmetic, we stay in fp32 here — the dtype of y_norm before the
        # matmul is bf16 in the reference but the final pack uplifts everything
        # to float32, so the observable contract (flat fp32 concat) is
        # preserved.

        # ---- out_proj --------------------------------------------------------
        branch = y_norm @ out_w.t()  # (1,1,768)

        # ---- Pack: branch, conv_state, recurrent_state flattened to fp32. ----
        out = torch.cat(
            [
                branch.reshape(-1).to(torch.float32),
                new_conv_state.reshape(-1).to(torch.float32),
                new_s.reshape(-1).to(torch.float32),
            ]
        )
        return out


SOLUTION = _Solution
