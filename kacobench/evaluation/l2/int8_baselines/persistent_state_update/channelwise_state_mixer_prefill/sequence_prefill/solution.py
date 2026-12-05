# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality-reference for mamba1_mixer_prefill.

Quantizes every floating-point operand once at the public operation boundary
with one per-tensor scale (amax / 127; zero-tensor scale = 1.0), uses
round-to-nearest ties-to-even into int8 [-127, 127], then dequantizes to
float32.  The native Mamba-1 prefill math (RMSNorm -> input projection ->
causal depthwise conv1d + SiLU -> x/dt/B/C projections -> per-channel selective
scan with z gate -> output projection) runs on the dequantized float32 tensors,
with float32 accumulation throughout.  Indices, shapes and scalar metadata are
not quantized.

This matches the KACo frozen INT8 reference contract byte-for-byte.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Per-tensor symmetric INT8 quantize -> dequantize (fake quant).               #
# --------------------------------------------------------------------------- #


def _fake_quant_int8(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantization, dequantized back to float32.

    * requires finite inputs
    * scale = amax / 127 for non-zero tensors; 1.0 for all-zero tensors
    * q = clamp(round_ties_to_even(x / scale), -127, 127)  (the -128 bin is unused)
    * returns q.float() * scale
    """
    w = t.detach().to(torch.float32)
    if not torch.all(torch.isfinite(w)):
        raise ValueError("non-finite input to INT8 quantizer")
    amax = w.abs().max()
    if amax.item() == 0.0:
        # scale = 1.0 and all values are zero: dequantized is zero.
        return w
    scale = amax / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return q * scale


# --------------------------------------------------------------------------- #
# Mamba-1 prefill math (operates on float32 dequantized tensors).              #
# --------------------------------------------------------------------------- #


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    norm = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return norm * weight.float()


def _causal_depthwise_conv1d_silu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
):
    """Causal depthwise conv1d followed by SiLU; prefill path (zero history).

    x:      [B, L, C] float32
    weight: [C, K]    float32
    bias:   [C]       float32
    Returns (y [B, L, C] float32, conv_state [B, C, K] float32).
    conv_state holds the final K input positions (the decode cache).
    """
    raw = x.transpose(1, 2)  # [B, C, L]
    kernel = int(weight.shape[-1])
    out = F.conv1d(
        raw,
        weight.unsqueeze(1),
        bias,
        padding=kernel - 1,
        groups=raw.shape[1],
    )[:, :, : raw.shape[-1]]  # causal trim
    y = F.silu(out).transpose(1, 2)
    # Final K input positions (left-pad with zeros then take last K; matches
    # the reference for any L >= K or L < K).
    state = F.pad(raw, (kernel - raw.shape[-1], 0))[:, :, -kernel:]
    return y, state


def _mamba1_selective_scan(x, dt, b, c, z, a, d_skip, dt_bias, initial_state):
    """Per-channel (Mamba-1) selective SSM scan in float32.

    x, dt, z: [B, L, D]
    b, c:     [B, L, N]
    a:        [D, N]   (fixed, negative-valued SSM state matrix)
    d_skip:   [D]
    dt_bias:  [D]
    initial_state: [B, D, N]
    Returns (y [B, L, D] float32, final_state [B, D, N] float32).
    """
    s = initial_state.float()
    a_f = a.float()
    d_f = d_skip.float()
    dt_bias_f = dt_bias.float()

    outputs = []
    for t in range(x.shape[1]):
        xt = x[:, t].float()
        dtt = F.softplus(dt[:, t].float() + dt_bias_f.view(1, -1))  # [B, D]
        decay = torch.exp(dtt.unsqueeze(-1) * a_f.unsqueeze(0))  # [B, D, N]
        s = decay * s + dtt.unsqueeze(-1) * b[:, t].float().unsqueeze(1) * xt.unsqueeze(
            -1
        )
        yt = (s * c[:, t].float().unsqueeze(1)).sum(dim=-1) + d_f.unsqueeze(0) * xt
        yt = yt * F.silu(z[:, t].float())
        outputs.append(yt)
    y = torch.stack(outputs, dim=1)
    return y, s


def _pack(*parts: torch.Tensor) -> torch.Tensor:
    """Flatten and concatenate tensors in fp32 (the reference packing)."""
    return torch.cat([p.reshape(-1).to(torch.float32) for p in parts])


# --------------------------------------------------------------------------- #
# SOLUTION                                                                     #
# --------------------------------------------------------------------------- #


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # No persistent state: prefill starts from zero recurrent/conv state,
        # and run() receives all weights/activations each call.
        pass

    def forward(self, case_input):
        op = case_input["operation"]
        if op != "mamba1_mixer_prefill":
            raise ValueError(f"unsupported operation: {op!r}")

        # ---- 1. Quantize every floating-point input tensor at the boundary ----
        # One scale per tensor.  Scalars (norm_eps) and strings (operation) are
        # not quantized.
        a_q = _fake_quant_int8(case_input["a"])
        conv_bias_q = _fake_quant_int8(case_input["conv_bias"])
        conv_weight_q = _fake_quant_int8(case_input["conv_weight"])
        d_skip_q = _fake_quant_int8(case_input["d_skip"])
        dt_bias_q = _fake_quant_int8(case_input["dt_bias"])
        dt_proj_w_q = _fake_quant_int8(case_input["dt_proj_weight"])
        hidden_q = _fake_quant_int8(case_input["hidden"])
        in_w_q = _fake_quant_int8(case_input["in_weight"])
        norm_w_q = _fake_quant_int8(case_input["norm_weight"])
        out_w_q = _fake_quant_int8(case_input["out_weight"])
        x_proj_w_q = _fake_quant_int8(case_input["x_proj_weight"])
        eps = float(case_input["norm_eps"])

        # ---- 2. Mamba-1 prefill math on dequantized (float32) values ---------
        h = _rms_norm(hidden_q, norm_w_q, eps)  # [B, L, H]
        xz = F.linear(h, in_w_q)  # [B, L, 2*D]
        x, z = xz.chunk(2, dim=-1)  # each [B, L, D]
        x, conv_state = _causal_depthwise_conv1d_silu(x, conv_weight_q, conv_bias_q)

        state_size = a_q.shape[-1]
        dt_rank = dt_proj_w_q.shape[1]
        packed = F.linear(x, x_proj_w_q)  # [B, L, dt_rank + 2N]
        dt_lr, b_, c_ = torch.split(packed, (dt_rank, state_size, state_size), dim=-1)
        dt = F.linear(dt_lr, dt_proj_w_q)  # [B, L, D]

        B, D = x.shape[0], x.shape[-1]
        s0 = torch.zeros(B, D, state_size, device=x.device, dtype=torch.float32)
        y, state = _mamba1_selective_scan(
            x, dt, b_, c_, z, a_q, d_skip_q, dt_bias_q, s0
        )

        branch = F.linear(y, out_w_q)  # [B, L, H]

        # ---- 3. Pack (branch, conv_state, state) into one flat fp32 tensor --
        return _pack(branch, conv_state, state)


SOLUTION = Solution
