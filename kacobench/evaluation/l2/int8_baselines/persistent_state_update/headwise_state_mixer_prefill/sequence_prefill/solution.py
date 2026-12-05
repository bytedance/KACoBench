# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference for mamba2_mixer_prefill (headwise_state_mixer_prefill, sequence_prefill).

Per-tensor symmetric INT8 quantization of public operands; arithmetic in float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization helpers
# ---------------------------------------------------------------------------


def _qscale(t: torch.Tensor) -> float:
    """One scalar scale per tensor; 1.0 for all-zero tensors."""
    amax = float(t.detach().float().abs().max().item())
    if amax == 0.0:
        return 1.0
    return amax / 127.0


def _quantize(t: torch.Tensor) -> tuple[torch.Tensor, float, torch.dtype]:
    """Quantize a tensor to int8 with one per-tensor scale. Returns (q_int8, scale, orig_dtype)."""
    scale = _qscale(t)
    xf = t.detach().float()
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0).to(torch.int8)
    return q.cpu(), scale, t.dtype


def _dequantize(q: torch.Tensor, scale: float, device: torch.device) -> torch.Tensor:
    """Dequantize int8 -> float32 on the given device."""
    return q.to(device=device).float() * scale


# ---------------------------------------------------------------------------
# Core math (mirrors frozen_l2_state.py, in float32)
# ---------------------------------------------------------------------------


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    ) * weight.float()


def _granite_causal_depthwise(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    prior_state,
):
    """Causal depthwise conv1d (SiLU activation), with state."""
    raw = x.transpose(1, 2).float()  # (B, C, L)
    wf = weight.float().unsqueeze(1)  # (C, 1, K)
    bf = bias.float()
    kernel = int(weight.shape[-1])
    if prior_state is None:
        output = F.conv1d(raw, wf, bf, padding=kernel - 1, groups=raw.shape[1])[
            :, :, : raw.shape[-1]
        ]
        state = F.pad(raw, (kernel - raw.shape[-1], 0))[:, :, -kernel:]
    else:
        history = torch.cat([prior_state.float(), raw], dim=-1)
        state = history[:, :, -kernel:]
        output = F.conv1d(history, wf, bf, groups=raw.shape[1])[:, :, -raw.shape[-1] :]
    out = F.silu(output).transpose(1, 2)
    return out, state


def _mamba2_scan(
    a: torch.Tensor,
    d_skip: torch.Tensor,
    dt_bias: torch.Tensor,
    num_groups: int,
    chunk_size: int,
    x: torch.Tensor,
    dt: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    z: torch.Tensor,
    state: torch.Tensor,
):
    """Chunked SSD recurrence over [B, L, H, ...] in float32."""
    sf = state.float()
    af = a.float()
    df = d_skip.float()
    dtbf = dt_bias.float()
    group_repeat = x.shape[2] // num_groups

    outputs = []
    T = x.shape[1]
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        clen = end - start

        xc = x[:, start:end].float()
        dtc = F.softplus(dt[:, start:end].float() + dtbf.view(1, 1, -1))
        bc = b[:, start:end].float().repeat_interleave(group_repeat, dim=2)
        cc = c[:, start:end].float().repeat_interleave(group_repeat, dim=2)
        zc = z[:, start:end].float()

        log_decay = dtc * af.view(1, 1, -1)
        prefix = torch.cumsum(log_decay, dim=1)
        pair_log = prefix.unsqueeze(2) - prefix.unsqueeze(1)
        pos = torch.arange(clen, device=x.device)
        lower = pos[:, None] >= pos[None, :]
        decay_kernel = torch.where(
            lower.view(1, clen, clen, 1),
            torch.exp(pair_log),
            torch.zeros((), device=x.device, dtype=pair_log.dtype),
        )

        update = dtc.unsqueeze(-1).unsqueeze(-1) * (xc.unsqueeze(-1) * bc.unsqueeze(-2))
        within_chunk = torch.einsum("btih,bihdn->bthdn", decay_kernel, update)
        from_prior = torch.exp(prefix).unsqueeze(-1).unsqueeze(-1) * sf.unsqueeze(1)
        states = from_prior + within_chunk
        sf = states[:, -1]

        yc = (states * cc.unsqueeze(-2)).sum(dim=-1)
        yc = yc + df.view(1, 1, -1, 1) * xc
        yc = yc * F.silu(zc)
        outputs.append(yc)

    y = torch.cat(outputs, dim=1)
    return y, sf


def _pack(*parts: torch.Tensor) -> torch.Tensor:
    """Flat concatenation matching the reference pack: fp32 if any part is fp32."""
    target = (
        torch.float32
        if any(p.dtype == torch.float32 for p in parts)
        else parts[0].dtype
    )
    return torch.cat([p.reshape(-1).to(target) for p in parts])


# ---------------------------------------------------------------------------
# Solution object
# ---------------------------------------------------------------------------


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # Preprocess fixed state (weights, biases, scalar params).
        # Quantize fixed floating-point weights/biases ONCE here (per-tensor symmetric INT8).
        ci = case_context["case_input"]
        self._weights_q = {}
        for key in (
            "a",
            "conv_bias",
            "conv_weight",
            "d_skip",
            "dt_bias",
            "in_weight",
            "norm_weight",
            "out_weight",
            "post_gate_norm",
        ):
            self._weights_q[key] = _quantize(ci[key])

        self._scalars = {
            "norm_eps": float(ci["norm_eps"]),
            "chunk_size": int(ci["chunk_size"]),
            "head_dim": int(ci["head_dim"]),
            "heads": int(ci["heads"]),
            "kernel_size": int(ci["kernel_size"]),
            "num_groups": int(ci["num_groups"]),
            "state_size": int(ci["state_size"]),
        }

    def forward(self, case_input):
        s = self._scalars
        hidden = case_input["hidden"]
        device = hidden.device

        # ---- Quantize per-call activation once at the public boundary ----
        hidden_q, hidden_scale, _ = _quantize(hidden)
        hidden_dq = _dequantize(hidden_q, hidden_scale, device)

        # ---- Dequantize fixed weights onto the run device ----
        w = {
            k: _dequantize(q, sc, device) for k, (q, sc, _d) in self._weights_q.items()
        }

        heads = s["heads"]
        dim = s["head_dim"]
        state_size = s["state_size"]
        num_groups = s["num_groups"]
        chunk_size = s["chunk_size"]
        eps = s["norm_eps"]
        inner = heads * dim
        conv_dim = inner + 2 * num_groups * state_size

        # ---- Forward math in float32 on dequantized operands ----
        h = _rms_norm(hidden_dq, w["norm_weight"], eps)
        projected = F.linear(h, w["in_weight"])

        gate, xbc, dt = torch.split(projected, (inner, conv_dim, heads), dim=-1)

        xbc, conv_state = _granite_causal_depthwise(
            xbc, w["conv_weight"], w["conv_bias"], None
        )

        x, b, c = torch.split(
            xbc, (inner, num_groups * state_size, num_groups * state_size), dim=-1
        )
        b = b.view(x.shape[0], x.shape[1], num_groups, state_size)
        c = c.view(x.shape[0], x.shape[1], num_groups, state_size)
        xh = x.view(x.shape[0], x.shape[1], heads, dim)
        zh = gate.view_as(xh)

        initial = torch.zeros(
            x.shape[0], heads, dim, state_size, device=device, dtype=torch.float32
        )
        y, sstate = _mamba2_scan(
            w["a"],
            w["d_skip"],
            w["dt_bias"],
            num_groups,
            chunk_size,
            xh,
            dt,
            b,
            c,
            zh,
            initial,
        )

        # Gate-then-RMSNorm before output projection
        yflat = y.reshape(x.shape[0], x.shape[1], -1)
        yflat = _rms_norm(yflat, w["post_gate_norm"], eps)

        branch = F.linear(yflat, w["out_weight"])

        return _pack(branch, conv_state, sstate)


SOLUTION = Solution
