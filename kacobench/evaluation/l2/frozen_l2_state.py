# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compact references for the three frozen L2 persistent-state mechanisms.

The scored module contracts return the residual-branch update followed by the
final convolution/recurrent states in one flat tensor.  This makes state writes
observable without calling recurrent state a KV cache.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normalized = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    # Native Mamba keeps the accumulated residual stream in FP32 while the
    # fused RMSNorm returns the branch input in the checkpoint norm-weight
    # dtype (FP16 for the frozen T1-2 phase).  Restoring ``x.dtype`` would make
    # the middle/deep real boundary FP32 and therefore incompatible with the
    # checkpoint's FP16 projections.  The weight dtype is the actual branch
    # compute/output contract.
    return (normalized * weight.float()).to(weight.dtype)


def _pack(*parts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    target = torch.float32 if any(p.dtype == torch.float32 for p in parts) else dtype
    return torch.cat([p.reshape(-1).to(target) for p in parts])


def _mamba1_causal_depthwise(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    prior_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native Mamba-1 K-wide causal depthwise Conv1d and cache update.

    Upstream ``mamba_ssm`` stores exactly K projected x values in its decode
    cache.  A prefill starts from implicit zeros and writes the final K values;
    a decode reads and updates that same K-wide state.
    """
    raw = x.transpose(1, 2)
    kernel = int(weight.shape[-1])
    if prior_state is None:
        output = F.conv1d(
            raw,
            weight.unsqueeze(1),
            bias,
            padding=kernel - 1,
            groups=raw.shape[1],
        )[:, :, : raw.shape[-1]]
        state = F.pad(raw, (kernel - raw.shape[-1], 0))[:, :, -kernel:]
    else:
        expected = (raw.shape[0], raw.shape[1], kernel)
        if tuple(prior_state.shape) != expected:
            raise ValueError(f"Mamba-1 convolution state must have shape {expected}")
        history = torch.cat([prior_state, raw], dim=-1)
        state = history[:, :, -kernel:]
        output = F.conv1d(
            history,
            weight.unsqueeze(1),
            bias,
            groups=raw.shape[1],
        )[:, :, -raw.shape[-1] :]
    return F.silu(output).transpose(1, 2), state


def _granite_causal_depthwise(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    prior_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Granite/Mamba-2 K-wide causal depthwise Conv1d and cache update."""
    raw = x.transpose(1, 2)
    kernel = int(weight.shape[-1])
    if prior_state is None:
        output = F.conv1d(
            raw,
            weight.unsqueeze(1),
            bias,
            padding=kernel - 1,
            groups=raw.shape[1],
        )[:, :, : raw.shape[-1]]
        state = F.pad(raw, (kernel - raw.shape[-1], 0))[:, :, -kernel:]
    else:
        if prior_state.shape != (raw.shape[0], raw.shape[1], kernel):
            raise ValueError(
                "Granite convolution state must have shape [B, conv_dim, K]"
            )
        history = torch.cat([prior_state, raw], dim=-1)
        state = history[:, :, -kernel:]
        output = F.conv1d(
            history,
            weight.unsqueeze(1),
            bias,
            groups=raw.shape[1],
        )[:, :, -raw.shape[-1] :]
    return F.silu(output).transpose(1, 2), state


def _gated_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact recurrent form of Qwen3.5's normalized gated-delta rule.

    ``decay`` is the multiplicative ``exp(g)`` factor.  State layout is
    ``[batch, head, key_dim, value_dim]`` as in the checkpoint implementation.
    """
    sf = state.float()
    outputs = []
    scale = q.shape[-1] ** -0.5
    for t in range(q.shape[1]):
        kt = F.normalize(k[:, t].float(), dim=-1)
        qt = F.normalize(q[:, t].float(), dim=-1) * scale
        vt = v[:, t].float()
        sf = decay[:, t].float().unsqueeze(-1).unsqueeze(-1) * sf
        prediction = torch.einsum("bhkv,bhk->bhv", sf, kt)
        error = vt - prediction
        delta = beta[:, t].float().unsqueeze(-1) * error
        sf = sf + torch.einsum("bhk,bhv->bhkv", kt, delta)
        outputs.append(torch.einsum("bhkv,bhk->bhv", sf, qt))
    return torch.stack(outputs, dim=1).to(q.dtype), sf


def _qwen_causal_conv(
    projected: torch.Tensor,
    weight: torch.Tensor,
    prior_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3.5 depthwise causal Conv1d and its exact K-wide cache update."""
    raw = projected.transpose(1, 2)
    kernel = int(weight.shape[-1])
    if prior_state is None:
        output = F.conv1d(
            raw,
            weight.unsqueeze(1),
            padding=kernel - 1,
            groups=raw.shape[1],
        )[:, :, : raw.shape[-1]]
        state = F.pad(raw, (kernel - raw.shape[-1], 0))[:, :, -kernel:]
    else:
        if prior_state.shape[-1] != kernel:
            raise ValueError("Qwen3.5 convolution state must retain exactly K values")
        history = torch.cat([prior_state, raw], dim=-1)
        state = history[:, :, -kernel:]
        output = F.conv1d(history, weight.unsqueeze(1), groups=raw.shape[1])[
            :, :, -raw.shape[-1] :
        ]
    return F.silu(output).transpose(1, 2), state


def _mamba1_scan(ci: dict[str, Any], x, dt, b, c, z, state):
    sf = state.float()
    a = ci["a"].float()
    d_skip = ci["d_skip"].float()
    dt_bias = ci["dt_bias"].float()
    if b.ndim != 3 or c.ndim != 3 or tuple(b.shape) != tuple(c.shape):
        raise ValueError(
            "Mamba-1 input-dependent B/C must share [B, L, state] geometry"
        )
    if x.ndim != 3 or dt.shape != x.shape or z.shape != x.shape:
        raise ValueError("Mamba-1 x/dt/z must share [B, L, channel] geometry")
    if state.shape != (x.shape[0], x.shape[2], b.shape[2]):
        raise ValueError("Mamba-1 recurrent state geometry does not match x and B/C")
    outputs = []
    for t in range(x.shape[1]):
        xt = x[:, t].float()
        dtt = F.softplus(dt[:, t].float() + dt_bias.view(1, -1))
        transition = torch.exp(dtt.unsqueeze(-1) * a.unsqueeze(0))
        sf = transition * sf + dtt.unsqueeze(-1) * b[:, t].float().unsqueeze(
            1
        ) * xt.unsqueeze(-1)
        yt = (sf * c[:, t].float().unsqueeze(1)).sum(dim=-1) + d_skip.unsqueeze(0) * xt
        yt = yt * F.silu(z[:, t].float())
        outputs.append(yt)
    return torch.stack(outputs, dim=1).to(x.dtype), sf


def _mamba2_scan(ci: dict[str, Any], x, dt, b, c, z, state, *, chunk_observer=None):
    """Chunked SSD recurrence with an independently observable chunk schedule.

    Within each chunk the complete state trajectory is formed from a lower
    triangular decay kernel.  Only the final state crosses a chunk boundary,
    so ``chunk_size`` genuinely determines the computation schedule rather than
    wrapping a per-token loop.
    """
    sf = state.float()
    a = ci["a"].float()
    d_skip = ci["d_skip"].float()
    dt_bias = ci["dt_bias"].float()
    num_groups = int(ci["num_groups"])
    if b.shape[2] != num_groups or c.shape[2] != num_groups:
        raise ValueError("Mamba-2 B/C group geometry does not match num_groups")
    if x.shape[2] % num_groups:
        raise ValueError("Mamba-2 heads must be divisible by B/C groups")
    group_repeat = x.shape[2] // num_groups
    chunk_size = int(ci["chunk_size"])
    if chunk_size <= 0:
        raise ValueError("Mamba-2 chunk_size must be positive")

    outputs = []
    for start in range(0, x.shape[1], chunk_size):
        end = min(start + chunk_size, x.shape[1])
        if chunk_observer is not None:
            chunk_observer(start, end)

        xc = x[:, start:end].float()
        dtc = F.softplus(dt[:, start:end].float() + dt_bias.view(1, 1, -1))
        bc = b[:, start:end].float().repeat_interleave(group_repeat, dim=2)
        cc = c[:, start:end].float().repeat_interleave(group_repeat, dim=2)
        zc = None if z is None else z[:, start:end].float()

        # log_decay[b,t,h] is log(alpha_t).  Prefix differences construct
        # prod_{j=i+1..t} alpha_j for every lower-triangular (t,i) pair.
        log_decay = dtc * a.view(1, 1, -1)
        prefix = torch.cumsum(log_decay, dim=1)
        pair_log = prefix.unsqueeze(2) - prefix.unsqueeze(1)
        positions = torch.arange(end - start, device=x.device)
        lower = positions[:, None] >= positions[None, :]
        decay_kernel = torch.where(
            lower.view(1, end - start, end - start, 1),
            torch.exp(pair_log),
            torch.zeros((), device=x.device, dtype=pair_log.dtype),
        )

        update = dtc.unsqueeze(-1).unsqueeze(-1) * (xc.unsqueeze(-1) * bc.unsqueeze(-2))
        within_chunk = torch.einsum("btih,bihdn->bthdn", decay_kernel, update)
        from_prior = torch.exp(prefix).unsqueeze(-1).unsqueeze(-1) * sf.unsqueeze(1)
        states = from_prior + within_chunk
        sf = states[:, -1]

        yc = (states * cc.unsqueeze(-2)).sum(dim=-1)
        yc = yc + d_skip.view(1, 1, -1, 1) * xc
        if zc is not None:
            yc = yc * F.silu(zc)
        outputs.append(yc)
    return torch.cat(outputs, dim=1), sf


def persistent_state_output(
    meta: dict, ci: dict[str, Any], dtype: torch.dtype
) -> torch.Tensor:
    """Run a core or architecture-module state contract."""
    op = str(ci.get("operation") or meta.get("operation"))
    if op == "matrix_state_update":
        y, state = _gated_delta(
            ci["q"], ci["k"], ci["v"], ci["decay"], ci["beta"], ci["initial_state"]
        )
        return _pack(y, state, dtype=dtype)
    if op == "channelwise_state_scan":
        y, state = _mamba1_scan(
            ci, ci["x"], ci["dt"], ci["b"], ci["c"], ci["z"], ci["initial_state"]
        )
        return _pack(y, state, dtype=dtype)
    if op == "headwise_state_scan":
        y, state = _mamba2_scan(
            ci, ci["x"], ci["dt"], ci["b"], ci["c"], None, ci["initial_state"]
        )
        return _pack(y, state, dtype=dtype)

    hidden = _rms_norm(ci["hidden"], ci["norm_weight"], float(ci["norm_eps"]))
    if op.startswith("gated_delta_mixer_"):
        key_heads = int(ci["key_heads"])
        value_heads = int(ci["value_heads"])
        key_dim = int(ci["key_head_dim"])
        value_dim = int(ci["value_head_dim"])
        qkv = F.linear(hidden, ci["qkv_weight"])
        qkv, conv_state = _qwen_causal_conv(
            qkv, ci["conv_weight"], ci.get("conv_state")
        )
        q, k, v = torch.split(
            qkv,
            (key_heads * key_dim, key_heads * key_dim, value_heads * value_dim),
            dim=-1,
        )
        q = q.view(*q.shape[:2], key_heads, key_dim)
        k = k.view(*k.shape[:2], key_heads, key_dim)
        v = v.view(*v.shape[:2], value_heads, value_dim)
        if value_heads % key_heads:
            raise ValueError("Qwen3.5 value heads must be divisible by key heads")
        repeat = value_heads // key_heads
        q = q.repeat_interleave(repeat, dim=2)
        k = k.repeat_interleave(repeat, dim=2)
        beta = torch.sigmoid(F.linear(hidden, ci["beta_weight"]))
        raw_decay = F.linear(hidden, ci["decay_weight"])
        g = -torch.exp(ci["a_log"].float()).view(1, 1, -1) * F.softplus(
            raw_decay.float() + ci["dt_bias"].float().view(1, 1, -1)
        )
        initial = ci.get("recurrent_state")
        if initial is None:
            initial = torch.zeros(
                hidden.shape[0],
                value_heads,
                key_dim,
                value_dim,
                device=hidden.device,
                dtype=torch.float32,
            )
        y, state = _gated_delta(q, k, v, torch.exp(g), beta, initial)
        z = F.linear(hidden, ci["z_weight"]).view(
            hidden.shape[0], hidden.shape[1], value_heads, value_dim
        )
        yf = y.float()
        normalized = yf * torch.rsqrt(
            yf.square().mean(dim=-1, keepdim=True) + float(ci["norm_eps"])
        )
        normalized = normalized.to(y.dtype) * ci["gated_norm_weight"].view(1, 1, 1, -1)
        gated = normalized * F.silu(z.float()).to(y.dtype)
        branch = F.linear(
            gated.reshape(hidden.shape[0], hidden.shape[1], -1), ci["out_weight"]
        )
        return _pack(branch, conv_state, state, dtype=dtype)

    if op.startswith("mamba1_mixer_"):
        x, z = F.linear(hidden, ci["in_weight"]).chunk(2, dim=-1)
        x, conv_state = _mamba1_causal_depthwise(
            x, ci["conv_weight"], ci["conv_bias"], ci.get("conv_state")
        )
        state_size = ci["a"].shape[-1]
        packed = F.linear(x, ci["x_proj_weight"])
        dt_low_rank, b, c = torch.split(
            packed,
            (ci["dt_proj_weight"].shape[1], state_size, state_size),
            dim=-1,
        )
        dt = F.linear(dt_low_rank, ci["dt_proj_weight"])
        initial = ci.get("recurrent_state")
        if initial is None:
            initial = torch.zeros(
                x.shape[0], x.shape[2], state_size, device=x.device, dtype=torch.float32
            )
        y, state = _mamba1_scan(ci, x, dt, b, c, z, initial)
        branch = F.linear(y, ci["out_weight"])
        return _pack(branch, conv_state, state, dtype=dtype)

    if op.startswith("mamba2_mixer_"):
        projected = F.linear(hidden, ci["in_weight"])
        heads = int(ci["heads"])
        dim = int(ci["head_dim"])
        state_size = int(ci["state_size"])
        num_groups = int(ci["num_groups"])
        inner = heads * dim
        conv_dim = inner + 2 * num_groups * state_size
        gate, xbc, dt = torch.split(projected, (inner, conv_dim, heads), dim=-1)
        xbc, conv_state = _granite_causal_depthwise(
            xbc, ci["conv_weight"], ci["conv_bias"], ci.get("conv_state")
        )
        x, b, c = torch.split(
            xbc, (inner, num_groups * state_size, num_groups * state_size), dim=-1
        )
        b = b.view(x.shape[0], x.shape[1], num_groups, state_size)
        c = c.view(x.shape[0], x.shape[1], num_groups, state_size)
        xh = x.view(x.shape[0], x.shape[1], heads, dim)
        zh = gate.view_as(xh)
        initial = ci.get("recurrent_state")
        if initial is None:
            initial = torch.zeros(
                x.shape[0],
                heads,
                dim,
                state_size,
                device=x.device,
                dtype=torch.float32,
            )
        y, state = _mamba2_scan(ci, xh, dt, b, c, zh, initial)
        # Granite-style gate-then-RMSNorm before the output projection.
        yflat = y.reshape(x.shape[0], x.shape[1], -1)
        yflat = _rms_norm(yflat, ci["post_gate_norm"], float(ci["norm_eps"]))
        branch = F.linear(yflat.to(hidden.dtype), ci["out_weight"])
        return _pack(branch, conv_state, state, dtype=dtype)
    raise ValueError(f"unsupported persistent-state operation: {op}")
