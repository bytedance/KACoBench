# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 reference implementation for headwise_state_scan / head_organized_chunk.

Per-tensor symmetric INT8 quantization at the public operation boundary, then
a straightforward chunked Mamba-2/SSD scan in float32 on the dequantized values.
Output is the packed (y, final_state) flat FP32 vector matching the reference
contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest integer; ties round to even (banker's rounding)."""
    # torch.round already implements ties-to-even.
    return torch.round(x)


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize then dequantize to float32.

    scale = amax / 127 for a nonzero tensor, else 1.0.
    Unused -128 encoding (we clamp to [-127, 127]).
    """
    f = t.float()
    if not torch.isfinite(f).all():
        raise ValueError("quantize: input tensor contains non-finite values")
    amax = f.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    q = _round_ties_to_even(f / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


def _mamba2_scan(
    x, dt, b, c, a, d_skip, dt_bias, state, num_groups: int, chunk_size: int
):
    """Chunked SSD recurrence.  All operands are dequantized float32 tensors."""
    sf = state.clone()
    H = x.shape[2]
    group_repeat = H // num_groups
    L = x.shape[1]
    outputs = []

    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        T = end - start

        xc = x[:, start:end]
        dtc = F.softplus(dt[:, start:end] + dt_bias.view(1, 1, -1))
        bc = b[:, start:end].repeat_interleave(group_repeat, dim=2)
        cc = c[:, start:end].repeat_interleave(group_repeat, dim=2)

        # Lower-triangular decay kernel.
        log_decay = dtc * a.view(1, 1, -1)  # (B, T, H)
        prefix = torch.cumsum(log_decay, dim=1)  # (B, T, H)
        pair_log = prefix.unsqueeze(2) - prefix.unsqueeze(1)  # (B, T, T, H)
        positions = torch.arange(T, device=x.device)
        lower = positions[:, None] >= positions[None, :]  # (T, T)
        decay_kernel = torch.where(
            lower.view(1, T, T, 1),
            torch.exp(pair_log),
            torch.zeros((), device=x.device, dtype=pair_log.dtype),
        )  # (B, T, T, H)

        # Outer-product update per (b, i, h): (P, N) = dtc * xc * bc^T
        update = dtc.unsqueeze(-1).unsqueeze(-1) * (xc.unsqueeze(-1) * bc.unsqueeze(-2))
        # within_chunk[b, t, h, d, n] = sum_i decay_kernel[b,t,i,h] * update[b,i,h,d,n]
        within_chunk = torch.einsum("btih,bihdn->bthdn", decay_kernel, update)
        from_prior = torch.exp(prefix).unsqueeze(-1).unsqueeze(-1) * sf.unsqueeze(1)
        states = from_prior + within_chunk
        sf = states[:, -1]

        yc = (states * cc.unsqueeze(-2)).sum(dim=-1)
        yc = yc + d_skip.view(1, 1, -1, 1) * xc
        outputs.append(yc)

    y = torch.cat(outputs, dim=1)
    return y, sf


class Solution:
    solution_id = "int8_headwise_state_scan"

    def __init__(self, case_context):
        # No persistent state across run() calls; the operation carries
        # initial_state explicitly inside case_input.
        return None

    def forward(self, case_input):
        # ---- Pull operands (metadata is not quantized) ----
        a_in = case_input["a"]
        b_in = case_input["b"]
        c_in = case_input["c"]
        d_skip_in = case_input["d_skip"]
        dt_in = case_input["dt"]
        dt_bias_in = case_input["dt_bias"]
        initial_state_in = case_input["initial_state"]
        x_in = case_input["x"]

        chunk_size = int(case_input["chunk_size"])
        num_groups = int(case_input["num_groups"])

        # ---- Quantize each floating-point operand once at the boundary ----
        a = _quantize_dequantize(a_in)
        b = _quantize_dequantize(b_in)
        c = _quantize_dequantize(c_in)
        d_skip = _quantize_dequantize(d_skip_in)
        dt = _quantize_dequantize(dt_in)
        dt_bias = _quantize_dequantize(dt_bias_in)
        initial_state = _quantize_dequantize(initial_state_in)
        x = _quantize_dequantize(x_in)

        # ---- Native math on dequantized float32 ----
        y, final_state = _mamba2_scan(
            x,
            dt,
            b,
            c,
            a,
            d_skip,
            dt_bias,
            initial_state,
            num_groups=num_groups,
            chunk_size=chunk_size,
        )

        # ---- Pack output exactly like the reference: flat FP32 (y, final_state) ----
        return torch.cat([y.reshape(-1), final_state.reshape(-1)])


SOLUTION = Solution
