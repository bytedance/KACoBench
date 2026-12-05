# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for decomposed_2d_relative_position_attention.

Quantizes each floating-point input tensor once with one per-tensor symmetric
scale (amax/127, round-ties-to-even, clamp to [-127, 127], no -128 code used),
dequantizes to float32, then runs the native projected-windowed 2D relative
position attention in float32. Indices, shapes, and discrete control stay in
their native integer types.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize to float32 in place of t.

    * Requires finite inputs.
    * scale = amax/127 for nonzero tensors, scale = 1.0 for all-zero tensors.
    * round-to-nearest ties-to-even (torch.round), clamp to [-127, 127].
    * -128 encoding is unused.
    * Returns a float32 tensor on the same device.
    """
    x = t.float()  # canonical float32 for amax / quantization math
    if not torch.isfinite(x).all():
        raise ValueError("quantize_dequantize: non-finite input detected")
    amax = x.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


def _relative_table(value: torch.Tensor, size: int) -> torch.Tensor:
    """Interpolate 1-D relative-position table to length 2*size-1 if needed."""
    target = 2 * size - 1
    if value.shape[0] == target:
        return value
    return (
        F.interpolate(
            value.transpose(0, 1).unsqueeze(0),
            size=target,
            mode="linear",
            align_corners=False,
        )
        .squeeze(0)
        .transpose(0, 1)
    )


def _decomposed_relative_attention(
    grid: torch.Tensor, qkv_w, qkv_b, out_w, out_b, rel_h_table, rel_w_table, heads: int
):
    """Projected 2D attention over one (batched) grid, operating entirely in fp32."""
    bsz, height, width, hidden_size = grid.shape
    dim = hidden_size // heads

    # QKV projection (linear) on dequantized fp32 operands.
    qkv = F.linear(grid, qkv_w, qkv_b)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(bsz, height, width, heads, dim).permute(0, 3, 1, 2, 4)
    k = k.view(bsz, height, width, heads, dim).permute(0, 3, 1, 2, 4)
    v = v.view(bsz, height, width, heads, dim).permute(0, 3, 1, 2, 4)

    qh = torch.arange(height, device=grid.device)[:, None]
    kh = torch.arange(height, device=grid.device)[None, :]
    qw = torch.arange(width, device=grid.device)[:, None]
    kw = torch.arange(width, device=grid.device)[None, :]

    rel_h = _relative_table(rel_h_table, height)[(qh - kh + height - 1).long()]
    rel_w = _relative_table(rel_w_table, width)[(qw - kw + width - 1).long()]

    # Query-dependent decomposed relative-position logits (additive bias).
    rel_h_score = torch.einsum("bhqwd,qkd->bhqwk", q, rel_h).unsqueeze(-1)
    rel_w_score = torch.einsum("bhqwd,wvd->bhqwv", q, rel_w).unsqueeze(-2)
    attn_bias = (rel_h_score + rel_w_score).reshape(
        bsz, heads, height * width, height * width
    )

    q_flat = q.reshape(bsz, heads, height * width, dim)
    k_flat = k.reshape(bsz, heads, height * width, dim)
    v_flat = v.reshape(bsz, heads, height * width, dim)

    context = F.scaled_dot_product_attention(
        q_flat, k_flat, v_flat, attn_mask=attn_bias
    )

    merged = (
        context.view(bsz, heads, height, width, dim)
        .permute(0, 2, 3, 1, 4)
        .reshape_as(grid)
    )
    out = F.linear(merged, out_w, out_b)
    return out


class _Solution:
    solution_id = "int8_per_tensor_decomposed_2d_relpos_attn"

    def __init__(self, case_context):
        # No persistent state; all inputs vary per run and quantize at the boundary.
        return None

    def forward(self, case_input):
        heads = int(case_input["heads"])
        height = int(case_input["height"])
        width = int(case_input["width"])
        window = int(case_input.get("window_size", 0))

        # --- Quantize every floating-point operand once at the public boundary.
        hidden_q = _quantize_dequantize(case_input["hidden"])
        qkv_w = _quantize_dequantize(case_input["qkv_weight"])
        qkv_b = _quantize_dequantize(case_input["qkv_bias"])
        out_w = _quantize_dequantize(case_input["out_weight"])
        out_b = _quantize_dequantize(case_input["out_bias"])
        rel_h = _quantize_dequantize(case_input["rel_height"])
        rel_w = _quantize_dequantize(case_input["rel_width"])

        # --- Grid reshape (discrete, non-numeric control).
        grid = hidden_q.view(hidden_q.shape[0], height, width, hidden_q.shape[-1])

        if window <= 0:
            out = _decomposed_relative_attention(
                grid, qkv_w, qkv_b, out_w, out_b, rel_h, rel_w, heads
            ).reshape_as(hidden_q)
        else:
            # Windowed / pad-partition-reverse path.
            pad_h = (window - height % window) % window
            pad_w = (window - width % window) % window
            padded = F.pad(grid.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h)).permute(
                0, 2, 3, 1
            )
            padded_h, padded_w = padded.shape[1], padded.shape[2]
            windows = (
                padded.contiguous()
                .view(
                    hidden_q.shape[0],
                    padded_h // window,
                    window,
                    padded_w // window,
                    window,
                    hidden_q.shape[-1],
                )
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(-1, window, window, hidden_q.shape[-1])
            )
            attended = _decomposed_relative_attention(
                windows, qkv_w, qkv_b, out_w, out_b, rel_h, rel_w, heads
            )
            restored = (
                attended.view(
                    hidden_q.shape[0],
                    padded_h // window,
                    padded_w // window,
                    window,
                    window,
                    hidden_q.shape[-1],
                )
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(hidden_q.shape[0], padded_h, padded_w, hidden_q.shape[-1])
            )
            out = restored[:, :height, :width].reshape_as(hidden_q)

        # Reference return dtype is bf16 (weights/biases are bf16; autocast bf16 path).
        return out.to(torch.bfloat16)


SOLUTION = _Solution
