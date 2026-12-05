# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for decomposed_2d_relative_position_attention / compact_grid.

Per-tensor symmetric INT8 quantization applied to every floating-point operand at
the public operation boundary. All subsequent math (linear projections, relative
position score einsums, softmax attention, output projection) runs in float32 on
the dequantized values.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization helpers
# ---------------------------------------------------------------------------


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize + dequantize in float32.

    * amax = max(abs(t)); zero-tensor uses scale = 1.0.
    * scale = amax / 127 (nonzero tensor).
    * Round-to-nearest, ties-to-even; clamp to [-127, 127] (-128 unused).
    * Returns a float32 tensor with the same shape/device as the input.
    """
    assert torch.isfinite(t).all(), "quantize_dequantize requires finite input"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Core attention kernel (float32, manually implemented for determinism)
# ---------------------------------------------------------------------------


def _relative_table(value: torch.Tensor, size: int) -> torch.Tensor:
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


def _decomposed_relative_attention_f32(
    grid: torch.Tensor,
    qkv_w: torch.Tensor,
    qkv_b: torch.Tensor,
    out_w: torch.Tensor,
    out_b: torch.Tensor,
    rel_h_table: torch.Tensor,
    rel_w_table: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    """grid is (B, H, W, C) float32. All weight/bias/rel args are float32."""
    B, H, W, C = grid.shape
    dim = C // heads

    # ---- QKV linear (B, H, W, 3*C) ----
    # F.linear(input, weight, bias) = input @ weight.T + bias
    qkv = grid.reshape(B * H * W, C) @ qkv_w.t() + qkv_b
    qkv = qkv.view(B, H, W, 3 * C)
    q, k, v = qkv.chunk(3, dim=-1)  # each (B, H, W, C)

    # Reshape to (B, heads, H, W, dim)
    q = q.view(B, H, W, heads, dim).permute(0, 3, 1, 2, 4).contiguous()
    k = k.view(B, H, W, heads, dim).permute(0, 3, 1, 2, 4).contiguous()
    v = v.view(B, H, W, heads, dim).permute(0, 3, 1, 2, 4).contiguous()

    # ---- relative position bias tables (possibly interpolated) ----
    rel_h = _relative_table(rel_h_table, H)  # (2H-1, dim)
    rel_w = _relative_table(rel_w_table, W)  # (2W-1, dim)

    qh = torch.arange(H, device=grid.device)[:, None]
    kh = torch.arange(H, device=grid.device)[None, :]
    qw = torch.arange(W, device=grid.device)[:, None]
    kw = torch.arange(W, device=grid.device)[None, :]
    idx_h = (qh - kh + H - 1).long()  # (H, H)
    idx_w = (qw - kw + W - 1).long()  # (W, W)
    rel_h = rel_h[idx_h]  # (H, H, dim)
    rel_w = rel_w[idx_w]  # (W, W, dim)

    # ---- decomposed relative position scores ----
    # rel_h_score = einsum("bhqwd,qkd->bhqwk", q, rel_h)  -> (B, heads, H, W, H), then unsqueeze -1
    # rel_w_score = einsum("bhqwd,wvd->bhqwv", q, rel_w)  -> (B, heads, H, W, W), then unsqueeze -2
    # Combine to (B, heads, H, W, H, W) -> (B, heads, H*W, H*W)
    #
    # Implement as explicit matmuls for clarity:
    # rel_h[b,h,qh,qw,kh] = sum_d q[b,h,qh,qw,d] * rel_h[qh,kh,d]
    rel_h_score = torch.einsum("bhqwd,qkd->bhqwk", q, rel_h)  # (B, heads, H, W, H)
    rel_w_score = torch.einsum("bhqwd,wvd->bhqwv", q, rel_w)  # (B, heads, H, W, W)
    # broadcast: rel_h_score[..., None] is (B,heads,H,W,H,1), rel_w_score[..., None, :] is (B,heads,H,W,1,W)
    attn_bias = rel_h_score.unsqueeze(-1) + rel_w_score.unsqueeze(
        -2
    )  # (B,heads,H,W,H,W)
    attn_bias = attn_bias.reshape(B, heads, H * W, H * W)

    # ---- scaled dot product attention (manual, float32) ----
    qf = q.reshape(B, heads, H * W, dim)
    kf = k.reshape(B, heads, H * W, dim)
    vf = v.reshape(B, heads, H * W, dim)
    scale = dim**-0.5
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale + attn_bias
    # softmax along last dim
    scores = scores - scores.amax(dim=-1, keepdim=True)
    probs = torch.softmax(scores, dim=-1)
    context = torch.matmul(probs, vf)  # (B, heads, S, dim)

    # ---- merge heads ----
    context = context.view(B, heads, H, W, dim)
    merged = context.permute(0, 2, 3, 1, 4).reshape(B, H, W, C)

    # ---- output linear ----
    out = merged.reshape(B * H * W, C) @ out_w.t() + out_b
    out = out.view(B, H, W, C)
    return out


# ---------------------------------------------------------------------------
# Public solution object
# ---------------------------------------------------------------------------


class Solution:
    solution_id = "int8_decomposed_2d_relpos_attn"

    def __init__(self, case_context):
        # Nothing special in build; quantization happens per-run in float32 on the
        # operands `run()` receives. (Quantizing once per run is the contract.)
        return None

    def forward(self, case_input):
        # Disable any outer autocast so our INT8-dequant float32 path stays in float32.
        with (
            torch.autocast(device_type="cuda", enabled=False),
            torch.autocast(device_type="cpu", enabled=False),
        ):
            return self._run(case_input)

    def _run(self, case_input):
        heads = int(case_input["heads"])
        height = int(case_input["height"])
        width = int(case_input["width"])
        window = int(case_input.get("window_size", 0))
        hidden = case_input["hidden"]
        qkv_w = case_input["qkv_weight"]
        qkv_b = case_input["qkv_bias"]
        out_w = case_input["out_weight"]
        out_b = case_input["out_bias"]
        rel_h = case_input["rel_height"]
        rel_w = case_input["rel_width"]

        original_shape = hidden.shape
        target_dtype = torch.bfloat16  # reference returns bf16 under autocast on CUDA
        device = hidden.device

        # 1) Quantize + dequantize each floating-point operand to float32.
        hidden_dq = _quantize_dequantize(hidden)
        qkv_w_dq = _quantize_dequantize(qkv_w)
        qkv_b_dq = _quantize_dequantize(qkv_b)
        out_w_dq = _quantize_dequantize(out_w)
        out_b_dq = _quantize_dequantize(out_b)
        rel_h_dq = _quantize_dequantize(rel_h)
        rel_w_dq = _quantize_dequantize(rel_w)

        # 2) Reshape hidden as a 2D grid.
        grid = hidden_dq.view(original_shape[0], height, width, original_shape[-1])

        if window <= 0:
            out = _decomposed_relative_attention_f32(
                grid,
                qkv_w_dq,
                qkv_b_dq,
                out_w_dq,
                out_b_dq,
                rel_h_dq,
                rel_w_dq,
                heads,
            )
            out = out.reshape(original_shape)
        else:
            pad_h = (window - height % window) % window
            pad_w = (window - width % window) % window
            # F.pad on (B, C, H, W) layout
            padded = F.pad(grid.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h)).permute(
                0, 2, 3, 1
            )
            pH, pW = padded.shape[1], padded.shape[2]
            C = original_shape[-1]
            B = original_shape[0]
            nH = pH // window
            nW = pW // window
            windows = (
                padded.view(B, nH, window, nW, window, C)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(-1, window, window, C)
            )
            attended = _decomposed_relative_attention_f32(
                windows,
                qkv_w_dq,
                qkv_b_dq,
                out_w_dq,
                out_b_dq,
                rel_h_dq,
                rel_w_dq,
                heads,
            )
            restored = (
                attended.view(B, nH, nW, window, window, C)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(B, pH, pW, C)
            )
            out = restored[:, :height, :width].reshape(original_shape)

        # 3) Cast back to the input/activation dtype (fp32 on the proxy, bf16
        # under autocast); the reference returns in the autocast dtype.
        return out.to(target_dtype)


SOLUTION = Solution
