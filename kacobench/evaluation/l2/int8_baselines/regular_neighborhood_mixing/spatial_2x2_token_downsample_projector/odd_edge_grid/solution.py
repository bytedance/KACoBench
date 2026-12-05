# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for spatial_2x2_token_downsample_projector (odd_edge_grid).

Per-tensor symmetric INT8 quantization: each floating-point operand is quantized once
at the public operation boundary with a single scale (amax / 127, or 1.0 for
all-zero tensors), using round-to-nearest ties-to-even and clamping to [-127, 127].
The dequantized operands then flow through the native op in float32; the final
output is cast back to the input dtype (fp16). Shapes, indices, routing, and
padding decisions use integer arithmetic on the original integer metadata.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _qdq(t: torch.Tensor) -> torch.Tensor:
    """Quantize a floating-point tensor to INT8 (per-tensor symmetric, ties-to-even)
    and immediately dequantize back to float32. The -128 bin is unused; zero
    tensors get scale = 1.0."""
    assert torch.isfinite(t).all(), "non-finite values in quantized operand"
    x = t.to(torch.float32)
    amax = x.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    # round-to-nearest ties-to-even is torch.round
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_spatial_2x2_token_downsample_projector"

    def __init__(self, case_context):
        # Optional one-time setup; nothing needed since all quantization happens
        # at the run() boundary and performance is not a goal.
        pass

    def forward(self, case_input):
        height = int(case_input["height"])
        width = int(case_input["width"])
        eps = float(case_input["norm_eps"])

        tokens = case_input["tokens"]
        out_dtype = tokens.dtype
        device = tokens.device

        # --- QDQ all floating-point operands at the public boundary ----------
        tokens_q = _qdq(tokens)
        nw = _qdq(case_input["norm_weight"])
        nb = _qdq(case_input["norm_bias"])
        iw = _qdq(case_input["in_weight"])
        ib = _qdq(case_input["in_bias"])
        ow = _qdq(case_input["out_weight"])
        ob = _qdq(case_input["out_bias"])

        # --- Restore 2D grid (discrete shape logic uses integer metadata) ----
        C = tokens_q.shape[-1]
        grid = tokens_q.view(tokens_q.shape[0], height, width, C)

        # Pad odd edges on right/bottom with zero (matches F.pad(0, w%2, 0, h%2))
        pad_h = height % 2
        pad_w = width % 2
        if pad_h or pad_w:
            # F.pad on NCHW layout; we have NHWC -> permute, pad, permute back
            grid = grid.permute(0, 3, 1, 2)
            grid = F.pad(grid, (0, pad_w, 0, pad_h))
            grid = grid.permute(0, 2, 3, 1)

        # Pack each 2x2 neighborhood into channels
        # Concatenate [top-left, top-right, bottom-left, bottom-right] along last dim
        packed = torch.cat(
            [
                grid[:, 0::2, 0::2, :],
                grid[:, 0::2, 1::2, :],
                grid[:, 1::2, 0::2, :],
                grid[:, 1::2, 1::2, :],
            ],
            dim=-1,
        )

        # --- LayerNorm over the packed channel dim (float32 arithmetic) ------
        # F.layer_norm normalizes over the last normalized_shape dimensions with
        # provided weight/bias; compute in float32.
        packed = F.layer_norm(packed, (packed.shape[-1],), nw, nb, eps)

        # --- Two-layer GELU projector (matmuls/accumulation in float32) ------
        hidden = F.gelu(F.linear(packed, iw, ib))
        out = F.linear(hidden, ow, ob)

        # Flatten spatial dims and return in the input dtype
        return out.flatten(1, 2).to(out_dtype)


SOLUTION = Solution
