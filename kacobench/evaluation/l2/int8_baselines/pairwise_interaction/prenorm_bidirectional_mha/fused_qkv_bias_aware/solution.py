# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference for prenorm_bidirectional_mha_fused_qkv_bias_aware.

Per-tensor symmetric INT8 quantization of all floating-point operands at the
public operation boundary, followed by the native float32 math on dequantized
values. Returns BF16 branch output (pre-residual-add MHA projection result).
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize in float32.

    - amax = max(abs(x)) over the whole tensor (requires finite).
    - scale = amax / 127 if nonzero else 1.0.
    - round-to-nearest, ties-to-even; clamp to [-127, 127]; -128 unused.
    - Return dequantized float32 tensor of the same shape.
    """
    xf = t.detach().to(torch.float32)
    if not torch.isfinite(xf).all():
        raise ValueError("non-finite value in quantization operand")
    amax = xf.abs().max()
    if amax == 0.0:
        scale = 1.0
        return torch.zeros_like(xf)
    scale = amax / 127.0
    # round-to-nearest ties-to-even is torch.round
    q = torch.round(xf / scale)
    q = q.clamp(-127.0, 127.0)
    return q * scale


class Solution:
    solution_id = "int8_pairwise_reference"

    def __init__(self, case_context):
        # No persistent state; weights arrive in run() each call for L2 formal.
        # But we can pre-quantize any fixed inputs that survive across runs if present.
        pass

    def forward(self, case_input):
        heads = int(case_input["heads"])
        norm_eps = float(case_input["norm_eps"])

        # 1. Quantize-dequantize every floating-point operand once at the boundary.
        hidden_q = _quantize_dequantize(case_input["hidden"])
        norm_w_q = _quantize_dequantize(case_input["norm_weight"])
        norm_b_q = _quantize_dequantize(case_input["norm_bias"])
        qkv_w_q = _quantize_dequantize(case_input["qkv_weight"])
        qkv_b_q = _quantize_dequantize(case_input["qkv_bias"])
        out_w_q = _quantize_dequantize(case_input["out_weight"])
        out_b_q = _quantize_dequantize(case_input["out_bias"])
        add_bias_q = _quantize_dequantize(case_input["additive_bias"])

        # All subsequent math runs in float32 on dequantized operands.
        x = hidden_q
        # 2. Pre-LayerNorm
        x = F.layer_norm(
            x, (x.shape[-1],), weight=norm_w_q, bias=norm_b_q, eps=norm_eps
        )
        # 3. Fused QKV projection + split
        qkv = F.linear(x, qkv_w_q, qkv_b_q)
        q, k, v = qkv.chunk(3, dim=-1)

        # 4. Multi-head reshape: (B, S, H*D) -> (B, H, S, D)
        b, s, _ = q.shape
        dim = q.shape[-1] // heads
        q = q.view(b, s, heads, dim).transpose(1, 2)
        k = k.view(b, s, heads, dim).transpose(1, 2)
        v = v.view(b, s, heads, dim).transpose(1, 2)

        # 5. Bidirectional (full) attention with additive bias.
        scale = dim**-0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        scores = scores + add_bias_q.to(scores.dtype)
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)

        # 6. Merge heads + output projection.
        merged = context.transpose(1, 2).contiguous().view(b, s, -1)
        branch = F.linear(merged, out_w_q, out_b_q)

        # Reference dtype is BF16.
        return branch.to(torch.bfloat16)


SOLUTION = Solution
