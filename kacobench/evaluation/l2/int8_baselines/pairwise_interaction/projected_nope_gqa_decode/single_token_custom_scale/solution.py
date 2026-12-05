# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 reference for projected_nope_gqa_decode.

Quantizes each float operand (weights, hidden, prior K/V cache) to INT8 with one
per-tensor symmetric scale, dequantizes to float32, then executes the NoPE GQA
decode in float32 and returns the concatenated bf16 flat output tensor required
by the case contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize then dequantize to float32.

    Uses round-to-nearest ties-to-even, clamps to [-127, 127], leaves -128
    unused. An all-zero tensor uses scale=1.0 so q=0 exactly.
    """
    tf = t.float()
    if not torch.isfinite(tf).all():
        raise ValueError("non-finite values in quantized tensor")
    amax = tf.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # torch.round implements ties-to-even (bankers rounding)
    q = torch.round(tf / scale).clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_per_tensor_nope_gqa_decode"

    def __init__(self, case_context):
        # No persistent state; weights/activations are quantized per call at the
        # public operation boundary.
        return None

    def forward(self, case_input):
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])

        # Cast all bf16 operands to float32 via the symmetric INT8 path.
        hidden = _quantize_dequantize(case_input["hidden"])  # (1,1,H)
        norm_w = _quantize_dequantize(case_input["norm_weight"])  # (H,)
        q_w = _quantize_dequantize(case_input["q_weight"])  # (H,H)
        k_w = _quantize_dequantize(case_input["k_weight"])  # (kvH*D,H)
        v_w = _quantize_dequantize(case_input["v_weight"])  # (kvH*D,H)
        o_w = _quantize_dequantize(case_input["o_weight"])  # (H,H)
        prior_k = _quantize_dequantize(case_input["prior_k"])  # (1,kvH,T,D)
        prior_v = _quantize_dequantize(case_input["prior_v"])  # (1,kvH,T,D)

        B, S, H = hidden.shape
        D = H // heads
        assert S == 1, "decode expects single token"

        # RMSNorm
        xf = hidden
        var = xf.square().mean(-1, keepdim=True)
        normed = xf * torch.rsqrt(var + norm_eps) * norm_w

        # Q/K/V projections (bias-free linear: x @ W^T)
        q = (
            F.linear(normed, q_w, None).view(B, S, heads, D).transpose(1, 2)
        )  # (B, heads, 1, D)
        k = (
            F.linear(normed, k_w, None).view(B, S, kv_heads, D).transpose(1, 2)
        )  # (B, kvH, 1, D)
        v = (
            F.linear(normed, v_w, None).view(B, S, kv_heads, D).transpose(1, 2)
        )  # (B, kvH, 1, D)

        # Append to KV cache
        updated_k = torch.cat([prior_k, k], dim=2)  # (1, kvH, T+1, D)
        updated_v = torch.cat([prior_v, v], dim=2)

        # GQA repeat interleave
        repeat = heads // kv_heads
        keys = updated_k.repeat_interleave(repeat, dim=1)  # (1, heads, T+1, D)
        values = updated_v.repeat_interleave(repeat, dim=1)

        # Attention: scores (B, heads, 1, T+1); single query -> no causal mask
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)
        context = torch.matmul(probs, values)  # (B, heads, 1, D)

        merged = context.transpose(1, 2).reshape(B, S, H)
        branch = F.linear(merged, o_w, None)  # (1,1,H)

        # Contract: concat(branch, updated_k, updated_v) all flattened, bf16
        out = torch.cat(
            [branch.reshape(-1), updated_k.reshape(-1), updated_v.reshape(-1)]
        )
        return out.to(torch.bfloat16)


SOLUTION = _Solution
