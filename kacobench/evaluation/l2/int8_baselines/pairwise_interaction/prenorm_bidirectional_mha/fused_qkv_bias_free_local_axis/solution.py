# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for prenorm_bidirectional_mha_fused_qkv_bias_free.

Per-tensor symmetric INT8 quantization of floating-point operands at the public
operation boundary, with float32 arithmetic throughout the core computation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize-then-dequantize (round-to-nearest, ties-to-even).

    - amax = max(abs(t)) over the whole tensor (finite values required).
    - scale = amax / 127 for a nonzero tensor; 1.0 for an all-zero tensor.
    - q = clamp(round_ties_to_even(t / scale), -127, 127) cast to int8 (-128 unused).
    - dequantized = q.float() * scale  (back in float32, on the same device).
    """
    assert torch.isfinite(t).all(), "quantized tensor must contain only finite values"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale is 1.0 but the dequantized result stays zero.
        return t_f32.clone()
    scale = amax / 127.0
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_prenorm_bidirectional_mha_fused_qkv_bias_free"

    def __init__(self, case_context):
        # No timed-state preprocessing; weights arrive per run() call and are
        # quantized at the public boundary inside run().
        return None

    def forward(self, case_input):
        # --- Discrete / metadata inputs (not quantized) ---
        heads = int(case_input["heads"])
        norm_eps = float(case_input["norm_eps"])
        additive_bias = case_input[
            "additive_bias"
        ]  # attention mask/bias; may contain -inf
        device = case_input["hidden"].device

        # --- Floating-point operands quantized at the public boundary ---
        hidden_q = _quantize_dequantize(case_input["hidden"])
        norm_w_q = _quantize_dequantize(case_input["norm_weight"])
        norm_b_q = _quantize_dequantize(case_input["norm_bias"])
        qkv_w_q = _quantize_dequantize(case_input["qkv_weight"])
        out_w_q = _quantize_dequantize(case_input["out_weight"])

        # --- Core computation in float32 on dequantized values ---
        # 1. Biased pre-LayerNorm over the last axis.
        x = F.layer_norm(
            hidden_q,
            (hidden_q.shape[-1],),
            weight=norm_w_q,
            bias=norm_b_q,
            eps=norm_eps,
        )

        # 2. Fused bias-free QKV projection and split into Q, K, V.
        #    qkv_weight has shape (3*H, H); F.linear does x @ W^T, giving (B, T, 3*H).
        qkv = F.linear(x, qkv_w_q, None)
        q, k, v = qkv.chunk(3, dim=-1)

        # 3. Reshape to (B, heads, T, head_dim).
        B, T, H = q.shape
        head_dim = H // heads
        q = q.view(B, T, heads, head_dim).transpose(1, 2).contiguous()
        k = k.view(B, T, heads, head_dim).transpose(1, 2).contiguous()
        v = v.view(B, T, heads, head_dim).transpose(1, 2).contiguous()

        # 4. Full bidirectional attention in float32.
        scale = head_dim**-0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        # additive_bias is (1, 1 or heads, T, T); apply in float32 to preserve
        # any -inf mask entries (it is not quantized because it can carry the
        # discrete visibility mask in addition to any finite bias values).
        scores = scores + additive_bias.to(torch.float32)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        context = torch.matmul(probs.to(v.dtype), v)

        # 5. Merge heads back to (B, T, H).
        merged = context.transpose(1, 2).contiguous().view(B, T, H)

        # 6. Bias-free output projection.
        branch = F.linear(merged, out_w_q, None)

        # Output contract: same device as inputs; float32 (matches the FP32
        # reference_dtype observed on the proxy and the numerical dtype used
        # throughout the arithmetic).
        return branch.to(device=device, dtype=torch.float32)


SOLUTION = _Solution
