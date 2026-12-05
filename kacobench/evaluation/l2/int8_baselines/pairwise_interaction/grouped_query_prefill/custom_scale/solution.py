# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for grouped_query_prefill."""

import torch
import torch.nn.functional as F


def quantize_tensor(x: torch.Tensor):
    """Quantize a floating-point tensor to INT8 per-tensor symmetrically.

    Returns (q, scale) where q is int8 and scale is a Python float.
    - amax = max(abs(x)) over the entire tensor
    - scale = amax / 127 for nonzero tensors; 1.0 for all-zero tensors
    - q = clamp(round_ties_to_even(x / scale), -127, 127)  (int8, -128 unused)
    """
    assert x.dtype.is_floating_point, "only quantize floating-point tensors"
    assert torch.isfinite(x).all(), "non-finite values in tensor to quantize"
    amax = x.abs().max().item()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # Round to nearest, ties to even; clamp to [-127, 127]; cast to int8
    q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return q, scale


def dequantize_tensor(q: torch.Tensor, scale: float) -> torch.Tensor:
    """Dequantize an INT8 tensor back to float32."""
    return q.to(torch.float32) * scale


class GroupedQueryPrefillINT8:
    solution_id = "grouped_query_prefill_int8"

    def __init__(self, case_context):
        """One-time setup: nothing to preprocess since q/k/v are refreshed."""
        pass

    def forward(self, case_input):
        attention_scale = case_input["attention_scale"]
        q_bf16 = case_input["q"]  # (1, 12, S, D)
        k_bf16 = case_input["k"]  # (1, 4, S, D)
        v_bf16 = case_input["v"]  # (1, 4, S, D)

        device = q_bf16.device
        dtype_out = q_bf16.dtype  # bfloat16

        # --- Step 1: Quantize floating-point operands to INT8 (per tensor) ---
        q_q, q_scale = quantize_tensor(q_bf16)
        k_q, k_scale = quantize_tensor(k_bf16)
        v_q, v_scale = quantize_tensor(v_bf16)

        # --- Step 2: Dequantize to float32 for numerical computation ---
        q_f = dequantize_tensor(q_q, q_scale)  # float32
        k_f = dequantize_tensor(k_q, k_scale)
        v_f = dequantize_tensor(v_q, v_scale)

        # --- Step 3: Grouped-query attention: broadcast KV heads to Q heads ---
        # Q: (B, Hq, S, D), K/V: (B, Hkv, S, D)
        B, Hq, S, D = q_f.shape
        Hkv = k_f.shape[1]
        n_rep = Hq // Hkv  # number of Q heads per KV head (12/4 = 3)

        # Repeat KV heads: (B, Hkv, S, D) -> (B, Hq, S, D)
        # Using expand+reshape is equivalent to repeat_interleave but avoids a copy
        k_f = k_f[:, :, None, :, :].expand(B, Hkv, n_rep, S, D).reshape(B, Hq, S, D)
        v_f = v_f[:, :, None, :, :].expand(B, Hkv, n_rep, S, D).reshape(B, Hq, S, D)

        # --- Step 4: Causal mask for prefill (q_len == k_len == S > 1) ---
        # Lower-triangular mask: position i attends to positions 0..i
        # Build an additive mask: 0 on/below diagonal, -inf above
        causal_mask = torch.triu(
            torch.full((S, S), float("-inf"), device=device, dtype=torch.float32),
            diagonal=1,
        )

        # --- Step 5: Scaled dot-product attention in float32 ---
        # scores = Q @ K^T * attention_scale + mask
        # q_f: (B, Hq, S, D), k_f transposed: (B, Hq, D, S)
        scores = torch.matmul(q_f, k_f.transpose(-2, -1))  # (B, Hq, S, S)
        scores = scores * attention_scale
        scores = scores + causal_mask  # broadcast over B and Hq

        # Softmax along key dimension
        attn = F.softmax(scores, dim=-1)

        # out = A @ V
        out = torch.matmul(attn, v_f)  # (B, Hq, S, D), float32

        # --- Step 6: Cast to output dtype (bf16) ---
        return out.to(dtype_out)


SOLUTION = GroupedQueryPrefillINT8
