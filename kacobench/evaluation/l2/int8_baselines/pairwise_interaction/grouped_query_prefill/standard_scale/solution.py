# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for grouped-query prefill attention.

Implements the simple, auditable INT8 numerical path described in the task:
  1. Quantize Q, K, V (floating-point operands) per-tensor with symmetric INT8.
  2. Dequantize to float32 and run the explicit attention math in float32.
  3. Cast the final output back to the input dtype.
"""

import torch
import torch.nn.functional as F


def _quantize_per_tensor(x: torch.Tensor):
    """Symmetric per-tensor INT8 quantization with round-ties-to-even.

    Returns (dequantized_float32_tensor). The integer representation is not
    exposed; the function performs the full quantize -> dequantize round trip
    that defines the INT8 numerical semantics.
    """
    assert x.dtype.is_floating_point, "only quantize floating-point operands"
    assert torch.isfinite(x).all(), "non-finite values in quantized operand"

    # Compute amax over the entire tensor.
    amax = x.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale = 1.0 (dequantized stays zero).
        scale = torch.tensor(1.0, dtype=torch.float32, device=x.device)
    else:
        scale = amax.to(torch.float32) / 127.0

    # Quantize: q = round_to_nearest_even(x / scale), clamp to [-127, 127].
    x_f32 = x.to(torch.float32)
    q = torch.round(x_f32 / scale)  # round half to even is torch.round default
    q = q.clamp(-127, 127).to(torch.int8)

    # Dequantize back to float32.
    x_dq = q.to(torch.float32) * scale
    return x_dq


class _Solution:
    solution_id = "int8_per_tensor_gqa_prefill"

    def __init__(self, case_context):
        # No persistent state to precompute; all quantization happens at run()
        # on the refreshed q/k/v tensors.
        pass

    def forward(self, case_input):
        q = case_input["q"]
        k = case_input["k"]
        v = case_input["v"]
        scale = case_input["attention_scale"]
        # operation is always "grouped_query_prefill_core" per the card
        _ = case_input.get("operation", "grouped_query_prefill_core")

        orig_dtype = q.dtype
        device = q.device
        batch, num_q_heads, q_len, head_dim = q.shape
        _, num_kv_heads, kv_len, _ = k.shape

        # --- Step 1: quantize-dequantize the floating-point operands (per tensor) ---
        q_dq = _quantize_per_tensor(q)
        k_dq = _quantize_per_tensor(k)
        v_dq = _quantize_per_tensor(v)

        # --- Step 2: GQA head broadcasting ---
        # Map num_q_heads query heads onto num_kv_heads KV heads.
        # groups = num_q_heads // num_kv_heads (e.g. 32//8 = 4).
        groups = num_q_heads // num_kv_heads
        if groups > 1:
            # Repeat_interleave to expand KV heads to match query heads:
            # (B, H_kv, S, D) -> (B, H_kv*groups, S, D)
            k_dq = k_dq.repeat_interleave(groups, dim=1)
            v_dq = v_dq.repeat_interleave(groups, dim=1)

        # --- Step 3: scaled dot-product attention in float32 ---
        # scores[b, h, i, j] = sum_d Q[b,h,i,d] * K[b,h,j,d] * scale
        # Q @ K^T: (B, H, q_len, D) @ (B, H, D, kv_len) -> (B, H, q_len, kv_len)
        scores = torch.matmul(q_dq, k_dq.transpose(-2, -1)) * scale

        # Causal mask for prefill (q_len > 1); no mask for decode (q_len == 1).
        if q_len > 1:
            # Lower-triangular causal mask: position i can attend to positions j <= i.
            # Build a boolean mask of upper-triangular positions (j > i) and set to -inf.
            causal_mask = torch.triu(
                torch.ones(q_len, kv_len, dtype=torch.bool, device=device), diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        # Softmax over key/value position dimension (-1).
        attn = F.softmax(scores, dim=-1)
        # For rows that were fully masked (shouldn't happen with causal at position 0,
        # but guard against NaN from all-inf rows), replace NaNs with 0.
        attn = torch.nan_to_num(attn, nan=0.0)

        # out[b, h, i, d] = sum_j A[b,h,i,j] * V[b,h,j,d]
        out = torch.matmul(attn, v_dq)

        # --- Step 4: cast to the required output dtype ---
        return out.to(orig_dtype)


SOLUTION = _Solution
