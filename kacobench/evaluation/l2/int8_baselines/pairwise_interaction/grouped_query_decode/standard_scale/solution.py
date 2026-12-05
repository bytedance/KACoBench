# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for grouped_query_decode_core.

Quantizes the three numerical operands (Q, K_updated, V_updated) once at the
public operation boundary, then runs the attention math on dequantized float32
values.  Concatenation and repeat_interleave are routing/shape ops and are not
re-quantized.
"""

from __future__ import annotations

import torch


def _quantize_per_tensor_symm(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Symmetric per-tensor INT8 quantize.

    Returns (dequantized_float32_tensor, scale).
    - amax = max(abs(t)) over the whole tensor (finite values required).
    - scale = amax / 127   (scale = 1.0 if amax == 0).
    - q = round_ties_to_even(t / scale), clamped to [-127, 127], int8.
    - dequantized = q.float() * scale  (returned, float32).
    """
    t_f32 = t.to(torch.float32)
    if not torch.all(torch.isfinite(t_f32)):
        raise ValueError("quantize: input contains non-finite values")
    amax = t_f32.abs().max().item()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # round-to-nearest, ties-to-even is torch.round's default
    q = torch.round(t_f32 / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    deq = q.to(torch.float32) * scale
    return deq, scale


class _Solution:
    solution_id = "int8_per_tensor_symm"

    def __init__(self, case_context):
        # Nothing to preprocess; fixed state (attention_scale, operation) can be
        # read fresh from case_input each run.
        return None

    def forward(self, case_input):
        # --- Fetch inputs (bf16 on device) ---
        q = case_input["q"]
        current_k = case_input["current_k"]
        current_v = case_input["current_v"]
        prior_k = case_input["prior_k"]
        prior_v = case_input["prior_v"]
        attention_scale = float(case_input["attention_scale"])

        # --- Discrete / routing ops in native precision: cache append + group-repeat ---
        # Concat past+current to form the logical K/V operands.  This is shape
        # routing, not arithmetic; we do it BEFORE quantizing so that each
        # numerical operand (Q, K, V) is quantized as a single tensor with one
        # scale.
        k_updated = torch.cat((prior_k, current_k), dim=2)  # (1, 8, S, 128)
        v_updated = torch.cat((prior_v, current_v), dim=2)  # (1, 8, S, 128)

        # --- Quantize the three numerical operands (per-tensor symmetric INT8) ---
        q_dq, _ = _quantize_per_tensor_symm(q)
        k_dq, _ = _quantize_per_tensor_symm(k_updated)
        v_dq, _ = _quantize_per_tensor_symm(v_updated)

        # --- Grouped-query repeat (routing, no new quantization) ---
        repeat = q.shape[1] // k_dq.shape[1]  # 32 // 8 = 4
        keys = k_dq.repeat_interleave(repeat, dim=1)  # (1, 32, S, 128)
        values = v_dq.repeat_interleave(repeat, dim=1)  # (1, 32, S, 128)

        # --- Attention math in float32 on dequantized values ---
        # scores: (1, 32, 1, S)
        scores = torch.matmul(q_dq, keys.transpose(-1, -2)) * attention_scale
        # softmax in float32 for numerical stability
        probs = torch.softmax(scores.to(torch.float32), dim=-1)
        # context: (1, 32, 1, 128)
        context = torch.matmul(probs, values)

        # --- Output: concat(context.flat, K_updated.flat, V_updated.flat) ---
        # K/V in the output must reflect the INT8 quantization we applied, so
        # use the dequantized versions (k_dq, v_dq) — same dtype/shape as k_updated
        # but after the quantization round-trip.
        out = torch.cat((context.reshape(-1), k_dq.reshape(-1), v_dq.reshape(-1)))
        # Match reference output dtype (bf16)
        return out.to(q.dtype)


SOLUTION = _Solution
