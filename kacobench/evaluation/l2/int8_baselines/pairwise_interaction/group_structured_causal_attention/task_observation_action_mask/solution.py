# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for group_structured_causal_attention.

Per-tensor symmetric INT8 quantization at the operation boundary, then float32
attention over the dequantized operands. The additive bias contains -inf
sentinels for masked positions; we treat those as discrete control (mask),
quantize only finite values, and restore -inf after dequantization.
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(tensor: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize then dequantize to float32.

    - amax = max(abs(finite values))
    - scale = amax / 127  (1.0 if the tensor is all zero / no finite values)
    - round-to-nearest, ties-to-even
    - clamp to [-127, 127]  (-128 unused)
    """
    # Compute amax over finite values only so NaN/Inf sentinels do not poison the scale.
    finite = tensor[torch.isfinite(tensor)]
    if finite.numel() == 0:
        # Entirely non-finite: return zeros (dequantized) scale 1 and let caller mask.
        return torch.zeros_like(tensor)
    amax = finite.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # Quantize with round-to-nearest ties-to-even (torch.round is ties-to-even).
    q = torch.clamp(torch.round(tensor / scale), -127.0, 127.0).to(torch.int8)
    # Dequantize.
    return q.to(torch.float32) * scale


def _quantize_dequantize_bias(bias: torch.Tensor) -> torch.Tensor:
    """Quantize additive attention bias, preserving -inf mask positions.

    The bias has finite entries (nominally 0.0 for visible positions) and -inf
    for masked positions. We quantize the finite values and explicitly restore
    -inf where it was present, since -inf is a discrete mask sentinel rather
    than a numeric value to be quantized.
    """
    out = _quantize_dequantize(bias)
    # Restore -inf exactly where it was (masked positions).
    out = out.masked_fill(torch.isinf(bias) & (bias < 0), float("-inf"))
    # Also propagate NaN defensively (not expected in this case).
    out = out.masked_fill(torch.isnan(bias), float("nan"))
    return out


class _Solution:
    solution_id = "int8_group_structured_causal_attention"

    def __init__(self, case_context):
        # No persistent state needed for this simple per-tensor INT8 reference.
        pass

    def forward(self, case_input):
        q = case_input["q"]
        k = case_input["k"]
        v = case_input["v"]
        bias = case_input["additive_bias"]

        original_dtype = q.dtype

        # --- Step 1: Quantize each floating-point operand at the op boundary ---
        q_dq = _quantize_dequantize(q.float())
        k_dq = _quantize_dequantize(k.float())
        v_dq = _quantize_dequantize(v.float())
        bias_dq = _quantize_dequantize_bias(bias.float())

        # --- Step 2: Native mathematical operation in float32 ---
        head_dim = q_dq.shape[-1]
        scale = head_dim**-0.5

        # scores = Q @ K^T / sqrt(d) + bias
        scores = torch.matmul(q_dq, k_dq.transpose(-1, -2)) * scale
        scores = scores + bias_dq.to(scores.dtype)

        # softmax then @ V
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        out = torch.matmul(probs.to(torch.float32), v_dq)

        # --- Step 3: Return in the required dtype (fp32 reference dtype for this L2 case) ---
        return out.to(original_dtype)


SOLUTION = _Solution
