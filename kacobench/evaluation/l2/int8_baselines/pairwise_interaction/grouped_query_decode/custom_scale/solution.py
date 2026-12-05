# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for grouped_query_decode_core.

Quantizes each floating-point input tensor (q, current_k, current_v, prior_k,
prior_v) independently with one symmetric per-tensor scale, then runs the
native mathematical operation on the dequantized values in float32 and
returns the flattened bf16 result required by the contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize-dequantize with ties-to-even rounding.

    - amax = max(abs(t)) over the entire tensor
    - scale = amax / 127   (or 1.0 if amax == 0)
    - q = clamp(round_ties_to_even(t / scale), -127, 127) as int8
    - dequantized = q.float() * scale
    """
    assert t.is_floating_point(), "only float tensors are quantized"
    work = t.detach().to(torch.float32).contiguous()
    if not torch.isfinite(work).all():
        raise ValueError("INT8 quantization requires finite inputs")
    amax = float(work.abs().amax().item())
    if amax > 0.0:
        scale = amax / 127.0
    else:
        scale = 1.0
    q = torch.clamp(torch.round(work / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_grouped_query_decode"

    def __init__(self, case_context):
        # No fixed state; all floating-point tensors are refreshed per run()
        # and quantized at the operation boundary.
        return None

    def forward(self, case_input):
        # --- 1. Quantize each floating-point operand at the public boundary.
        q = _quantize_dequantize(case_input["q"])  # (1,12,1,64)
        current_k = _quantize_dequantize(case_input["current_k"])  # (1,4,1,64)
        current_v = _quantize_dequantize(case_input["current_v"])  # (1,4,1,64)
        prior_k = _quantize_dequantize(case_input["prior_k"])  # (1,4,1445,64)
        prior_v = _quantize_dequantize(case_input["prior_v"])  # (1,4,1445,64)
        # --- 2. Scalar control (float, not a tensor operand — not quantized).
        attention_scale = float(case_input["attention_scale"])

        # --- 3. Cache append (discrete shape control + concat on dequantized values).
        updated_k = torch.cat((prior_k, current_k), dim=2)  # (1,4,1446,64)
        updated_v = torch.cat((prior_v, current_v), dim=2)  # (1,4,1446,64)
        # GQA group repeat count — integer routing, not quantized.
        repeat = q.shape[1] // updated_k.shape[1]  # 12 // 4 == 3
        keys = updated_k.repeat_interleave(repeat, dim=1)  # (1,12,1446,64)
        values = updated_v.repeat_interleave(repeat, dim=1)  # (1,12,1446,64)

        # --- 4. Attention matmul / softmax / matmul in float32.
        # scores: (1,12,1,1446) — q, keys are float32 from dequantization
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        # softmax in float32 for numerical stability
        probs = F.softmax(scores, dim=-1)  # (1,12,1,1446)
        context = torch.matmul(probs, values)  # (1,12,1,64)

        # --- 5. Concatenate flattened outputs and cast to bf16 (contract dtype).
        out = torch.cat(
            (context.reshape(-1), updated_k.reshape(-1), updated_v.reshape(-1))
        ).to(torch.bfloat16)
        return out


SOLUTION = _Solution
