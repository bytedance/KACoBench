# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality reference for temporal_pack_projector / four_step_pack.

Operation (from card.md and kacobench.evaluation.l2.frozen_l2_structures):
    1. Pack four adjacent temporal tokens into channels:
         packed = x.reshape(B, T // pack, pack * C)
    2. bias-free Linear (in_weight) -> GELU -> bias-free Linear (out_weight)
    3. Return output in the input dtype (bf16).

INT8 numerical path (simple, auditable, per-tensor symmetric):
    - Quantize x, in_weight, out_weight once at the operation boundary.
    - scale = amax / 127 (or 1.0 for an all-zero tensor), amax = max(abs(t)).
    - q = clamp(round_ties_to_even(t / scale), -127, 127).int8()
    - Dequantize as q.float() * scale, then run the native op in float32.
    - Cast the final result back to the input dtype (bf16)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_per_tensor_symmetric(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize -> dequantize, returning float32.

    - Requires finite inputs.
    - scale = amax / 127 for nonzero tensors; 1.0 for all-zero tensors.
    - Round-to-nearest ties-to-even (torch.round); clamps to [-127, 127] (-128 unused).
    """
    assert torch.isfinite(t).all(), "INT8 reference requires finite inputs"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: scale=1.0 keeps the exact zeros; dequantized form is zeros in float32.
        return t_f32  # already zeros
    scale = amax / 127.0
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class TemporalPackProjectorINT8:
    solution_id = "temporal_pack_projector_int8_reference"

    def __init__(self, case_context):
        # Nothing to pre-build; we quantize weights once per run at the public boundary.
        # (Per the task, quantize each selected operand once at the public operation boundary
        # -- for weights we could cache here, but the reference contract is clearer if we
        # quantize inside run() to keep the "one public boundary" semantics auditable. We
        # quantize only once per run(), not repeatedly per intermediate.)
        pass

    def forward(self, case_input):
        x = case_input["x"]
        in_w = case_input["in_weight"]
        out_w = case_input["out_weight"]
        pack = int(case_input["pack_size"])
        orig_dtype = x.dtype
        device = x.device

        # 1. Quantize every floating-point operand once at the op boundary.
        #    Indices / int metadata (pack_size, operation, etc.) are not quantized.
        x_q = _quantize_per_tensor_symmetric(x)
        in_w_q = _quantize_per_tensor_symmetric(in_w)
        out_w_q = _quantize_per_tensor_symmetric(out_w)

        # 2. Discrete control / shape packing stays in plain integer/index land.
        B, T, C = x_q.shape
        assert T % pack == 0, f"seq_len {T} must divide pack_size {pack}"
        packed = x_q.reshape(B, T // pack, pack * C)

        # 3. Native math in float32 on dequantized operands: Linear -> GELU -> Linear (no bias).
        h = F.linear(packed, in_w_q)
        h = F.gelu(h)
        out = F.linear(h, out_w_q)

        # 4. Return in the original (bf16) dtype, on the original device.
        return out.to(device=device, dtype=orig_dtype)


SOLUTION = TemporalPackProjectorINT8
