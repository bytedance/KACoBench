# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for matrix_state_update (Gated DeltaNet).

Quantizes FP operands (q, k, v, decay, beta, initial_state) once at the public boundary
using the prescribed per-tensor symmetric INT8 rule, then runs the native recurrence
in float32 on dequantized values. Returns the flat-packed (y, final_state) tensor
matching the reference contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize (round-to-nearest, ties-to-even).

    - Requires finite inputs.
    - amax = max(abs(t)); scale = amax / 127 if amax > 0 else 1.0.
    - q = clamp(round_ties_to_even(value / scale), -127, 127) as int8; -128 unused.
    - Dequantized = q.float() * scale.
    """
    work = t.detach().to(dtype=torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("non-finite input to INT8 quantize")
    amax = work.abs().amax()
    if amax.item() > 0:
        scale = amax / 127.0
    else:
        scale = torch.tensor(1.0, dtype=torch.float32, device=work.device)
    # torch.round implements round-to-nearest ties-to-even (bankers rounding).
    q = torch.clamp(torch.round(work / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class MatrixStateUpdateInt8:
    solution_id = "matrix_state_update_int8_ref"

    def __init__(self, case_context):
        return None

    def forward(self, case_input):
        op = case_input["operation"]
        assert op == "matrix_state_update", f"unsupported operation {op!r}"

        # --- 1. Quantize FP operands at the public boundary (one scale per tensor) ---
        q_dq = _quantize_dequantize(case_input["q"])
        k_dq = _quantize_dequantize(case_input["k"])
        v_dq = _quantize_dequantize(case_input["v"])
        decay_dq = _quantize_dequantize(case_input["decay"])
        beta_dq = _quantize_dequantize(case_input["beta"])
        sf = _quantize_dequantize(
            case_input["initial_state"]
        )  # state evolves in float32

        # --- 2. Run the native Gated DeltaNet recurrence in float32 ---
        # q, k, v: [B, L, H, D]; decay, beta: [B, L, H]; initial_state: [B, H, D, D].
        L = q_dq.shape[1]
        D = q_dq.shape[-1]
        scale = D**-0.5
        outputs = []

        for t in range(L):
            # Normalize k and q along the key/query dimension (L2 norm). These are
            # intermediate computations in float32; we do not re-quantize per step.
            kt = F.normalize(k_dq[:, t], dim=-1)
            qt = F.normalize(q_dq[:, t], dim=-1) * scale
            vt = v_dq[:, t]
            # 1) Decay the matrix state.
            sf = decay_dq[:, t].unsqueeze(-1).unsqueeze(-1) * sf
            # 2) Prediction-error rank-one update.
            prediction = torch.einsum("bhkv,bhk->bhv", sf, kt)
            error = vt - prediction
            delta = beta_dq[:, t].unsqueeze(-1) * error
            sf = sf + torch.einsum("bhk,bhv->bhkv", kt, delta)
            # 3) Read out.
            outputs.append(torch.einsum("bhkv,bhk->bhv", sf, qt))

        y = torch.stack(outputs, dim=1)  # [B, L, H, D] float32

        # --- 3. Pack output exactly like _pack(y.to(q.dtype), state, dtype=bf16) ---
        # Reference _gated_delta casts y to bf16 before packing; _pack then promotes
        # to float32 because state is float32. Result is a flat float32 vector.
        out_dtype = case_input["q"].dtype
        y_packed = y.to(out_dtype).reshape(-1).to(torch.float32)
        s_packed = sf.reshape(-1).to(torch.float32)
        return torch.cat([y_packed, s_packed])


SOLUTION = MatrixStateUpdateInt8
