# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# The radial aggregation derives from KACoBench's MatterGen adaptation:
# the pre-MLP portion of AtomUpdateBlock.forward in
# mattergen/common/gemnet/layers/atom_update_block.py,
# revision 842ffe735f7d06cec89d56aa23d9f001e1124b30 (FAIR-Chem origin).
# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Microsoft Corporation.
# Modified for KACoBench: functional inputs, torch scatter_add_ aggregation
# and per-tensor INT8 quantization; the subsequent AtomUpdate MLP is excluded.
# MIT for the adapted portion: see THIRD_PARTY_LICENSES/MatterGen.txt
# and THIRD_PARTY_NOTICES.md.

"""
INT8 quality-reference implementation for radial_edge_modulated_neighbor_sum.

Per-tensor symmetric INT8 quantization:
  - Quantize each FP input tensor once at the operation boundary.
  - scale = amax / 127  (or 1.0 for an all-zero tensor).
  - q = clamp(round_ties_to_even(x / scale), -127, 127).int8()
  - Dequantize: x_dq = q.float() * scale
  - All subsequent math (matmul, elementwise multiply, scatter-add, scale)
    runs in float32 on the dequantized values.
"""

import torch


def quantize_tensor(x: torch.Tensor):
    """
    Symmetric per-tensor INT8 quantization.
    Returns (dequantized_float32_tensor, scale, q_int8).
    The dequantized tensor is what we feed to the float32 math.
    """
    assert x.dtype in (torch.float32, torch.float16, torch.bfloat16), (
        f"expected floating-point tensor, got {x.dtype}"
    )
    x_f = x.float()
    # Require finite inputs.
    if not torch.isfinite(x_f).all():
        raise ValueError("quantize_tensor: input contains non-finite values")

    amax = x_f.abs().max()
    if amax.item() == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=x.device)
        q = torch.zeros_like(x_f, dtype=torch.int8)
        return torch.zeros_like(x_f), scale, q

    scale = amax / 127.0
    # round-to-nearest ties-to-even is torch.round's default
    q = torch.round(x_f / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    x_dq = q.float() * scale
    return x_dq, scale, q


class KacoSolution:
    solution_id = "int8_reference"

    def __init__(self, case_context):
        # No build-time preprocessing needed; we quantize at the run() boundary
        # to keep the reference simple and auditable.
        pass

    def forward(self, case_input):
        edge_messages = case_input["edge_messages"]  # FP32 (E, H)
        radial_features = case_input["radial_features"]  # FP32 (E, RBF)
        weight = case_input["radial_projection_weight"]  # FP32 (H, RBF)
        sum_scale_factor = case_input["sum_scale_factor"]  # FP32 (1,)
        target_index = case_input["target_index"]  # int64 (E,)
        num_nodes = case_input["num_nodes"]  # int64 (1,)

        device = edge_messages.device
        N = num_nodes.item()
        H = edge_messages.shape[1]

        # ---- Quantize FP operands at the public boundary ----
        edge_messages_dq, _, _ = quantize_tensor(edge_messages)
        radial_features_dq, _, _ = quantize_tensor(radial_features)
        weight_dq, _, _ = quantize_tensor(weight)
        sum_scale_dq, _, _ = quantize_tensor(sum_scale_factor)

        # ---- Run the native math in float32 on dequantized values ----
        # 1) Project radial basis: (E, RBF) @ (RBF, H) -> (E, H)
        projected = radial_features_dq @ weight_dq.t()

        # 2) Modulate edge messages elementwise
        modulated = edge_messages_dq * projected

        # 3) Scatter-sum into target nodes
        out = torch.zeros(N, H, dtype=torch.float32, device=device)
        idx = target_index.unsqueeze(1).expand_as(modulated)
        out.scatter_add_(0, idx, modulated)

        # 4) Apply checkpoint scaling
        out = out * sum_scale_dq

        return out


SOLUTION = KacoSolution
