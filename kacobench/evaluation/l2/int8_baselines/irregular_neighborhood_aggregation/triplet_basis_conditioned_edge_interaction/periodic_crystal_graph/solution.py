# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# The triplet computation derives from KACoBench's MatterGen adaptation:
# TripletInteraction and EfficientInteractionBilinear in
# mattergen/common/gemnet/layers/{interaction_block,efficient,base_layers}.py,
# revision 842ffe735f7d06cec89d56aa23d9f001e1124b30 (FAIR-Chem origin).
# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Microsoft Corporation.
# Modified for KACoBench: functional inputs, inlined projections, activation,
# bilinear interaction and checkpoint scaling, plus per-tensor INT8 quantization.
# MIT for the adapted portion: see THIRD_PARTY_LICENSES/MatterGen.txt
# and THIRD_PARTY_NOTICES.md.

"""INT8 quality-reference implementation for triplet_basis_conditioned_edge_interaction.

Per-tensor symmetric INT8 quantization at the operation boundary, then float32 math.
Quantizes each floating-point input tensor once with one scalar scale per tensor,
dequantizes, and runs the native operation in float32. Integer indices and scalar
Python floats are not quantized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize-then-dequantize.

    - Requires finite inputs.
    - scale = amax / 127 if nonzero, else 1.0.
    - Round-to-nearest ties-to-even (torch.round), clamp to [-127, 127].
    - -128 encoding is unused.
    """
    if not t.is_floating_point():
        return t
    work = t.detach().to(dtype=torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("INT8 quantization requires finite inputs")
    amax = work.abs().amax()
    if amax > 0:
        scale = amax / 127.0
    else:
        scale = torch.tensor(1.0, dtype=torch.float32, device=work.device)
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_triplet_basis_conditioned_edge_interaction"

    def __init__(self, case_context):
        # Nothing to preprocess; quantization happens once per run() call at the boundary.
        return None

    def forward(self, case_input):
        ci = case_input

        # Quantize every floating-point tensor operand at the public boundary.
        # Integer index tensors and Python float scalars pass through unchanged.
        edge_messages = _quantize_dequantize(ci["edge_messages"])
        radial_basis = _quantize_dequantize(ci["radial_basis"])
        circular_rbf = _quantize_dequantize(ci["circular_rbf"])
        circular_sph = _quantize_dequantize(ci["circular_sph"])
        dense_ba_weight = _quantize_dequantize(ci["dense_ba_weight"])
        radial_projection_weight = _quantize_dequantize(ci["radial_projection_weight"])
        down_projection_weight = _quantize_dequantize(ci["down_projection_weight"])
        bilinear_weight = _quantize_dequantize(ci["bilinear_weight"])
        up_ca_weight = _quantize_dequantize(ci["up_ca_weight"])
        up_ac_weight = _quantize_dequantize(ci["up_ac_weight"])
        radial_scale_factor = _quantize_dequantize(ci["radial_scale_factor"])
        circular_scale_factor = _quantize_dequantize(ci["circular_scale_factor"])

        # Integer indices (not quantized).
        symmetric_swap_index = ci["symmetric_swap_index"].long()
        triplet_input_edge = ci["triplet_input_edge"].long()
        triplet_output_edge = ci["triplet_output_edge"].long()
        triplet_ragged_index = ci["triplet_ragged_index"].long()

        # Python float scalars (not tensors).
        scaled_silu = float(ci["scaled_silu_factor"])
        merge_scale = float(ci["merge_scale_factor"])

        # --- Native TripletInteraction boundary in float32 ---

        def activated_linear(x, weight):
            return F.silu(F.linear(x, weight)) * scaled_silu

        messages = edge_messages
        x_ba = activated_linear(messages, dense_ba_weight)
        radial = F.linear(radial_basis, radial_projection_weight)
        x_ba = x_ba * radial * radial_scale_factor
        x_ba = activated_linear(x_ba, down_projection_weight)

        triplet_messages = x_ba[triplet_input_edge]

        edge_count = circular_rbf.shape[0]
        max_neighbors = circular_sph.shape[-1]
        dense_messages = triplet_messages.new_zeros(
            edge_count, max_neighbors, triplet_messages.shape[-1]
        )
        dense_messages[triplet_output_edge, triplet_ragged_index] = triplet_messages
        summed = torch.matmul(circular_sph, dense_messages)
        radial_summed = torch.matmul(circular_rbf, summed)

        interaction = torch.matmul(radial_summed.permute(2, 0, 1), bilinear_weight).sum(
            dim=0
        )
        interaction = interaction * circular_scale_factor

        ca = activated_linear(interaction, up_ca_weight)
        ac = activated_linear(interaction, up_ac_weight)

        out = (ca + ac[symmetric_swap_index]) * merge_scale
        return out


SOLUTION = Solution
