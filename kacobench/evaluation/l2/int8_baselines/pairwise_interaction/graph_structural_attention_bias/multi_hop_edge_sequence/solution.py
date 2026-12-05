# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# The structural-bias computation derives from KACoBench's Graphormer adaptation:
# GraphAttnBias.forward in graphormer/modules/graphormer_layers.py,
# revision b8ef0317f45714ab41d6089b5f8d7fc48ed45242.
# Copyright (c) Microsoft Corporation.
# Copyright (c) Facebook, Inc. and its affiliates.
# Modified for KACoBench: functional single-graph inputs, einsum transforms,
# explicit valid-hop masking and per-tensor INT8 quantization.
# MIT for the adapted portion: see THIRD_PARTY_LICENSES/Graphormer.txt
# and THIRD_PARTY_NOTICES.md.

"""Readable per-tensor symmetric INT8 reference for graph_structural_attention_bias / multi_hop_edge_sequence.

Quantizes each floating-point operand once at the operation boundary with one
scale per tensor, runs the reference math on dequantized FP32 values, and returns
the per-head additive bias tensor in FP32.
"""

from __future__ import annotations

import torch


# ---------------------------------------------------------------------------
# INT8 helpers: per-tensor symmetric quantization, round-ties-to-even
# ---------------------------------------------------------------------------

_QMIN = -127
_QMAX = 127


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize then dequantize.

    - Requires finite inputs.
    - scale = amax / 127 (or 1.0 for an all-zero tensor).
    - Round ties to even; clamp to [-127, 127]; -128 is unused.
    - Returns a float32 tensor with the same shape as ``t``.
    """
    if not torch.isfinite(t).all():
        raise ValueError("quantize_dequantize: input contains non-finite values")
    t_f32 = t.to(torch.float32).contiguous()
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = float(amax.item()) / 127.0
    # round-ties-to-even via torch.round (which uses banker's rounding)
    q = torch.round(t_f32 / scale)
    q = q.clamp_(_QMIN, _QMAX).to(torch.int8)
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context) -> None:
        # No persistent state is needed; build is provided for contract completeness.
        return None

    def forward(self, case_input) -> torch.Tensor:
        # ---- Discrete / integer inputs: never quantized ----
        shortest_path = case_input["shortest_path"].long()
        edge_input = case_input["edge_input"].long()
        heads = int(case_input["heads"])

        # ---- FP operands: quantize once at the boundary ----
        distance_table_q = _quantize_dequantize(case_input["distance_table"])
        edge_table_q = _quantize_dequantize(case_input["edge_table"])
        edge_distance_transform_q = _quantize_dequantize(
            case_input["edge_distance_transform"]
        )
        graph_token_bias_q = _quantize_dequantize(case_input["graph_token_bias"])

        # ---- Reference computation on dequantized (FP32) values ----
        # edge_table[edge_input] -> [N, N, H, F], mean over feature dim -> [N, N, H, H_out?]
        # edge_input shape: [N, N, hop, 3] (int64 indices).
        # edge_table shape: [E, heads].
        # embedded[b, i, j, h, f] = edge_table[edge_input[b,i,j,h,f]]; mean over feature -> [N,N,hop,heads]
        embedded = edge_table_q[edge_input].mean(dim=-2)  # [N, N, hop, heads]
        # Hop-specific linear transform: [N,N,hop,m] x [hop,m,k] -> [N,N,hop,k]
        transformed = torch.einsum(
            "ijmh,mhk->ijmk", embedded, edge_distance_transform_q
        )

        distance = shortest_path
        # Number of hops = (spatial_pos - 1) when spatial_pos > 1 (adjacent has 1 hop);
        # for self-loops (spatial_pos == 1) hop_count stays at 1 — edge_input for self is
        # all zeros so edge_table[0] = zeros and the mean over the first hop is zero,
        # matching the reference exactly.
        hop_count = torch.where(distance > 1, distance - 1, distance)
        hop_count = hop_count.clamp(0, edge_input.shape[-2])

        arange_h = torch.arange(edge_input.shape[-2], device=edge_input.device)
        valid_hops = arange_h.view(1, 1, -1) < hop_count.unsqueeze(-1)  # [N, N, hop]

        # Mean-pool transformed edge embeddings over valid hops.
        edge_bias = (transformed * valid_hops.unsqueeze(-1).to(transformed.dtype)).sum(
            dim=-2
        )
        edge_bias = edge_bias / hop_count.clamp_min(1).unsqueeze(-1).to(edge_bias.dtype)

        # Distance-table lookup: distance_table is [heads, D], distance is [N,N] (1-based).
        node_bias = distance_table_q[:, distance] + edge_bias.permute(
            2, 0, 1
        )  # [heads, N, N]

        # Add the virtual graph token row/column.
        heads_n, nodes, _ = node_bias.shape
        bias = torch.zeros(
            heads_n, nodes + 1, nodes + 1, device=node_bias.device, dtype=torch.float32
        )
        bias[:, 1:, 1:] = node_bias
        bias[:, 0, :] = graph_token_bias_q[:, None]
        bias[:, 1:, 0] = graph_token_bias_q[:, None]

        return bias


SOLUTION = Solution
