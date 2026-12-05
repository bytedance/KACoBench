# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Radius-graph, triplet and periodic-topology helpers adapted from MatterGen,
# revision 842ffe735f7d06cec89d56aa23d9f001e1124b30:
# mattergen/common/utils/ocp_graph_utils.py and mattergen/common/gemnet/gemnet.py
# (OCP/FAIR-Chem origin).
# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Microsoft Corporation.
# Modified for KACoBench: Torch-only topology without torch-scatter/SparseTensor
# and per-tensor INT8 quantization of the floating-point geometry inputs.
# MIT for the adapted portions: see THIRD_PARTY_LICENSES/MatterGen.txt
# and THIRD_PARTY_NOTICES.md.

"""INT8 quality-reference implementation for periodic_neighbor_triplet_topology_construction.

Per the INT8 recipe we quantize floating-point operands at the public boundary.
Discrete control (edge enumeration, neighbor selection, symmetry reorder,
triplet construction — anything that determines shapes / indices / routing)
stays in unquantized FP32 so the output tree shape and integer topology exactly
match the contract. The numerical outputs — per-edge distances and direction
unit vectors — are computed from per-tensor symmetric INT8-quantized
(dequantized) cart_coords and lattice.
"""

from __future__ import annotations

from typing import Any

import torch


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization
# ---------------------------------------------------------------------------


def _round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest with ties-to-even (torch.round uses ties-to-even)."""
    return torch.round(x)


def _quantize_tensor(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize; return the dequantized fp32 tensor.

    - All inputs must be finite.
    - amax = max(abs(t)); scale = amax/127 if nonzero else 1.0.
    - q = clamp(round(t/scale), -127, 127) cast to int8 (-128 unused).
    - dequantized = q.float() * scale.
    """
    assert torch.isfinite(t).all(), "quantize input must be finite"
    amax = float(t.detach().abs().max().item())
    scale = 1.0 if amax == 0.0 else amax / 127.0
    q = _round_ties_to_even(t / scale)
    q = q.clamp(-127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Periodic radius-graph / topology building (discrete control, unquantized)
# ---------------------------------------------------------------------------


def _radius_graph_pbc(
    cart_coords: torch.Tensor,
    lattice: torch.Tensor,
    num_atoms: torch.Tensor,
    *,
    radius: float,
    max_neighbors: int,
    max_cell_images_per_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if cart_coords.ndim != 2 or cart_coords.shape[1] != 3:
        raise ValueError("cart_coords must have shape [N,3]")
    if lattice.ndim != 3 or lattice.shape[1:] != (3, 3):
        raise ValueError("lattice must have shape [B,3,3]")
    if num_atoms.ndim != 1 or len(num_atoms) != len(lattice):
        raise ValueError("num_atoms must have shape [B]")

    device = cart_coords.device
    counts_squared = num_atoms.square().long()
    index_offset = num_atoms.cumsum(0) - num_atoms
    index_offset_expand = torch.repeat_interleave(index_offset, counts_squared)
    counts_expand = torch.repeat_interleave(num_atoms, counts_squared)
    pair_count = int(counts_squared.sum())
    squared_offset = counts_squared.cumsum(0) - counts_squared
    squared_offset = torch.repeat_interleave(squared_offset, counts_squared)
    pair_rank = torch.arange(pair_count, device=device) - squared_offset
    index1 = (
        torch.div(pair_rank, counts_expand, rounding_mode="floor") + index_offset_expand
    )
    index2 = pair_rank.remainder(counts_expand) + index_offset_expand
    pos1 = cart_coords[index1]
    pos2 = cart_coords[index2]

    cross_a2a3 = torch.cross(lattice[:, 1], lattice[:, 2], dim=-1)
    volume = torch.sum(lattice[:, 0] * cross_a2a3, dim=-1, keepdim=True)
    cross_a3a1 = torch.cross(lattice[:, 2], lattice[:, 0], dim=-1)
    cross_a1a2 = torch.cross(lattice[:, 0], lattice[:, 1], dim=-1)
    repetitions = [
        min(
            int(
                torch.ceil(
                    radius * torch.linalg.vector_norm(cross / volume, dim=-1)
                ).max()
            ),
            max_cell_images_per_dim,
        )
        for cross in (cross_a2a3, cross_a3a1, cross_a1a2)
    ]
    cells = [
        torch.arange(-repeat, repeat + 1, device=device, dtype=torch.long)
        for repeat in repetitions
    ]
    cell_offsets = torch.cartesian_prod(*cells)
    cell_count = len(cell_offsets)
    offsets_per_pair = cell_offsets.view(1, cell_count, 3).repeat(len(index2), 1, 1)
    cell_offsets_t = cell_offsets.T
    batched_offsets = cell_offsets_t.view(1, 3, cell_count).expand(len(lattice), -1, -1)
    cart_offsets = torch.bmm(
        lattice.transpose(1, 2), batched_offsets.to(dtype=lattice.dtype)
    )
    cart_offsets = torch.repeat_interleave(cart_offsets, counts_squared, dim=0)
    pos1 = pos1.view(-1, 3, 1).expand(-1, -1, cell_count)
    pos2 = pos2.view(-1, 3, 1).expand(-1, -1, cell_count) + cart_offsets
    index1 = index1.view(-1, 1).repeat(1, cell_count).reshape(-1)
    index2 = index2.view(-1, 1).repeat(1, cell_count).reshape(-1)
    distance2 = (pos1 - pos2).square().sum(dim=1).reshape(-1)
    keep = (distance2 <= radius * radius) & (distance2 > 0.0001)
    index1 = index1[keep]
    index2 = index2[keep]
    offsets_per_pair = offsets_per_pair.reshape(-1, 3)[keep]
    distance2 = distance2[keep]

    selected = torch.zeros(len(index1), dtype=torch.bool, device=device)
    per_atom = torch.bincount(index1, minlength=int(num_atoms.sum()))
    for atom in range(len(per_atom)):
        positions = torch.where(index1 == atom)[0]
        if len(positions) <= max_neighbors:
            selected[positions] = True
        else:
            nearest = torch.topk(
                distance2[positions], k=max_neighbors, largest=False, sorted=True
            ).indices
            selected[positions[nearest]] = True
    index1 = index1[selected]
    index2 = index2[selected]
    offsets_per_pair = offsets_per_pair[selected]

    per_atom = torch.bincount(index1, minlength=int(num_atoms.sum())).clamp(
        max=max_neighbors
    )
    ptr = torch.cat([num_atoms.new_zeros(1), num_atoms.cumsum(0)])
    neighbors = torch.stack(
        [per_atom[int(ptr[i]) : int(ptr[i + 1])].sum() for i in range(len(num_atoms))]
    ).to(dtype=torch.long)
    return torch.stack((index2, index1)), offsets_per_pair, neighbors


def _mattergen_triplets(edge_index: torch.Tensor) -> tuple[torch.Tensor, ...]:
    source, target = edge_index
    edge_count = edge_index.shape[1]
    if edge_count == 0:
        empty = edge_index.new_empty((0,))
        return empty, empty.clone(), empty.clone()

    atom_count = int(torch.maximum(source.max(), target.max())) + 1
    key = target * atom_count + source
    sorted_edges = torch.argsort(key, stable=True)
    target_counts = torch.bincount(target, minlength=atom_count)
    target_offsets = target_counts.cumsum(0) - target_counts
    counts_per_output = target_counts[target]

    def ragged_range(counts: torch.Tensor) -> torch.Tensor:
        total = int(counts.sum())
        offsets = counts.cumsum(0) - counts
        return torch.arange(total, device=counts.device) - torch.repeat_interleave(
            offsets, counts
        )

    output_full = torch.repeat_interleave(
        torch.arange(edge_count, device=edge_index.device), counts_per_output
    )
    candidate_rank = ragged_range(counts_per_output)
    candidate_position = target_offsets[target[output_full]] + candidate_rank
    input_full = sorted_edges[candidate_position]
    keep = input_full != output_full
    id3_ba = input_full[keep]
    id3_ca = output_full[keep]
    id3_ragged = ragged_range((counts_per_output - 1).clamp_min(0))
    return id3_ba.long(), id3_ca.long(), id3_ragged.long()


def _build_topology_indices(
    cart: torch.Tensor,
    lattice: torch.Tensor,
    num_atoms: torch.Tensor,
    *,
    radius: float,
    max_neighbors: int,
    max_cell_images_per_dim: int,
) -> tuple[torch.Tensor, ...]:
    """Construct the discrete/integer topology (edge_index, neighbors,
    cell_offsets, id_swap, triplet indices) using unquantized FP32 so the
    output tree shape and discrete structure match the reference contract.
    Returns (edge_index, cell_offsets, neighbors, id_swap, id3_ba, id3_ca, id3_ragged).
    """
    edge_index, cell_offsets, neighbors = _radius_graph_pbc(
        cart,
        lattice,
        num_atoms,
        radius=radius,
        max_neighbors=max_neighbors,
        max_cell_images_per_dim=max_cell_images_per_dim,
    )
    source, target = edge_index

    # Direct-edge mask (for symmetrization) uses integer cell_offsets
    earlier = (
        (cell_offsets[:, 0] < 0)
        | ((cell_offsets[:, 0] == 0) & (cell_offsets[:, 1] < 0))
        | (
            (cell_offsets[:, 0] == 0)
            & (cell_offsets[:, 1] == 0)
            & (cell_offsets[:, 2] < 0)
        )
    )
    direct_mask = (source < target) | ((source == target) & earlier)
    direct_edges = edge_index[:, direct_mask]
    direct_offsets = cell_offsets[direct_mask]
    direct_counts = []
    offset = 0
    for count in neighbors.tolist():
        direct_counts.append(int(direct_mask[offset : offset + count].sum()))
        offset += count
    direct_total = direct_edges.shape[1]
    edge_cat = torch.cat([direct_edges, direct_edges.flip(0)], dim=1)
    reorder = []
    prefix = 0
    for count in direct_counts:
        reorder.extend(range(prefix, prefix + count))
        reorder.extend(range(direct_total + prefix, direct_total + prefix + count))
        prefix += count
    reorder_index = torch.tensor(reorder, dtype=torch.long, device=cart.device)
    edge_index = edge_cat[:, reorder_index]
    cell_offsets = torch.cat([direct_offsets, -direct_offsets], dim=0)[reorder_index]
    neighbors = torch.tensor(
        [2 * count for count in direct_counts], dtype=torch.long, device=cart.device
    )

    id_swap_parts = []
    prefix = 0
    for count in neighbors.tolist():
        half = count // 2
        id_swap_parts.append(
            torch.arange(prefix + half, prefix + count, device=cart.device)
        )
        id_swap_parts.append(torch.arange(prefix, prefix + half, device=cart.device))
        prefix += count
    id_swap = torch.cat(id_swap_parts).long()
    id3_ba, id3_ca, id3_ragged = _mattergen_triplets(edge_index)
    return edge_index, cell_offsets, neighbors, id_swap, id3_ba, id3_ca, id3_ragged


def _compute_geometry(
    cart: torch.Tensor,
    lattice: torch.Tensor,
    edge_index: torch.Tensor,
    cell_offsets: torch.Tensor,
    neighbors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-edge distances and direction vectors from (possibly
    dequantized) float32 cart_coords / lattice."""
    source, target = edge_index
    lattice_edges = torch.repeat_interleave(lattice, neighbors, dim=0)
    offsets = torch.einsum(
        "bi,bij->bj", cell_offsets.to(dtype=cart.dtype), lattice_edges
    )
    vectors = cart[source] - cart[target] + offsets
    distances = torch.linalg.vector_norm(vectors, dim=-1)
    directions = -vectors / distances[:, None]
    return distances.to(torch.float32), directions.to(torch.float32)


# ---------------------------------------------------------------------------
# KacoSolution
# ---------------------------------------------------------------------------


class PeriodicCrystalGraphInt8Solution:
    solution_id = "periodic_crystal_graph_int8"

    def __init__(self, case_context: dict[str, Any]) -> None:
        return None

    def forward(self, case_input: dict[str, Any]) -> torch.Tensor:
        cart_fp = case_input["cart_coords"].to(torch.float32)
        lattice_fp = case_input["lattice"].to(torch.float32)
        num_atoms = case_input["num_atoms"].long()
        radius = float(case_input["cutoff"])
        max_neighbors = int(case_input["max_neighbors"])
        max_cell_images_per_dim = int(case_input["max_cell_images_per_dim"])
        device = cart_fp.device

        # ---- Discrete control: build topology from unquantized FP32 so the
        # output tree shape and integer indices match the contract exactly.
        (edge_index, cell_offsets, neighbors, id_swap, id3_ba, id3_ca, id3_ragged) = (
            _build_topology_indices(
                cart_fp,
                lattice_fp,
                num_atoms,
                radius=radius,
                max_neighbors=max_neighbors,
                max_cell_images_per_dim=max_cell_images_per_dim,
            )
        )

        # ---- Numerical path: quantize the FP operands at the public boundary
        # and compute distances / directions from their dequantized values.
        cart_q = _quantize_tensor(cart_fp)
        lattice_q = _quantize_tensor(lattice_fp)
        distances, directions = _compute_geometry(
            cart_q.to(device),
            lattice_q.to(device),
            edge_index,
            cell_offsets,
            neighbors,
        )

        # ---- Serialize all nine components into the flat FP32 scoring carrier.
        outputs = (
            edge_index.long(),
            neighbors,
            distances,
            directions,
            id_swap,
            id3_ba,
            id3_ca,
            id3_ragged,
            cell_offsets,
        )
        return torch.cat([value.reshape(-1).to(torch.float32) for value in outputs])


SOLUTION = PeriodicCrystalGraphInt8Solution
