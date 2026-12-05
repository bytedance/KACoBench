# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Contains MatterGen/OCP/GemNet topology/message-passing and InternImage DCNv3 adaptations.
# Attribution is scoped to the named helpers/branch below; see THIRD_PARTY_NOTICES.md.

"""Frozen L2 references for neighborhood, fusion, and composite contracts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


_CONTRACT_ENCODER_SEPARATE = {
    "postnorm_gelu_encoder_layer_separate_qkv_all_bias",
    "prenorm_gelu_encoder_layer_separate_qkv_all_bias",
    "prenorm_gelu_encoder_layer_separate_qkv_key_bias_free",
}
_CONTRACT_ENCODER_FUSED = {
    "prenorm_gelu_encoder_layer_fused_qkv_bias_aware",
    "prenorm_gelu_encoder_layer_fused_qkv_bias_free",
}
_CONTRACT_ENCODER_OPS = _CONTRACT_ENCODER_SEPARATE | _CONTRACT_ENCODER_FUSED


def _rms_norm(x, weight, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()


def _inference_batch_norm_2d(
    x: torch.Tensor, ci: dict[str, Any], prefix: str
) -> torch.Tensor:
    """Apply an explicit frozen inference BatchNorm owned by one convolution."""
    return F.batch_norm(
        x,
        ci[f"{prefix}_bn_mean"].float(),
        ci[f"{prefix}_bn_var"].float(),
        ci[f"{prefix}_bn_weight"].float(),
        ci[f"{prefix}_bn_bias"].float(),
        training=False,
        eps=float(ci["bn_eps"]),
    )


def _conv_bn_silu(
    x: torch.Tensor,
    ci: dict[str, Any],
    prefix: str,
    *,
    padding: int = 0,
) -> torch.Tensor:
    weight_key = f"{prefix}_weight" if f"{prefix}_weight" in ci else prefix
    hidden = F.conv2d(x, ci[weight_key].float(), padding=padding)
    return F.silu(_inference_batch_norm_2d(hidden, ci, prefix))


def _indexed_conv_bn_silu(
    x: torch.Tensor,
    ci: dict[str, Any],
    prefix: str,
    index: int,
    *,
    padding: int = 0,
) -> torch.Tensor:
    """Apply one independently parameterized Conv-BN-SiLU in a repeated CSP stage."""
    hidden = F.conv2d(x, ci[prefix][index].float(), padding=padding)
    hidden = F.batch_norm(
        hidden,
        ci[f"{prefix}_bn_mean"][index].float(),
        ci[f"{prefix}_bn_var"][index].float(),
        ci[f"{prefix}_bn_weight"][index].float(),
        ci[f"{prefix}_bn_bias"][index].float(),
        training=False,
        eps=float(ci["bn_eps"]),
    )
    return F.silu(hidden)


# The radius-graph, triplet and periodic-topology helpers through
# mattergen_periodic_neighbor_triplet_topology are adapted from MatterGen:
# mattergen/common/utils/ocp_graph_utils.py and mattergen/common/gemnet/gemnet.py,
# revision 842ffe735f7d06cec89d56aa23d9f001e1124b30 (OCP/FAIR-Chem origin).
# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Microsoft Corporation.
# Modified for KACoBench: Torch-only topology without torch-scatter/SparseTensor,
# explicit input validation and a flattened L2 output contract.
# MIT: see THIRD_PARTY_LICENSES/MatterGen.txt and THIRD_PARTY_NOTICES.md.
def _mattergen_radius_graph_pbc(
    cart_coords: torch.Tensor,
    lattice: torch.Tensor,
    num_atoms: torch.Tensor,
    *,
    radius: float,
    max_neighbors: int,
    max_cell_images_per_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MatterGen v1.0.3 radius graph without its torch-scatter dependency.

    This follows ``mattergen.common.utils.data_utils.radius_graph_pbc`` and the
    pinned OCP helper it calls.  The small explicit per-target selection below
    is equivalent to the source's segmented top-k while keeping this L2 oracle
    self-contained.
    """

    if cart_coords.ndim != 2 or cart_coords.shape[1] != 3:
        raise ValueError("MatterGen cart_coords must have shape [N,3]")
    if lattice.ndim != 3 or lattice.shape[1:] != (3, 3):
        raise ValueError("MatterGen lattice must have shape [B,3,3]")
    if num_atoms.ndim != 1 or len(num_atoms) != len(lattice):
        raise ValueError("MatterGen num_atoms must have shape [B]")
    if int(num_atoms.sum()) != len(cart_coords) or bool((num_atoms <= 0).any()):
        raise ValueError("MatterGen batched crystal geometry differs")
    if radius <= 0 or max_neighbors <= 0 or max_cell_images_per_dim <= 0:
        raise ValueError("MatterGen graph geometry scalars must be positive")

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
    # The official topology enumerates periodic image offsets as integer
    # lattice coordinates, then explicitly converts them for Cartesian
    # geometry. Keep that conversion inside the timed mechanism boundary.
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

    # The source keeps the closest ``max_neighbors`` entries for every target
    # atom, then preserves their original enumeration order.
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
    """Reproduce GemNet's target-grouped triplet topology."""

    source, target = edge_index
    edge_count = edge_index.shape[1]
    if edge_count == 0:
        empty = edge_index.new_empty((0,))
        return empty, empty.clone(), empty.clone()

    atom_count = int(torch.maximum(source.max(), target.max())) + 1
    # SparseTensor(row=target, col=source, value=edge_rank) orders each row by
    # source atom and keeps periodic duplicates in stable input-edge order.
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


def mattergen_periodic_neighbor_triplet_topology_components(
    ci: dict[str, Any],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, ...]:
    """Return the nine frozen MatterGen interaction-graph components.

    Periodic image offsets remain INT64 until they enter floating-point lattice
    geometry, matching the official source dependency rather than pre-casting
    them during enumeration.
    """

    cart = ci["cart_coords"].to(dtype)
    lattice = ci["lattice"].to(dtype)
    num_atoms = ci["num_atoms"].long()
    edge_index, cell_offsets, neighbors = _mattergen_radius_graph_pbc(
        cart,
        lattice,
        num_atoms,
        radius=float(ci["cutoff"]),
        max_neighbors=int(ci["max_neighbors"]),
        max_cell_images_per_dim=int(ci["max_cell_images_per_dim"]),
    )
    source, target = edge_index
    lattice_edges = torch.repeat_interleave(lattice, neighbors, dim=0)
    offsets = torch.einsum("bi,bij->bj", cell_offsets.to(dtype=dtype), lattice_edges)
    vectors = cart[source] - cart[target] + offsets
    distances = torch.linalg.vector_norm(vectors, dim=-1)
    directions = -vectors / distances[:, None]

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
    direct_distances = distances[direct_mask]
    direct_directions = directions[direct_mask]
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
    distances = torch.cat([direct_distances, direct_distances], dim=0)[reorder_index]
    directions = torch.cat([direct_directions, -direct_directions], dim=0)[
        reorder_index
    ]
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
    return (
        edge_index.long(),
        neighbors,
        distances.to(dtype),
        directions.to(dtype),
        id_swap,
        id3_ba,
        id3_ca,
        id3_ragged,
        cell_offsets,
    )


def mattergen_periodic_neighbor_triplet_topology(
    ci: dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact frozen MatterGen ``generate_interaction_graph`` scoring boundary.

    The generic L1/L2 scorer has a single-tensor output ABI. Preserve every
    official output in canonical return order and explicitly serialize integer
    topology components into the FP32 scoring carrier.
    """

    outputs = mattergen_periodic_neighbor_triplet_topology_components(ci, dtype)
    return torch.cat([value.reshape(-1).to(dtype) for value in outputs])


# This function adapts the pre-MLP aggregation in MatterGen AtomUpdateBlock.forward:
# mattergen/common/gemnet/layers/atom_update_block.py,
# revision 842ffe735f7d06cec89d56aa23d9f001e1124b30 (FAIR-Chem origin).
# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Microsoft Corporation.
# Modified for KACoBench: functional inputs and deterministic segmented summation
# in place of torch-scatter; the subsequent AtomUpdate MLP is outside this boundary.
# MIT for the adapted portion: see THIRD_PARTY_LICENSES/MatterGen.txt
# and THIRD_PARTY_NOTICES.md.
def mattergen_radial_edge_modulated_neighbor_sum(
    ci: dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    radial = F.linear(
        ci["radial_features"].to(dtype), ci["radial_projection_weight"].to(dtype)
    )
    messages = ci["edge_messages"].to(dtype) * radial
    nodes = int(ci["num_nodes"].item())
    target = ci["target_index"].long()
    order = torch.argsort(target, stable=True)
    sorted_messages = messages[order]
    counts = torch.bincount(target, minlength=nodes)
    cumulative = torch.cat(
        [messages.new_zeros((1, messages.shape[-1])), sorted_messages.cumsum(dim=0)],
        dim=0,
    )
    ends = counts.cumsum(0)
    starts = ends - counts
    output = cumulative[ends] - cumulative[starts]
    return output * ci["sum_scale_factor"].to(dtype)


# This function adapts MatterGen TripletInteraction and EfficientInteractionBilinear:
# mattergen/common/gemnet/layers/{interaction_block,efficient,base_layers}.py,
# revision 842ffe735f7d06cec89d56aa23d9f001e1124b30 (FAIR-Chem origin).
# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Microsoft Corporation.
# Modified for KACoBench: functional inputs with inlined projections, activation,
# bilinear interaction and checkpoint scaling.
# MIT for the adapted portion: see THIRD_PARTY_LICENSES/MatterGen.txt
# and THIRD_PARTY_NOTICES.md.
def mattergen_triplet_basis_conditioned_edge_interaction(
    ci: dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    scaled_silu = float(ci["scaled_silu_factor"])
    merge_scale = float(ci["merge_scale_factor"])

    def activated_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.silu(F.linear(x, weight.to(dtype))) * scaled_silu

    messages = ci["edge_messages"].to(dtype)
    x_ba = activated_linear(messages, ci["dense_ba_weight"])
    radial = F.linear(
        ci["radial_basis"].to(dtype), ci["radial_projection_weight"].to(dtype)
    )
    x_ba = x_ba * radial * ci["radial_scale_factor"].to(dtype)
    x_ba = activated_linear(x_ba, ci["down_projection_weight"])
    triplet_messages = x_ba[ci["triplet_input_edge"].long()]

    circular_rbf = ci["circular_rbf"].to(dtype)
    circular_sph = ci["circular_sph"].to(dtype)
    triplet_output = ci["triplet_output_edge"].long()
    ragged = ci["triplet_ragged_index"].long()
    edge_count = circular_rbf.shape[0]
    max_neighbors = circular_sph.shape[-1]
    dense_messages = triplet_messages.new_zeros(
        edge_count, max_neighbors, triplet_messages.shape[-1]
    )
    dense_messages[triplet_output, ragged] = triplet_messages
    summed = torch.matmul(circular_sph, dense_messages)
    radial_summed = torch.matmul(circular_rbf, summed)
    bilinear_weight = ci["bilinear_weight"].to(dtype)
    interaction = torch.matmul(radial_summed.permute(2, 0, 1), bilinear_weight).sum(
        dim=0
    )
    interaction = interaction * ci["circular_scale_factor"].to(dtype)
    ca = activated_linear(interaction, ci["up_ca_weight"])
    ac = activated_linear(interaction, ci["up_ac_weight"])
    return (ca + ac[ci["symmetric_swap_index"].long()]) * merge_scale


def _diffusion_resnet_output(
    x: torch.Tensor,
    condition: torch.Tensor,
    ci: dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Execute the source-faithful SD-v1 ResnetBlock2D inference boundary."""
    x = x.to(dtype=dtype)
    condition = condition.to(dtype=dtype)
    groups = int(ci["groups"])
    eps = float(ci["norm_eps"])
    if groups <= 0 or x.shape[1] % groups:
        raise ValueError(
            "diffusion input channels must be divisible by GroupNorm groups"
        )
    h = F.group_norm(
        x,
        groups,
        ci["norm1_weight"].to(dtype),
        ci["norm1_bias"].to(dtype),
        eps,
    )
    h = F.conv2d(
        F.silu(h),
        ci["conv1_weight"].to(dtype),
        ci["conv1_bias"].to(dtype),
        padding=1,
    )
    if h.shape[1] % groups:
        raise ValueError(
            "diffusion output channels must be divisible by GroupNorm groups"
        )
    condition_update = F.linear(
        F.silu(condition),
        ci["condition_weight"].to(dtype),
        ci["condition_bias"].to(dtype),
    )
    if condition_update.shape != (x.shape[0], h.shape[1]):
        raise ValueError("diffusion timestep condition projection geometry differs")
    h = h + condition_update[:, :, None, None]
    h = F.group_norm(
        h,
        groups,
        ci["norm2_weight"].to(dtype),
        ci["norm2_bias"].to(dtype),
        eps,
    )
    # Dropout is an identity in the frozen inference phase.
    h = F.conv2d(
        F.silu(h),
        ci["conv2_weight"].to(dtype),
        ci["conv2_bias"].to(dtype),
        padding=1,
    )
    skip_policy = ci["skip_policy"]
    if skip_policy == "identity":
        if x.shape[1] != h.shape[1]:
            raise ValueError("identity diffusion skip requires matching channels")
        if ci["skip_weight"].numel() or ci["skip_bias"].numel():
            raise ValueError(
                "identity diffusion skip must not carry projection parameters"
            )
        residual = x
    elif skip_policy == "conv1x1":
        residual = F.conv2d(
            x,
            ci["skip_weight"].to(dtype),
            ci["skip_bias"].to(dtype),
        )
    else:
        raise ValueError("unsupported diffusion skip policy")
    scale = float(ci["output_scale_factor"])
    if not scale > 0:
        raise ValueError("diffusion output scale factor must be positive")
    return ((residual + h) / scale).to(dtype)


def structural_output(
    meta: dict, ci: dict[str, Any], dtype: torch.dtype
) -> torch.Tensor:
    op = str(ci.get("operation") or meta.get("operation"))
    if op == "gelu_feed_forward_with_layernorm":
        hidden = F.gelu(
            F.linear(ci["x"].float(), ci["in_weight"].float(), ci["in_bias"].float())
        )
        hidden = F.layer_norm(
            hidden,
            (hidden.shape[-1],),
            ci["inner_norm_weight"].float(),
            ci["inner_norm_bias"].float(),
            float(ci["norm_eps"]),
        )
        return F.linear(hidden, ci["out_weight"].float(), ci["out_bias"].float()).to(
            dtype
        )
    if op in {"split_transform_merge_block", "upsample_concat_fusion"}:
        lateral = ci["lateral"].float()
        if op == "upsample_concat_fusion":
            upper = _conv_bn_silu(ci["upper"].float(), ci, "upper_projection")
            upper = F.interpolate(upper, size=lateral.shape[-2:], mode="nearest")
            # YOLOPAFPN concatenates the upsampled top-down feature first and
            # the same-resolution backbone lateral second.
            lateral = torch.cat([upper, lateral], 1)
        main = _conv_bn_silu(lateral, ci, "main")
        bypass = _conv_bn_silu(lateral, ci, "bypass")
        transformed = main
        for index in range(int(ci["bottleneck_count"])):
            residual = transformed
            transformed = _indexed_conv_bn_silu(transformed, ci, "bottleneck_in", index)
            transformed = _indexed_conv_bn_silu(
                transformed, ci, "bottleneck_out", index, padding=1
            )
            if bool(ci["bottleneck_shortcut"]):
                transformed = transformed + residual
        return _conv_bn_silu(torch.cat([transformed, bypass], 1), ci, "merge").to(dtype)
    if op == "strided_attention_adapter":
        x = ci["x"].float()
        stride = int(ci["stride"])
        kernel = int(ci["kernel_size"])
        eps = float(ci["norm_eps"])
        norms = ci["norm_weights"].float()
        norm_biases = ci["norm_biases"].float()
        input_mask = ci["padding_mask"].bool()
        x = x.masked_fill(~input_mask.unsqueeze(-1), 0.0)
        residual = F.layer_norm(
            x, (x.shape[-1],), norms[0], norm_biases[0], eps
        ).transpose(1, 2)
        pad = stride // 2
        residual = F.glu(
            F.conv1d(
                residual,
                ci["residual_conv"].float(),
                ci["residual_conv_bias"].float(),
                stride=stride,
                padding=pad,
            ),
            dim=1,
        ).transpose(1, 2)
        hidden = F.layer_norm(
            x, (x.shape[-1],), norms[1], norm_biases[1], eps
        ).transpose(1, 2)
        hidden = F.glu(
            F.conv1d(
                hidden,
                ci["attention_conv"].float(),
                ci["attention_conv_bias"].float(),
                stride=stride,
                padding=pad,
            ),
            dim=1,
        ).transpose(1, 2)
        valid_lengths = input_mask.sum(dim=-1)
        output_lengths = (
            torch.div(
                valid_lengths + 2 * pad - (kernel - 1) - 1,
                stride,
                rounding_mode="floor",
            )
            + 1
        )
        output_mask = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(
            0
        ) < output_lengths.unsqueeze(1)
        heads = int(ci["heads"])
        dim = hidden.shape[-1] // heads
        q, k, v = F.linear(
            hidden, ci["qkv_weight"].float(), ci["qkv_bias"].float()
        ).chunk(3, -1)
        q, k, v = [
            t.view(t.shape[0], t.shape[1], heads, dim).transpose(1, 2)
            for t in (q, k, v)
        ]
        scores = torch.matmul(q, k.transpose(-1, -2)) * (dim**-0.5)
        scores = scores.masked_fill(~output_mask[:, None, None, :], float("-inf"))
        attn = (
            torch.matmul(torch.softmax(scores, dim=-1), v)
            .transpose(1, 2)
            .reshape_as(hidden)
        )
        hidden = residual + F.linear(
            attn, ci["attn_out"].float(), ci["attn_out_bias"].float()
        )
        ff = F.layer_norm(hidden, (hidden.shape[-1],), norms[2], norm_biases[2], eps)
        hidden = hidden + F.linear(
            F.relu(F.linear(ff, ci["ff_in"].float(), ci["ff_in_bias"].float())),
            ci["ff_out"].float(),
            ci["ff_out_bias"].float(),
        )
        hidden = hidden.masked_fill(~output_mask.unsqueeze(-1), 0.0)
        # The updated mask is part of the adapter contract, not unscored
        # handoff metadata.  Appending it as one channel makes synchronized
        # length propagation directly observable to the benchmark.
        return torch.cat([hidden, output_mask.unsqueeze(-1).float()], dim=-1).to(dtype)
    if op == "duration_sequence_expansion":
        x = ci["x"].float()
        padding_mask = ci["padding_mask"].bool()
        predictor_x = (
            x.masked_fill(~padding_mask.unsqueeze(-1), 0.0)
            if bool(ci["predictor_uses_padding_mask"])
            else x
        )
        kernel = int(ci["duration_kernel_size"])
        hidden = F.conv1d(
            predictor_x.transpose(1, 2),
            ci["duration_conv1_weight"].float(),
            ci["duration_conv1_bias"].float(),
            padding=kernel // 2,
        ).transpose(1, 2)
        hidden = F.layer_norm(
            F.relu(hidden),
            (hidden.shape[-1],),
            ci["duration_norm1_weight"].float(),
            ci["duration_norm1_bias"].float(),
            float(ci["norm_eps"]),
        )
        if bool(ci["predictor_uses_padding_mask"]):
            hidden = hidden.masked_fill(~padding_mask.unsqueeze(-1), 0.0)
        hidden = F.conv1d(
            hidden.transpose(1, 2),
            ci["duration_conv2_weight"].float(),
            ci["duration_conv2_bias"].float(),
            padding=kernel // 2,
        ).transpose(1, 2)
        hidden = F.layer_norm(
            F.relu(hidden),
            (hidden.shape[-1],),
            ci["duration_norm2_weight"].float(),
            ci["duration_norm2_bias"].float(),
            float(ci["norm_eps"]),
        )
        log_durations = F.linear(
            hidden, ci["duration_weight"].float(), ci["duration_bias"].float()
        ).squeeze(-1)
        raw_durations = torch.expm1(log_durations).round().clamp(min=1).long()
        valid_durations = raw_durations * padding_mask.long()
        output_lengths = valid_durations.sum(dim=-1)
        if ci["padding_policy"] == "masked_zero_duration":
            rows = [
                torch.repeat_interleave(x[index], valid_durations[index], dim=0)
                for index in range(x.shape[0])
            ]
            duration_rows = [
                torch.repeat_interleave(
                    valid_durations[index].float(), valid_durations[index], dim=0
                )
                for index in range(x.shape[0])
            ]
        elif ci["padding_policy"] == "length_cropped_after_expansion":
            rows = []
            duration_rows = []
            for index in range(x.shape[0]):
                expanded = torch.repeat_interleave(
                    x[index], raw_durations[index], dim=0
                )
                expanded_durations = torch.repeat_interleave(
                    raw_durations[index].float(), raw_durations[index], dim=0
                )
                length = int(output_lengths[index])
                rows.append(expanded[:length])
                duration_rows.append(expanded_durations[:length])
        else:
            raise ValueError(
                f"unsupported duration padding policy: {ci['padding_policy']}"
            )
        maximum = max(row.shape[0] for row in rows)
        padded = [F.pad(row, (0, 0, 0, maximum - row.shape[0])) for row in rows]
        padded_durations = [
            F.pad(row, (0, maximum - row.shape[0])) for row in duration_rows
        ]
        output_mask = torch.arange(maximum, device=x.device).unsqueeze(
            0
        ) < output_lengths.unsqueeze(1)
        # The last two channels make the routing decision and resulting length
        # contract observable: repeated source duration, then valid-output mask.
        return torch.cat(
            [
                torch.stack(padded),
                torch.stack(padded_durations).unsqueeze(-1),
                output_mask.float().unsqueeze(-1),
            ],
            dim=-1,
        ).to(dtype)
    if op == "pyramid_pooling_fusion":
        x = ci["x"].float()
        features = [x]
        for index, level in enumerate(ci["levels"]):
            pooled = F.adaptive_avg_pool2d(x, (level, level))
            pooled = F.conv2d(pooled, ci["pool_weights"][index].float())
            pooled = F.batch_norm(
                pooled,
                ci["pool_bn_mean"][index].float(),
                ci["pool_bn_var"][index].float(),
                ci["pool_bn_weight"][index].float(),
                ci["pool_bn_bias"][index].float(),
                training=False,
                eps=float(ci["bn_eps"]),
            )
            pooled = F.relu(pooled)
            features.append(
                F.interpolate(
                    pooled, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
            )
        fused = F.conv2d(torch.cat(features, 1), ci["fusion_weight"].float(), padding=1)
        fused = F.batch_norm(
            fused,
            ci["fusion_bn_mean"].float(),
            ci["fusion_bn_var"].float(),
            ci["fusion_bn_weight"].float(),
            ci["fusion_bn_bias"].float(),
            training=False,
            eps=float(ci["bn_eps"]),
        )
        return F.relu(fused).to(dtype)
    if op == "spatial_2x2_token_downsample_projector":
        height, width = int(ci["height"]), int(ci["width"])
        tokens = ci["tokens"]
        output_dtype = tokens.dtype
        if tokens.device.type == "cpu" and tokens.dtype in {
            torch.float16,
            torch.bfloat16,
        }:
            tokens = tokens.float()
            norm_weight = ci["norm_weight"].float()
            norm_bias = ci["norm_bias"].float()
            in_weight = ci["in_weight"].float()
            in_bias = ci["in_bias"].float()
            out_weight = ci["out_weight"].float()
            out_bias = ci["out_bias"].float()
        else:
            norm_weight = ci["norm_weight"]
            norm_bias = ci["norm_bias"]
            in_weight = ci["in_weight"]
            in_bias = ci["in_bias"]
            out_weight = ci["out_weight"]
            out_bias = ci["out_bias"]
        grid = tokens.view(tokens.shape[0], height, width, -1)
        if height % 2 or width % 2:
            grid = F.pad(
                grid.permute(0, 3, 1, 2), (0, width % 2, 0, height % 2)
            ).permute(0, 2, 3, 1)
        packed = torch.cat(
            [
                grid[:, 0::2, 0::2],
                grid[:, 0::2, 1::2],
                grid[:, 1::2, 0::2],
                grid[:, 1::2, 1::2],
            ],
            -1,
        )
        packed = F.layer_norm(
            packed,
            (packed.shape[-1],),
            norm_weight,
            norm_bias,
            float(ci["norm_eps"]),
        )
        projected = F.linear(
            F.gelu(F.linear(packed, in_weight, in_bias)),
            out_weight,
            out_bias,
        )
        return projected.flatten(1, 2).to(output_dtype)
    if op == "two_stage_stride2_feature_compression":
        # DeepSeek-OCR supplies an FP32 feature map and BF16 checkpoint weights
        # inside CUDA BF16 autocast.  Preserve that phase contract instead of
        # forcing both convolutions to FP32.  CPU parity emulates the autocast
        # input conversion because CUDA autocast is unavailable there.
        x = ci["x"]
        if x.device.type == "cpu" and x.dtype != ci["first_weight"].dtype:
            x = x.to(ci["first_weight"].dtype)
        first = F.conv2d(x, ci["first_weight"], stride=2, padding=1)
        return F.conv2d(first, ci["second_weight"], stride=2, padding=1)
    if op == "weight_standardized_conv_groupnorm_relu":
        raw = ci["raw_weight"].float()
        mean = raw.mean((1, 2, 3), keepdim=True)
        var = raw.var((1, 2, 3), unbiased=False, keepdim=True)
        if str(ci.get("standardize_formula", "std_plus_eps")) != "std_plus_eps":
            raise ValueError(
                "weight-standardized convolution requires the frozen Octo std_plus_eps formula"
            )
        weight = (raw - mean) / (torch.sqrt(var) + float(ci["standardize_eps"]))
        hidden = F.conv2d(
            ci["x"].float(),
            weight,
            ci["conv_bias"].float(),
            stride=int(ci.get("stride", 2)),
            padding=1,
        )
        return F.relu(
            F.group_norm(
                hidden,
                int(ci["groups"]),
                ci["groupnorm_weight"].float(),
                ci["groupnorm_bias"].float(),
                float(ci["norm_eps"]),
            )
        ).to(dtype)
    if op == "projected_deformable_sampling_module":
        # This branch adapts InternImage DCNv3's module and sampling core:
        # segmentation/ops_dcnv3/{modules/dcnv3.py,functions/dcnv3_func.py},
        # revision 31c962dc6c1ceb23e580772f7daaa6944694fbe6.
        # Copyright (c) 2022 OpenGVLab.
        # Modified for KACoBench: functional FP32 L2 inputs and geometry checks.
        # MIT: see THIRD_PARTY_LICENSES/InternImage.txt and THIRD_PARTY_NOTICES.md.
        # Final InternImage DCNv3 boundary is NHWC throughout the learned
        # projections and official sampling core. The offset/mask branch
        # forks from the raw input, not from the projected sampling value.
        raw = ci["x"].float()
        if raw.ndim != 4:
            raise ValueError("projected DCNv3 input must be NHWC rank four")
        points = int(ci["points"])
        mask_channels = int(ci["mask_weight"].shape[0])
        if mask_channels % points:
            raise ValueError("DCNv3 mask projection does not encode whole point groups")
        groups = mask_channels // points
        if int(ci["offset_weight"].shape[0]) != 2 * groups * points:
            raise ValueError("DCNv3 offset and mask projection geometries disagree")
        channels = raw.shape[-1]
        if channels % groups:
            raise ValueError("DCNv3 channels must be divisible by groups")
        kernel = int(ci["kernel_size"])
        if points != kernel * kernel:
            raise ValueError("DCNv3 point count must equal kernel_size squared")
        stride = int(ci.get("stride", 1))
        padding = int(ci.get("padding", kernel // 2))
        dilation = int(ci.get("dilation", 1))
        offset_scale = float(ci.get("offset_scale", 1.0))
        value = F.linear(raw, ci["value_weight"].float(), ci["value_bias"].float())
        branch = F.conv2d(
            raw.permute(0, 3, 1, 2),
            ci["depthwise_weight"].float(),
            ci["depthwise_bias"].float(),
            padding=(ci["depthwise_weight"].shape[-1] - 1) // 2,
            groups=channels,
        ).permute(0, 2, 3, 1)
        branch = F.layer_norm(
            branch,
            (channels,),
            ci["branch_norm_weight"].float(),
            ci["branch_norm_bias"].float(),
            float(ci["norm_eps"]),
        )
        branch = F.gelu(branch)
        offsets = F.linear(
            branch, ci["offset_weight"].float(), ci["offset_bias"].float()
        )
        modulation = F.linear(
            branch, ci["mask_weight"].float(), ci["mask_bias"].float()
        ).reshape(raw.shape[0], raw.shape[1], raw.shape[2], groups, points)
        modulation = modulation.softmax(dim=-1).reshape(
            raw.shape[0], raw.shape[1], raw.shape[2], groups * points
        )

        # Mathematical reference shipped with InternImage DCNv3. Padding
        # and normalized coordinates deliberately use align_corners=False.
        padded = F.pad(value, [0, 0, padding, padding, padding, padding])
        batch, height_in, width_in, _ = padded.shape
        height_out, width_out = offsets.shape[1:3]
        center_y = (dilation * (kernel - 1)) // 2 + 0.5
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(
                center_y,
                center_y + (height_out - 1) * stride,
                height_out,
                dtype=torch.float32,
                device=raw.device,
            ),
            torch.linspace(
                center_y,
                center_y + (width_out - 1) * stride,
                width_out,
                dtype=torch.float32,
                device=raw.device,
            ),
            indexing="ij",
        )
        reference = torch.stack(
            (ref_x.reshape(-1) / width_in, ref_y.reshape(-1) / height_in),
            -1,
        ).reshape(1, height_out, width_out, 1, 2)
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(
                -((dilation * (kernel - 1)) // 2),
                -((dilation * (kernel - 1)) // 2) + (kernel - 1) * dilation,
                kernel,
                dtype=torch.float32,
                device=raw.device,
            ),
            torch.linspace(
                -((dilation * (kernel - 1)) // 2),
                -((dilation * (kernel - 1)) // 2) + (kernel - 1) * dilation,
                kernel,
                dtype=torch.float32,
                device=raw.device,
            ),
            indexing="ij",
        )
        dilation_grid = (
            torch.stack(
                (grid_x / width_in, grid_y / height_in),
                -1,
            )
            .reshape(-1, 1, 2)
            .repeat(1, groups, 1)
            .permute(1, 0, 2)
        )
        dilation_grid = dilation_grid.reshape(1, 1, 1, groups * points, 2)
        spatial_norm = (
            torch.tensor(
                [width_in, height_in],
                dtype=torch.float32,
                device=raw.device,
            )
            .reshape(1, 1, 1, 2)
            .repeat(1, 1, 1, groups * points)
        )
        sampling_locations = (reference + dilation_grid * offset_scale).repeat(
            batch, 1, 1, 1, 1
        ).flatten(3, 4) + offsets * offset_scale / spatial_norm
        sampling_grid = (
            (2 * sampling_locations - 1)
            .view(
                batch,
                height_out * width_out,
                groups,
                points,
                2,
            )
            .transpose(1, 2)
            .flatten(0, 1)
        )
        group_channels = channels // groups
        grouped_value = (
            padded.view(
                batch,
                height_in * width_in,
                groups * group_channels,
            )
            .transpose(1, 2)
            .reshape(
                batch * groups,
                group_channels,
                height_in,
                width_in,
            )
        )
        sampled = F.grid_sample(
            grouped_value,
            sampling_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        mask = (
            modulation.view(
                batch,
                height_out * width_out,
                groups,
                points,
            )
            .transpose(1, 2)
            .reshape(
                batch * groups,
                1,
                height_out * width_out,
                points,
            )
        )
        mixed = (
            (sampled * mask)
            .sum(-1)
            .view(
                batch,
                groups * group_channels,
                height_out * width_out,
            )
            .transpose(1, 2)
            .reshape(
                batch,
                height_out,
                width_out,
                channels,
            )
            .contiguous()
        )
        return F.linear(
            mixed,
            ci["out_weight"].float(),
            ci["out_bias"].float(),
        ).to(dtype)

    if op == "periodic_neighbor_triplet_topology_construction":
        return mattergen_periodic_neighbor_triplet_topology(ci, dtype)

    if op == "radial_edge_modulated_neighbor_sum":
        return mattergen_radial_edge_modulated_neighbor_sum(ci, dtype)

    if op == "triplet_basis_conditioned_edge_interaction":
        return mattergen_triplet_basis_conditioned_edge_interaction(ci, dtype)

    if op == "time_conditioned_residual_conv":
        return _diffusion_resnet_output(ci["x"], ci["condition"], ci, dtype)

    if op == "multiscale_skip_feature_fusion":
        if ci["encoder_skip"].shape[-2:] != ci["decoder_feature"].shape[-2:]:
            raise ValueError(
                "decoder feature must be upsampled to the encoder skip resolution at handoff"
            )
        merged = torch.cat([ci["decoder_feature"], ci["encoder_skip"]], dim=1)
        return _diffusion_resnet_output(merged, ci["condition"], ci, dtype)

    if op == "temporal_pack_projector":
        compute_policy = str(ci.get("compute_dtype_policy", "fp32_reference"))
        if compute_policy == "source_dtype":
            compute_dtype = dtype
        elif compute_policy == "fp32_reference":
            compute_dtype = torch.float32
        else:
            raise ValueError(
                f"unsupported temporal projector compute dtype policy: {compute_policy!r}"
            )
        x = ci["x"].to(compute_dtype)
        pack = int(ci["pack_size"])
        packed = x.reshape(x.shape[0], x.shape[1] // pack, pack * x.shape[2])
        return F.linear(
            F.gelu(F.linear(packed, ci["in_weight"].to(compute_dtype))),
            ci["out_weight"].to(compute_dtype),
        ).to(dtype)

    if op == "ffn_attention_conv_ffn_block":
        x = ci["x"].float()
        eps = float(ci["norm_eps"])
        norms = ci["norm_weights"].float()
        norm_biases = ci["norm_biases"].float()
        h = F.layer_norm(x, (x.shape[-1],), norms[0], norm_biases[0], eps)
        x = x + 0.5 * F.linear(
            F.silu(F.linear(h, ci["ff1_in"].float(), ci["ff1_in_bias"].float())),
            ci["ff1_out"].float(),
            ci["ff1_out_bias"].float(),
        )
        h = F.layer_norm(x, (x.shape[-1],), norms[1], norm_biases[1], eps)
        heads = int(ci["heads"])
        dim = h.shape[-1] // heads
        q, k, v = F.linear(h, ci["qkv_weight"].float(), ci["qkv_bias"].float()).chunk(
            3, dim=-1
        )
        q, k, v = [
            t.view(t.shape[0], t.shape[1], heads, dim).transpose(1, 2)
            for t in (q, k, v)
        ]
        scores = torch.matmul(q, k.transpose(-1, -2)) * (dim**-0.5)
        q_pos = torch.arange(h.shape[1], device=h.device)[:, None]
        k_pos = torch.arange(h.shape[1], device=h.device)[None, :]
        relative = (k_pos - q_pos).clamp(
            -int(ci["relative_left"]), int(ci["relative_right"])
        )
        relative = relative + int(ci["relative_left"])
        rel_key = ci["relative_key"].float()[relative]
        scores = scores + torch.einsum("bhqd,qkd->bhqk", q, rel_key) * (dim**-0.5)
        scores = scores.masked_fill(
            ~ci["padding_mask"][:, None, None, :], float("-inf")
        )
        attn = (
            torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).reshape_as(h)
        )
        x = x + F.linear(attn, ci["attn_out"].float(), ci["attn_out_bias"].float())
        h = F.layer_norm(x, (x.shape[-1],), norms[2], norm_biases[2], eps)
        h = h.masked_fill(~ci["padding_mask"].unsqueeze(-1), 0.0)
        value, gate = F.linear(h, ci["conv_in"].float()).chunk(2, dim=-1)
        conv = (value * torch.sigmoid(gate)).transpose(1, 2)
        conv = F.pad(conv, (ci["depthwise_weight"].shape[-1] - 1, 0))
        conv = F.conv1d(
            conv,
            ci["depthwise_weight"].float(),
            padding=0,
            groups=conv.shape[1],
        )
        conv = F.layer_norm(
            conv.transpose(1, 2),
            (conv.shape[1],),
            ci["conv_norm_weight"].float(),
            ci["conv_norm_bias"].float(),
            eps,
        )
        conv = conv.masked_fill(~ci["padding_mask"].unsqueeze(-1), 0.0)
        x = x + F.linear(F.silu(conv), ci["conv_out"].float())
        h = F.layer_norm(x, (x.shape[-1],), norms[3], norm_biases[3], eps)
        x = x + 0.5 * F.linear(
            F.silu(F.linear(h, ci["ff2_in"].float(), ci["ff2_in_bias"].float())),
            ci["ff2_out"].float(),
            ci["ff2_out_bias"].float(),
        )
        return F.layer_norm(x, (x.shape[-1],), norms[4], norm_biases[4], eps).to(dtype)
    if op in _CONTRACT_ENCODER_OPS:
        compute_policy = str(ci.get("compute_dtype_policy", "fp32_reference"))
        if compute_policy == "source_dtype":
            compute_dtype = dtype
        elif compute_policy == "fp32_reference":
            compute_dtype = torch.float32
        else:
            raise ValueError(
                f"unsupported encoder compute dtype policy: {compute_policy!r}"
            )

        def compute(value: torch.Tensor) -> torch.Tensor:
            return value.to(compute_dtype)

        x = compute(ci["x"])
        eps = float(ci["norm_eps"])
        norms = compute(ci["norm_weights"])
        norm_biases = compute(ci["norm_biases"])
        heads = int(ci["heads"])
        dim = x.shape[-1] // heads
        postnorm = op.startswith("postnorm")
        h = (
            x
            if postnorm
            else F.layer_norm(
                x,
                (x.shape[-1],),
                norms[0],
                norm_biases[0],
                eps,
            )
        )
        if op in _CONTRACT_ENCODER_SEPARATE:
            q = F.linear(h, compute(ci["q_weight"]), compute(ci["q_bias"]))
            k = F.linear(
                h,
                compute(ci["k_weight"]),
                compute(ci["k_bias"]) if "k_bias" in ci else None,
            )
            v = F.linear(h, compute(ci["v_weight"]), compute(ci["v_bias"]))
        else:
            q, k, v = F.linear(
                h,
                compute(ci["qkv_weight"]),
                compute(ci["qkv_bias"]) if "qkv_bias" in ci else None,
            ).chunk(3, dim=-1)
        q, k, v = [
            value.view(value.shape[0], value.shape[1], heads, dim).transpose(1, 2)
            for value in (q, k, v)
        ]
        scores = torch.matmul(q, k.transpose(-1, -2)) * (dim**-0.5)
        scores = scores + compute(ci["additive_bias"])
        context = torch.matmul(torch.softmax(scores, dim=-1), v)
        merged = context.transpose(1, 2).reshape_as(h)
        attention = F.linear(
            merged,
            compute(ci["attn_out"]),
            compute(ci["attn_out_bias"]) if "attn_out_bias" in ci else None,
        )
        x = x + attention
        if postnorm:
            x = F.layer_norm(x, (x.shape[-1],), norms[0], norm_biases[0], eps)
            h = x
        else:
            h = F.layer_norm(x, (x.shape[-1],), norms[1], norm_biases[1], eps)
        feed_forward = F.linear(
            F.gelu(F.linear(h, compute(ci["ff_in"]), compute(ci["ff_in_bias"]))),
            compute(ci["ff_out"]),
            compute(ci["ff_out_bias"]),
        )
        x = x + feed_forward
        if postnorm:
            x = F.layer_norm(x, (x.shape[-1],), norms[1], norm_biases[1], eps)
        if bool(ci.get("fp16_safety_clamp", False)):
            if dtype != torch.float16:
                raise ValueError(
                    "FP16 encoder safety clamp requires float16 output dtype"
                )
            clamp_value = torch.finfo(torch.float16).max - 1000
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)
        return x.to(dtype)
    if op == "layerscale_swiglu_encoder_block":
        x = ci["x"].float()
        eps = float(ci["norm_eps"])
        norms = ci["norm_weights"].float()
        heads = int(ci["heads"])
        dim = x.shape[-1] // heads
        norm_biases = ci["norm_biases"].float()
        h = F.layer_norm(
            x,
            (x.shape[-1],),
            weight=norms[0],
            bias=norm_biases[0],
            eps=eps,
        )
        q, k, v = F.linear(
            h,
            ci["qkv_weight"].float(),
            ci["qkv_bias"].float(),
        ).chunk(3, dim=-1)
        q, k, v = [
            t.view(t.shape[0], t.shape[1], heads, dim).transpose(1, 2)
            for t in (q, k, v)
        ]
        attention = (
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(h)
        )
        attention = F.linear(
            attention,
            ci["attn_out"].float(),
            ci["attn_out_bias"].float(),
        )
        attention = attention * ci["branch_scales"][0].float()
        x = x + attention
        h = F.layer_norm(
            x,
            (x.shape[-1],),
            weight=norms[1],
            bias=norm_biases[1],
            eps=eps,
        )
        projected = F.linear(
            h,
            ci["ff_in"].float(),
            ci["ff_in_bias"].float(),
        )
        gate, value = projected.chunk(2, dim=-1)
        feed_forward = F.linear(
            F.silu(gate) * value,
            ci["ff_out"].float(),
            ci["ff_out_bias"].float(),
        )
        feed_forward = feed_forward * ci["branch_scales"][1].float()
        x = x + feed_forward
        return x.to(dtype)
    raise ValueError(f"unsupported frozen structural operation: {op}")
