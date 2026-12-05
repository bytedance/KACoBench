# SPDX-License-Identifier: MIT
# Ported and modified from Microsoft Graphormer.
# Copyright (c) Microsoft Corporation.
# Copyright (c) Facebook, Inc. and its affiliates.
# Upstream: graphormer/modules/{graphormer_layers,multihead_attention}.py
# at b8ef0317f45714ab41d6089b5f8d7fc48ed45242; adapted for pure-Torch inference.
# MIT: see THIRD_PARTY_LICENSES/Graphormer.txt and THIRD_PARTY_NOTICES.md.

"""Pure-Torch inference port of Microsoft Graphormer at revision b8ef0317.

This module deliberately preserves the official parameter hierarchy and the
fairseq-era operation order.  It does not use fused SDPA and has no dependency
on fairseq, PyG, DGL, OGB, torch-scatter, or torch-sparse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .graphormer_state import load_trusted_official_state


EMBED_DIM = 768
NUM_HEADS = 32
HEAD_DIM = EMBED_DIM // NUM_HEADS
NUM_LAYERS = 12
MULTI_HOP_MAX_DIST = 5


class GraphNodeFeature(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.atom_encoder = nn.Embedding(4609, EMBED_DIM, padding_idx=0)
        self.in_degree_encoder = nn.Embedding(512, EMBED_DIM, padding_idx=0)
        self.out_degree_encoder = nn.Embedding(512, EMBED_DIM, padding_idx=0)
        self.graph_token = nn.Embedding(1, EMBED_DIM)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        x = batch["x"]
        node_feature = self.atom_encoder(x).sum(dim=-2)
        node_feature = (
            node_feature
            + self.in_degree_encoder(batch["in_degree"])
            + self.out_degree_encoder(batch["out_degree"])
        )
        token = self.graph_token.weight.unsqueeze(0).repeat(x.shape[0], 1, 1)
        return torch.cat((token, node_feature), dim=1)


class GraphAttnBias(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.edge_encoder = nn.Embedding(1537, NUM_HEADS, padding_idx=0)
        self.edge_dis_encoder = nn.Embedding(128 * NUM_HEADS * NUM_HEADS, 1)
        self.spatial_pos_encoder = nn.Embedding(512, NUM_HEADS, padding_idx=0)
        self.graph_token_virtual_distance = nn.Embedding(1, NUM_HEADS)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        attn_bias = batch["attn_bias"]
        spatial_pos = batch["spatial_pos"]
        edge_input = batch["edge_input"]
        n_graph, n_node = batch["x"].shape[:2]

        graph_bias = attn_bias.clone().unsqueeze(1).repeat(1, NUM_HEADS, 1, 1)
        spatial_bias = self.spatial_pos_encoder(spatial_pos).permute(0, 3, 1, 2)
        graph_bias[:, :, 1:, 1:] = graph_bias[:, :, 1:, 1:] + spatial_bias
        token_distance = self.graph_token_virtual_distance.weight.view(1, NUM_HEADS, 1)
        graph_bias[:, :, 1:, 0] = graph_bias[:, :, 1:, 0] + token_distance
        graph_bias[:, :, 0, :] = graph_bias[:, :, 0, :] + token_distance

        spatial_denominator = spatial_pos.clone()
        spatial_denominator[spatial_denominator == 0] = 1
        spatial_denominator = torch.where(
            spatial_denominator > 1,
            spatial_denominator - 1,
            spatial_denominator,
        )
        spatial_denominator = spatial_denominator.clamp(0, MULTI_HOP_MAX_DIST)
        edge_input = edge_input[:, :, :, :MULTI_HOP_MAX_DIST, :]
        encoded_edge = self.edge_encoder(edge_input).mean(-2)
        max_dist = encoded_edge.shape[-2]
        encoded_flat = encoded_edge.permute(3, 0, 1, 2, 4).reshape(
            max_dist, -1, NUM_HEADS
        )
        distance_weights = self.edge_dis_encoder.weight.reshape(
            -1, NUM_HEADS, NUM_HEADS
        )[:max_dist]
        encoded_flat = torch.bmm(encoded_flat, distance_weights)
        encoded_edge = encoded_flat.reshape(
            max_dist, n_graph, n_node, n_node, NUM_HEADS
        ).permute(1, 2, 3, 0, 4)
        encoded_edge = (
            encoded_edge.sum(-2) / spatial_denominator.float().unsqueeze(-1)
        ).permute(0, 3, 1, 2)
        graph_bias[:, :, 1:, 1:] = graph_bias[:, :, 1:, 1:] + encoded_edge
        return graph_bias + attn_bias.unsqueeze(1)


class LegacySelfAttention(nn.Module):
    """The exact unfused fairseq attention path used by the checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.k_proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.v_proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.q_proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.out_proj = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(
        self,
        query: torch.Tensor,
        attn_bias: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        target_len, batch_size, embed_dim = query.shape
        q = self.q_proj(query) * (HEAD_DIM**-0.5)
        k = self.k_proj(query)
        v = self.v_proj(query)
        q = (
            q.contiguous()
            .view(target_len, batch_size * NUM_HEADS, HEAD_DIM)
            .transpose(0, 1)
        )
        k = (
            k.contiguous()
            .view(target_len, batch_size * NUM_HEADS, HEAD_DIM)
            .transpose(0, 1)
        )
        v = (
            v.contiguous()
            .view(target_len, batch_size * NUM_HEADS, HEAD_DIM)
            .transpose(0, 1)
        )
        weights = torch.bmm(q, k.transpose(1, 2))
        weights += attn_bias.view(batch_size * NUM_HEADS, target_len, target_len)
        weights = weights.view(batch_size, NUM_HEADS, target_len, target_len)
        weights = weights.masked_fill(
            padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf")
        )
        weights = weights.view(batch_size * NUM_HEADS, target_len, target_len)
        probabilities = F.softmax(weights, dim=-1, dtype=torch.float32).type_as(weights)
        attended = torch.bmm(probabilities, v)
        attended = (
            attended.transpose(0, 1)
            .contiguous()
            .view(target_len, batch_size, embed_dim)
        )
        return self.out_proj(attended)


class GraphormerEncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = LegacySelfAttention()
        self.self_attn_layer_norm = nn.LayerNorm(EMBED_DIM)
        self.fc1 = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.fc2 = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.final_layer_norm = nn.LayerNorm(EMBED_DIM)

    def forward(
        self, x: torch.Tensor, attn_bias: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        residual = x
        x = self.self_attn(x, attn_bias, padding_mask)
        x = self.self_attn_layer_norm(residual + x)
        residual = x
        x = self.fc2(F.gelu(self.fc1(x)))
        return self.final_layer_norm(residual + x)


class GraphormerGraphEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.graph_node_feature = GraphNodeFeature()
        self.graph_attn_bias = GraphAttnBias()
        self.emb_layer_norm = nn.LayerNorm(EMBED_DIM)
        self.layers = nn.ModuleList(GraphormerEncoderLayer() for _ in range(NUM_LAYERS))

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        data_x = batch["x"]
        padding_mask = data_x[:, :, 0].eq(0)
        class_mask = torch.zeros(
            data_x.shape[0],
            1,
            device=padding_mask.device,
            dtype=padding_mask.dtype,
        )
        padding_mask = torch.cat((class_mask, padding_mask), dim=1)
        x = self.emb_layer_norm(self.graph_node_feature(batch)).transpose(0, 1)
        attn_bias = self.graph_attn_bias(batch)
        for layer in self.layers:
            x = layer(x, attn_bias, padding_mask)
        return x


class GraphormerEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm_output_learned_bias = nn.Parameter(torch.zeros(1))
        self.graph_encoder = GraphormerGraphEncoder()
        # Present in the official state even though this fine-tuning forward
        # does not call it.
        self.masked_lm_pooler = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.lm_head_transform_weight = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.layer_norm = nn.LayerNorm(EMBED_DIM)
        self.embed_out = nn.Linear(EMBED_DIM, 1, bias=False)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        x = self.graph_encoder(batch).transpose(0, 1)
        x = self.layer_norm(F.gelu(self.lm_head_transform_weight(x)))
        return self.embed_out(x) + self.lm_output_learned_bias


class GraphormerModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = GraphormerEncoder()

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(batch)


def build_model_from_state(
    state: Mapping[str, Any], *, device: str | torch.device
) -> GraphormerModel:
    model = GraphormerModel()
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f"strict Graphormer load failed: {incompatible}")
    model.eval().to(device)
    return model


def load_model(
    checkpoint: str | Path, *, device: str | torch.device
) -> GraphormerModel:
    return build_model_from_state(
        load_trusted_official_state(checkpoint), device=device
    )
