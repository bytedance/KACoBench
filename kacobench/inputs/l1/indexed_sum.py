# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the frozen KACo L1 ``indexed_sum`` inputs (IX-S01, IX-S02).

Scope: **input materialization only**.  This module generates the public
operands consumed at the ``indexed_sum`` boundary — nonnegative weights, values,
and an explicit destination relation — and checks that a generated instance
preserves its source-backed structural contract.  It does not implement the
evaluator-private reference, accuracy, or aggregation contracts, which are
frozen separately, and it does not implement timing or leaderboard scoring.

Two profiles share the ``indexed_sum`` contract but differ in fan-in and weight
semantics:

* ``IX-S01`` reuses the exact Octo allowed-block relation from ``IX-D01``.  For
  each destination token it forms blockwise-masked softmax weights from allowed
  QK scores (the real normalization path), so weights are nonnegative and sum to
  one over that destination's allowed sources.  Fan-in is variable.
* ``IX-S02`` uses the DeepSeek-OCR top-6-of-64 routing relation.  Each token owns
  exactly six distinct experts; routed gating weights are nonnegative but are
  **not** re-normalized and **not** scaled, because the pinned config has
  ``norm_topk_prob=False`` and ``routed_scaling_factor=1.0`` (the DeepseekV2
  defaults; both fields are absent from the DeepSeek-OCR config).  Values are
  route-aligned signed expert outputs and each contribution's destination is its
  own token.  Only the decode single-row regime is a frozen real source; a
  workload-dependent prefill token count is not pinned and is not materialized.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from kacobench.inputs.l1 import _common
from kacobench.inputs.l1._common import randn as _randn

from kacobench.inputs.l1.indexed_dot_product import (
    build_token_groups,
    derive_allowed_blocks,
)


class IndexedSumContractError(ValueError):
    """The indexed_sum manifest or a materialized instance violates its contract."""


_require = partial(_common.require, error=IndexedSumContractError)


@dataclass(frozen=True)
class OctoAggregationInstance:
    """IX-S01: per-destination softmax weights over Octo-allowed value sources."""

    input_id: str
    shape_id: str
    sample_index: int
    weights: torch.Tensor  # [num_heads, num_allowed_pairs]
    values: torch.Tensor  # [num_heads, num_tokens, head_dim]
    source_indices: torch.Tensor  # [num_allowed_pairs] source token index per pair
    destination_offsets: torch.Tensor  # [num_tokens + 1] CSR offsets into pairs

    @property
    def num_heads(self) -> int:
        return int(self.values.shape[0])

    @property
    def num_tokens(self) -> int:
        return int(self.values.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.values.shape[2])


@dataclass(frozen=True)
class RoutedAggregationInstance:
    """IX-S02: fixed-fan-in routed weights and route-aligned signed values."""

    input_id: str
    shape_id: str
    sample_index: int
    weights: torch.Tensor  # [num_tokens, num_experts_per_tok]
    values: torch.Tensor  # [num_tokens, num_experts_per_tok, hidden]
    expert_ids: (
        torch.Tensor
    )  # [num_tokens, num_experts_per_tok] int64, distinct per token

    @property
    def num_tokens(self) -> int:
        return int(self.weights.shape[0])

    @property
    def fan_in(self) -> int:
        return int(self.weights.shape[1])

    @property
    def hidden(self) -> int:
        return int(self.values.shape[2])


# --------------------------------------------------------------------------- #
# Manifest loading and validation
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Seed derivation (mirrors the frozen kaco-l1 component-seed contract)
# --------------------------------------------------------------------------- #


# Public per-module name; raises this module's contract error.
derive_component_seed = partial(
    _common.derive_component_seed, error=IndexedSumContractError
)


# --------------------------------------------------------------------------- #
# Coordinate helpers
# --------------------------------------------------------------------------- #


_input_row = partial(
    _common.input_row, error=IndexedSumContractError, label="indexed_sum input_id"
)


_shape_row = partial(_common.shape_row, error=IndexedSumContractError)


# --------------------------------------------------------------------------- #
# IX-S01: Octo blockwise-softmax value aggregation
# --------------------------------------------------------------------------- #


def _octo_destination_relation(groups) -> tuple[list[int], list[int]]:
    """Build the CSR destination->allowed-source relation from Octo blocks.

    A destination token's allowed sources are the key rows of every allowed
    block whose query group contains that destination.  The relation therefore
    reuses the exact IX-D01 block topology and yields variable fan-in.
    """

    blocks = derive_allowed_blocks(groups)
    num_tokens = groups[-1].stop
    # For each query group, gather the ordered list of allowed source token ids.
    sources_for_group: dict[str, list[int]] = {}
    for block in blocks:
        bucket = sources_for_group.setdefault(block.query_group, [])
        bucket.extend(range(block.key_start, block.key_start + block.key_size))

    offsets = [0]
    source_indices: list[int] = []
    for group in groups:
        group_sources = sources_for_group.get(group.name, [])
        for _token in range(group.start, group.stop):
            source_indices.extend(group_sources)
            offsets.append(len(source_indices))
    _require(
        len(offsets) == num_tokens + 1, "CSR offsets must cover every destination token"
    )
    return offsets, source_indices


def _octo_shape_with_overrides(
    profile: Mapping[str, Any],
    shape_id: str,
    group_size_override: Mapping[str, int] | None,
) -> Mapping[str, Any]:
    original = _shape_row(profile, shape_id)
    if group_size_override is None:
        return original
    adjusted = []
    for spec in original["groups"]:
        new = dict(spec)
        if spec["name"] in group_size_override:
            size = int(group_size_override[spec["name"]])
            _require(
                size > 0,
                f"{profile['input_id']}/{shape_id}: override size must be positive",
            )
            new["size"] = size
        adjusted.append(new)
    return dict(original, groups=adjusted)


def materialize_octo_instance(
    manifest: Mapping[str, Any],
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    group_size_override: Mapping[str, int] | None = None,
) -> OctoAggregationInstance:
    """Generate IX-S01 weights (from the real softmax path), values, destinations."""

    profile = _input_row(manifest, "IX-S01")
    original = _shape_row(profile, shape_id)
    _require(
        0 <= sample_index < original["numeric_samples"],
        f"IX-S01/{shape_id}: sample index out of range",
    )
    shape = _octo_shape_with_overrides(profile, shape_id, group_size_override)

    groups = build_token_groups(shape)
    offsets, source_indices = _octo_destination_relation(groups)
    num_tokens = groups[-1].stop
    num_heads = int(shape["num_heads"])
    head_dim = int(shape["head_dim"])
    scale = 1.0 / (head_dim**0.5)

    # Weights come from the actual normalization path: signed QK scores over the
    # allowed set, blockwise-masked, then softmax per destination.  They are not
    # an arbitrary positive matrix.
    q = _randn(
        (num_heads, num_tokens, head_dim),
        derive_component_seed(master_seed, "IX-S01", shape_id, sample_index, "score/q"),
    )
    k = _randn(
        (num_heads, num_tokens, head_dim),
        derive_component_seed(master_seed, "IX-S01", shape_id, sample_index, "score/k"),
    )
    values = _randn(
        (num_heads, num_tokens, head_dim),
        derive_component_seed(
            master_seed, "IX-S01", shape_id, sample_index, "value/rows"
        ),
    )

    source_index_tensor = torch.tensor(source_indices, dtype=torch.long)
    offset_tensor = torch.tensor(offsets, dtype=torch.long)
    weight_rows = torch.empty((num_heads, len(source_indices)), dtype=torch.float32)
    for token in range(num_tokens):
        lo, hi = offsets[token], offsets[token + 1]
        if hi == lo:
            continue
        srcs = source_index_tensor[lo:hi]
        # scores[h, s] = <q[h, token], k[h, s]> * scale
        q_token = q[:, token, :]  # [H, Dh]
        k_allowed = k[:, srcs, :]  # [H, fan, Dh]
        scores = torch.einsum("hd,hfd->hf", q_token, k_allowed) * scale
        weight_rows[:, lo:hi] = F.softmax(scores, dim=-1)

    target = torch.device(device)
    instance = OctoAggregationInstance(
        input_id="IX-S01",
        shape_id=shape_id,
        sample_index=sample_index,
        weights=weight_rows.contiguous().to(device=target),
        values=values.contiguous().to(device=target),
        source_indices=source_index_tensor.contiguous().to(device=target),
        destination_offsets=offset_tensor.contiguous().to(device=target),
    )
    _require(
        torch.isfinite(instance.weights).all().item()
        and torch.isfinite(instance.values).all().item(),
        f"IX-S01/{shape_id}: nonfinite generated operand",
    )
    return instance


# --------------------------------------------------------------------------- #
# IX-S02: DeepSeek-OCR routed expert output aggregation
# --------------------------------------------------------------------------- #


def materialize_routed_instance(
    manifest: Mapping[str, Any],
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    num_tokens_override: int | None = None,
    hidden_override: int | None = None,
) -> RoutedAggregationInstance:
    """Generate IX-S02 routed weights, route-aligned values, and expert ownership.

    One router+top-k pass jointly produces the destinations (expert ownership),
    the nonnegative routed weights (top-6 of a 64-way softmax, NOT re-normalized
    and NOT scaled because the pinned config has norm_topk_prob=False and
    routed_scaling_factor=1.0), and the route-aligned signed expert outputs.
    """

    profile = _input_row(manifest, "IX-S02")
    shape = _shape_row(profile, shape_id)
    _require(
        0 <= sample_index < shape["numeric_samples"],
        f"IX-S02/{shape_id}: sample index out of range",
    )

    num_tokens = int(
        num_tokens_override if num_tokens_override is not None else shape["num_tokens"]
    )
    hidden = int(hidden_override if hidden_override is not None else shape["hidden"])
    _require(
        num_tokens > 0 and hidden > 0,
        f"IX-S02/{shape_id}: token/hidden override must be positive",
    )
    n_experts = int(shape["n_routed_experts"])
    fan_in = int(shape["num_experts_per_tok"])

    logits = _randn(
        (num_tokens, n_experts),
        derive_component_seed(
            master_seed, "IX-S02", shape_id, sample_index, "router/logits"
        ),
    )
    # DeepseekV2 MoEGate with scoring_func=softmax: full 64-way softmax, then the
    # top-6 gate values are kept as-is. norm_topk_prob=False and
    # routed_scaling_factor=1.0 (both config defaults, fields absent from the
    # DeepSeek-OCR config), so there is no re-normalization and no scaling.
    probs = F.softmax(logits, dim=-1)
    top_weights, expert_ids = torch.topk(probs, fan_in, dim=-1)

    values = _randn(
        (num_tokens, fan_in, hidden),
        derive_component_seed(
            master_seed, "IX-S02", shape_id, sample_index, "expert/outputs"
        ),
    )

    target = torch.device(device)
    instance = RoutedAggregationInstance(
        input_id="IX-S02",
        shape_id=shape_id,
        sample_index=sample_index,
        weights=top_weights.contiguous().to(device=target),
        values=values.contiguous().to(device=target),
        expert_ids=expert_ids.contiguous().to(device=target),
    )
    _require(
        torch.isfinite(instance.weights).all().item()
        and torch.isfinite(instance.values).all().item(),
        f"IX-S02/{shape_id}: nonfinite generated operand",
    )
    return instance


# --------------------------------------------------------------------------- #
# Structural generation contracts (no accuracy/timing/scoring here)
# --------------------------------------------------------------------------- #
