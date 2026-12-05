# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the frozen KACo L1 ``indexed_dot_product`` input (IX-D01).

Scope: **input materialization only**.  This module generates the public
operands consumed at the ``indexed_dot_product`` boundary — per-head projected
Q/K token rows and the Octo allowed-rectangular-block relation — and checks that
a generated instance preserves its source-backed structural contract.  It does
not implement the evaluator-private reference, accuracy, or aggregation
contracts, which are frozen separately, and it does not implement timing or
leaderboard scoring.

The relation is never stored as free data.  It is *derived* from the token-group
layout by the Octo block-transformer attention rule, so the index (which blocks
exist) and the value (which token rows carry Q/K) come from one shared layout and
cannot be generated independently of each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping, Sequence

import torch

from kacobench.inputs.l1 import _common
from kacobench.inputs.l1._common import randn as _randn


class IndexedDotProductContractError(ValueError):
    """The IX-D01 manifest or a materialized instance violates its contract."""


_require = partial(_common.require, error=IndexedDotProductContractError)


@dataclass(frozen=True)
class TokenGroup:
    """One contiguous, homogeneous token group in the concatenated sequence."""

    name: str
    kind: str
    timestep: int | None
    start: int
    size: int
    key_valid: bool = True

    @property
    def stop(self) -> int:
        return self.start + self.size


@dataclass(frozen=True)
class AllowedBlock:
    """One represented rectangular Q-by-K block permitted by the relation."""

    query_group: str
    key_group: str
    query_start: int
    query_size: int
    key_start: int
    key_size: int


@dataclass(frozen=True)
class IndexedDotProductInstance:
    """Q/K token rows plus the derived allowed-block relation for one reroll."""

    input_id: str
    shape_id: str
    sample_index: int
    q: torch.Tensor  # [num_heads, num_tokens, head_dim]
    k: torch.Tensor  # [num_heads, num_tokens, head_dim]
    groups: tuple[TokenGroup, ...]
    blocks: tuple[AllowedBlock, ...]

    @property
    def num_heads(self) -> int:
        return int(self.q.shape[0])

    @property
    def num_tokens(self) -> int:
        return int(self.q.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.q.shape[2])


# --------------------------------------------------------------------------- #
# Manifest loading and validation
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Seed derivation (mirrors the frozen kaco-l1 component-seed contract)
# --------------------------------------------------------------------------- #


# Public per-module name; raises this module's contract error.
derive_component_seed = partial(
    _common.derive_component_seed, error=IndexedDotProductContractError
)


# --------------------------------------------------------------------------- #
# Octo allowed-block relation (derived, never sampled)
# --------------------------------------------------------------------------- #


def build_token_groups(shape: Mapping[str, Any]) -> tuple[TokenGroup, ...]:
    """Lay out the heterogeneous token groups as one contiguous sequence.

    Group order is prefix-first, then each timestep's obs and readout groups in
    manifest order.  The layout is deterministic, so it jointly fixes the block
    relation and which rows of Q/K carry each token.
    """

    groups: list[TokenGroup] = []
    cursor = 0
    for spec in shape["groups"]:
        group = TokenGroup(
            name=str(spec["name"]),
            kind=str(spec["kind"]),
            timestep=None if spec.get("timestep") is None else int(spec["timestep"]),
            start=cursor,
            size=int(spec["size"]),
            key_valid=bool(spec.get("key_valid", True)),
        )
        groups.append(group)
        cursor += group.size
    return tuple(groups)


def _block_allowed(query: TokenGroup, key: TokenGroup) -> bool:
    """Octo block-transformer attention rule between two token groups.

    Verbatim from ``octo/model/octo_module.py`` at topology revision
    ``37951e4e6d708fd76374f6e09e716763fe2673b1`` (allow-list rule dicts resolved
    with ``AttentionRule.CAUSAL`` = ``other.timestep <= self.timestep``; the task
    prefix carries timestep ``-1``):

    - ``task_attention_rules = {"task_*": CAUSAL}`` — the task prefix attends the
      task prefix only, never observations or readouts.
    - ``observation_attention_rules = {"task_*": CAUSAL, "obs_*": CAUSAL}`` — an
      observation query attends the full task prefix and any same-or-earlier
      observation; it never attends readouts.
    - ``readout_attention_rules = {"task_*": CAUSAL, "obs_*": CAUSAL,
      "readout_<own>": CAUSAL}`` — a readout query additionally attends its own
      readout stream at the same or an earlier timestep ("only its own readout").

    So readout key groups are *not* globally read-only: they are attended by
    same-stream readout queries, causally.  The octo-base config
    (``readouts = {"action": 1}``) has a single readout stream, so every readout
    group here belongs to that one stream.
    """

    if query.kind == "task":
        return key.kind == "task"
    # query is a timestep group (obs or readout)
    if key.kind == "task":
        return True
    if key.kind == "obs":
        assert query.timestep is not None and key.timestep is not None
        return key.timestep <= query.timestep
    # key.kind == "readout": attended only by same-stream readout queries, causally
    if query.kind != "readout":
        return False
    assert query.timestep is not None and key.timestep is not None
    return key.timestep <= query.timestep


def derive_allowed_blocks(groups: Sequence[TokenGroup]) -> tuple[AllowedBlock, ...]:
    """Emit only the rectangular blocks the Octo relation actually permits.

    A key group such as the task prefix is attended by many query groups, so it
    recurs across blocks: that repetition/occupancy is preserved, not collapsed.
    """

    blocks: list[AllowedBlock] = []
    for query in groups:
        for key in groups:
            # Octo combines the structural group rule with a padding mask that
            # is broadcast over the key axis. Invalid groups therefore remain
            # physical query rows but never appear as represented key blocks.
            if _block_allowed(query, key) and key.key_valid:
                blocks.append(
                    AllowedBlock(
                        query_group=query.name,
                        key_group=key.name,
                        query_start=query.start,
                        query_size=query.size,
                        key_start=key.start,
                        key_size=key.size,
                    )
                )
    return tuple(blocks)


# --------------------------------------------------------------------------- #
# Materialization
# --------------------------------------------------------------------------- #


_input_row = partial(
    _common.input_row,
    error=IndexedDotProductContractError,
    label="indexed_dot_product input_id",
)


_shape_row = partial(_common.shape_row, error=IndexedDotProductContractError)


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    group_size_override: Mapping[str, int] | None = None,
) -> IndexedDotProductInstance:
    """Generate the public Q/K rows and the derived allowed-block relation.

    ``group_size_override`` shrinks named groups for dimension-reduced contract
    tests while preserving every group's kind and timestep; a scoring runner
    leaves it ``None``.
    """

    profile = _input_row(manifest, input_id)
    original = _shape_row(profile, shape_id)
    _require(
        0 <= sample_index < original["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )

    shape: Mapping[str, Any]
    if group_size_override is None:
        shape = original
    else:
        adjusted_groups = []
        for spec in original["groups"]:
            new = dict(spec)
            if spec["name"] in group_size_override:
                size = int(group_size_override[spec["name"]])
                _require(
                    size > 0, f"{input_id}/{shape_id}: override size must be positive"
                )
                new["size"] = size
            adjusted_groups.append(new)
        shape = dict(original, groups=adjusted_groups)

    groups = build_token_groups(shape)
    blocks = derive_allowed_blocks(groups)
    _require(
        bool(blocks), f"{input_id}/{shape_id}: relation produced no represented block"
    )

    num_tokens = groups[-1].stop
    num_heads = int(shape["num_heads"])
    head_dim = int(shape["head_dim"])
    dims = (num_heads, num_tokens, head_dim)
    q = _randn(
        dims,
        derive_component_seed(master_seed, input_id, shape_id, sample_index, "qk/q"),
    )
    k = _randn(
        dims,
        derive_component_seed(master_seed, input_id, shape_id, sample_index, "qk/k"),
    )

    target = torch.device(device)
    instance = IndexedDotProductInstance(
        input_id=input_id,
        shape_id=shape_id,
        sample_index=sample_index,
        q=q.contiguous().to(device=target),
        k=k.contiguous().to(device=target),
        groups=groups,
        blocks=blocks,
    )
    _require(
        torch.isfinite(instance.q).all().item()
        and torch.isfinite(instance.k).all().item(),
        f"{input_id}/{shape_id}: nonfinite generated operand",
    )
    return instance


# --------------------------------------------------------------------------- #
# Structural generation contract (no accuracy/timing/scoring here)
# --------------------------------------------------------------------------- #
