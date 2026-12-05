# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the frozen KACo L1 ``grouped_gemm`` inputs.

This module is *materialization only*.  It generates the public per-active-group
``A_e`` / ``B_e`` operands for a DeepSeek-OCR routed MoE layer and exposes the
sparse group occupancy.  It never imports a model implementation or loads a checkpoint: the pinned L3
artifact supplies shape/dtype provenance in the manifest, and the code directly
generates the operands.

The public operation is ``C_e = A_e @ B_e`` for each active routed expert
group.  Router scoring, top-k dispatch, and combine are explicitly *not* part of
the public operation; the sparse dispatch is captured only as an explicit,
validated occupancy descriptor table (6 active single-row groups + 58 empty).

All random components use independently derived seeds so generator output is
insensitive to unrelated draw order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from kacobench.inputs.l1 import _common
from kacobench.inputs.l1._common import (
    generator as _generator,
    rand as _rand,
    randn as _randn,
)


_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}

# DeepSeek-OCR routed MoE occupancy at batch-1 decode.  The public operation
# only ever sees the active groups; these totals are the validated invariant.
_NUM_EXPERTS_PER_TOK = 6

# Sections owned outside case authoring must not appear here.


class GroupedGemmContractError(ValueError):
    """The grouped_gemm manifest or a materialized operand violates contract."""


@dataclass(frozen=True)
class GroupedGemmExpert:
    """One active routed expert group's public ``A_e``/``B_e`` operands."""

    input_id: str
    shape_id: str
    sample_index: int
    group_index: int
    operator_role: str
    a: torch.Tensor
    b: torch.Tensor

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.a.shape[0]), int(self.a.shape[1]), int(self.b.shape[1]))


@dataclass(frozen=True)
class GroupedGemmInstance:
    """One evaluator-owned numerical reroll: the full set of active experts."""

    input_id: str
    shape_id: str
    sample_index: int
    experts: tuple[GroupedGemmExpert, ...]

    @property
    def active_group_indices(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(expert.group_index for expert in self.experts))

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.experts[0].shape


_require = partial(_common.require, error=GroupedGemmContractError)


_input_row = partial(
    _common.input_row, error=GroupedGemmContractError, label="grouped_gemm input_id"
)


_shape_row = partial(_common.shape_row, error=GroupedGemmContractError)


def active_group_indices(profile: Mapping[str, Any]) -> tuple[int, ...]:
    """Return the frozen active routed-expert group indices for one input."""

    return tuple(profile["occupancy"]["active_group_indices"])


def derive_component_seed(
    master_seed: int,
    input_id: str,
    shape_id: str,
    sample_index: int,
    group_index: int,
    component: str,
) -> int:
    """Derive one 63-bit component seed from evaluator-private material.

    The group index and component label domain-separate expert-specific draws.
    G01 deliberately uses the shared group coordinate for its routed-hidden row
    and distinct ``weight/{role}`` labels for each expert-role weight.
    """

    _require(type(master_seed) is int, "master_seed must be an exact integer")
    _require(
        type(sample_index) is int and sample_index >= 0,
        "sample_index must be nonnegative",
    )
    _require(
        type(group_index) is int and group_index >= 0, "group_index must be nonnegative"
    )
    return _common.hash_component_seed(
        str(master_seed),
        input_id,
        shape_id,
        str(sample_index),
        str(group_index),
        component,
    )


def _seed(
    master_seed: int,
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    sample_index: int,
    group_index: int,
    component: str,
) -> int:
    return derive_component_seed(
        master_seed,
        profile["input_id"],
        shape["shape_id"],
        sample_index,
        group_index,
        component,
    )


def _outlier_channel_count(profile: Mapping[str, Any], shape: Mapping[str, Any]) -> int:
    requested = int(profile["generator"]["outlier_channels"])
    k = int(shape["k"])
    if requested >= k:
        # Dimension-reduced contract tests may shrink K below the manifest count
        # while preserving a small persistent subset.
        return max(1, k // 16)
    return requested


def _persistent_rmsnorm_row(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
    group_index: int,
) -> torch.Tensor:
    params = profile["generator"]
    m, k = int(shape["m"]), int(shape["k"])
    activation = _randn(
        (m, k),
        _seed(
            master_seed,
            profile,
            shape,
            sample_index,
            group_index,
            "activation/innovations",
        ),
    )

    outlier_count = _outlier_channel_count(profile, shape)
    # Persistent channel identity is evaluator-private but fixed across numeric
    # rerolls.  The routed hidden row is shared by all active experts.
    index_seed = _seed(master_seed, profile, shape, 0, 0, "activation/outlier_indices")
    indices = torch.randperm(k, generator=_generator(index_seed), device="cpu")[
        :outlier_count
    ]
    gain_seed = _seed(
        master_seed,
        profile,
        shape,
        sample_index,
        group_index,
        "activation/outlier_gains",
    )
    gain_min, gain_max = (
        float(params["outlier_gain_min"]),
        float(params["outlier_gain_max"]),
    )
    gains = gain_min + (gain_max - gain_min) * _rand((outlier_count,), gain_seed)
    activation[:, indices] *= gains

    eps = float(params["rms_eps"])
    activation = activation * torch.rsqrt(
        activation.square().mean(dim=-1, keepdim=True) + eps
    )
    return activation


def _mixture(
    dims: tuple[int, int],
    *,
    probability: float,
    scale: float,
    core_seed: int,
    tail_seed: int,
    mask_seed: int,
) -> torch.Tensor:
    core = _randn(dims, core_seed)
    tail = scale * _randn(dims, tail_seed)
    return torch.where(_rand(dims, mask_seed) < probability, tail, core)


def _post_swiglu_row(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
    group_index: int,
) -> torch.Tensor:
    params = profile["generator"]
    dims = (int(shape["m"]), int(shape["k"]))
    probability, scale = float(params["tail_probability"]), float(params["tail_scale"])
    gate = _mixture(
        dims,
        probability=probability,
        scale=scale,
        core_seed=_seed(
            master_seed,
            profile,
            shape,
            sample_index,
            group_index,
            "activation/gate_core",
        ),
        tail_seed=_seed(
            master_seed,
            profile,
            shape,
            sample_index,
            group_index,
            "activation/gate_tail",
        ),
        mask_seed=_seed(
            master_seed,
            profile,
            shape,
            sample_index,
            group_index,
            "activation/gate_mask",
        ),
    )
    independent_up = _mixture(
        dims,
        probability=probability,
        scale=scale,
        core_seed=_seed(
            master_seed, profile, shape, sample_index, group_index, "activation/up_core"
        ),
        tail_seed=_seed(
            master_seed, profile, shape, sample_index, group_index, "activation/up_tail"
        ),
        mask_seed=_seed(
            master_seed, profile, shape, sample_index, group_index, "activation/up_mask"
        ),
    )
    # Gate and up are the two independent pre-activations; the multiplicative
    # SwiGLU output SiLU(g)*u is what the down projection actually consumes.
    return F.silu(gate) * independent_up


def _generate_activation(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
    group_index: int,
) -> torch.Tensor:
    kind = profile["generator"]["kind"]
    if kind == "rmsnorm_persistent_channels":
        return _persistent_rmsnorm_row(
            profile,
            shape,
            master_seed=master_seed,
            sample_index=sample_index,
            group_index=group_index,
        )
    if kind == "post_swiglu_independent_mixture":
        return _post_swiglu_row(
            profile,
            shape,
            master_seed=master_seed,
            sample_index=sample_index,
            group_index=group_index,
        )
    raise GroupedGemmContractError(
        f"{profile['input_id']}: unsupported generator {kind}"
    )


def _expert_weight(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
    group_index: int,
    operator_role: str,
) -> torch.Tensor:
    k, n = int(shape["k"]), int(shape["n"])
    seed = _seed(
        master_seed,
        profile,
        shape,
        sample_index,
        group_index,
        f"weight/{operator_role}",
    )
    half_range = math.sqrt(3.0 / k)
    return (2.0 * _rand((k, n), seed) - 1.0) * half_range


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    shape_override: tuple[int, int, int] | None = None,
) -> GroupedGemmInstance:
    """Generate the public per-active-group ``A_e``/``B_e`` tensors on target.

    Each active group yields the operator roles listed by the manifest.  G01's
    one routed hidden row is shared by all experts and by gate/up, while every
    expert-role pair owns an independent fixed weight.  G02 directly generates
    one expert-specific post-SwiGLU row for each down projection.
    """

    profile = _input_row(manifest, input_id)
    original_shape = _shape_row(profile, shape_id)
    _require(
        0 <= sample_index < original_shape["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )
    if shape_override is None:
        shape: Mapping[str, Any] = original_shape
    else:
        _require(
            type(shape_override) is tuple
            and len(shape_override) == 3
            and all(type(value) is int and value > 0 for value in shape_override),
            "shape_override must be a positive (M,K,N) tuple",
        )
        shape = dict(
            original_shape,
            m=shape_override[0],
            k=shape_override[1],
            n=shape_override[2],
        )

    dtype = _DTYPES[profile["dtype"]]
    target = torch.device(device)
    experts: list[GroupedGemmExpert] = []
    shared_a: torch.Tensor | None = None
    if input_id == "MM-G01":
        shared_activation = _generate_activation(
            profile,
            shape,
            master_seed=master_seed,
            sample_index=sample_index,
            group_index=0,
        )
        shared_a = shared_activation.to(dtype=dtype).contiguous().to(device=target)
    for group_index in active_group_indices(profile):
        activation = None
        if shared_a is None:
            activation = _generate_activation(
                profile,
                shape,
                master_seed=master_seed,
                sample_index=sample_index,
                group_index=group_index,
            )
        for operator_role in profile["operator_roles"]:
            a = (
                shared_a
                if shared_a is not None
                else activation.to(dtype=dtype).contiguous().to(device=target)
            )
            weight = _expert_weight(
                profile,
                shape,
                master_seed=master_seed,
                sample_index=sample_index,
                group_index=group_index,
                operator_role=operator_role,
            )
            b = weight.to(dtype=dtype).contiguous().to(device=target)
            expert = GroupedGemmExpert(
                input_id, shape_id, sample_index, group_index, operator_role, a, b
            )
            _require(
                expert.shape == (int(shape["m"]), int(shape["k"]), int(shape["n"])),
                f"{input_id}/{shape_id}: expert {group_index}/{operator_role} shape mismatch",
            )
            _require(
                torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),
                f"{input_id}/{shape_id}: expert {group_index}/{operator_role} nonfinite operand",
            )
            experts.append(expert)

    _require(
        len(experts) == _NUM_EXPERTS_PER_TOK * len(profile["operator_roles"]),
        f"{input_id}/{shape_id}: expert-role product count drift",
    )
    return GroupedGemmInstance(input_id, shape_id, sample_index, tuple(experts))
