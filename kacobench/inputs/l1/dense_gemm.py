# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the frozen KACo L1 ``dense_gemm`` inputs.

This module never imports a model implementation or loads a checkpoint.  Pinned
L3 artifacts provide shape/dtype provenance in the manifest; the code directly
generates the public A and B operands.  All random components use independently
derived seeds so generator output is insensitive to unrelated draw order.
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


class DenseGemmContractError(ValueError):
    """The dense_gemm manifest, materialized input, or result violates contract."""


@dataclass(frozen=True)
class DenseGemmInstance:
    """One evaluator-owned numerical reroll at one public input's concrete shape."""

    input_id: str
    shape_id: str
    sample_index: int
    a: torch.Tensor
    b: torch.Tensor

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.a.shape[0]), int(self.a.shape[1]), int(self.b.shape[1]))


_require = partial(_common.require, error=DenseGemmContractError)


_input_row = partial(
    _common.input_row, error=DenseGemmContractError, label="dense_gemm input_id"
)


_shape_row = partial(_common.shape_row, error=DenseGemmContractError)


# Public per-module name; raises this module's contract error.
derive_component_seed = partial(
    _common.derive_component_seed, error=DenseGemmContractError
)


def _persistent_rmsnorm_activation(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["generator"]
    m, k = int(shape["m"]), int(shape["k"])
    innovations = _randn(
        (m, k),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/innovations"
        ),
    )
    # Rows are independent.  Persistent outlier CHANNELS are paper-backed;
    # adding an unsupported token-to-token correlation would change the scene.
    activation = innovations

    outlier_count = int(params["outlier_channels"])
    _require(outlier_count < k, f"{input_id}: outlier channel count must be below K")
    index_seed = derive_component_seed(
        master_seed, input_id, shape_id, sample_index, "activation/outlier_indices"
    )
    indices = torch.randperm(k, generator=_generator(index_seed), device="cpu")[
        :outlier_count
    ]
    gain_seed = derive_component_seed(
        master_seed, input_id, shape_id, sample_index, "activation/outlier_gains"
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


def _post_gelu_activation(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["generator"]
    dims = (int(shape["m"]), int(shape["k"]))
    core = _randn(
        dims,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/pre_gelu_core"
        ),
    )
    tail = float(params["tail_scale"]) * _randn(
        dims,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/pre_gelu_tail"
        ),
    )
    mask = _rand(
        dims,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/pre_gelu_mask"
        ),
    ) < float(params["tail_probability"])
    preactivation = torch.where(mask, tail, core)
    return F.gelu(preactivation, approximate=str(params["gelu_approximation"]))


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


def _post_swiglu_activation(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["generator"]
    dims = (int(shape["m"]), int(shape["k"]))
    probability, scale = float(params["tail_probability"]), float(params["tail_scale"])
    gate = _mixture(
        dims,
        probability=probability,
        scale=scale,
        core_seed=derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/gate_core"
        ),
        tail_seed=derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/gate_tail"
        ),
        mask_seed=derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/gate_mask"
        ),
    )
    independent_up = _mixture(
        dims,
        probability=probability,
        scale=scale,
        core_seed=derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/up_core"
        ),
        tail_seed=derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/up_tail"
        ),
        mask_seed=derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "activation/up_mask"
        ),
    )
    return F.silu(gate) * independent_up


def _ordinary_dense_weight(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    k, n = int(shape["k"]), int(shape["n"])
    seed = derive_component_seed(
        master_seed, input_id, shape_id, sample_index, "weight"
    )
    if profile["weight"]["kind"] == "iid_normal_dense":
        return _randn((k, n), seed) * (1.0 / math.sqrt(k))
    half_range = math.sqrt(3.0 / k)
    return (2.0 * _rand((k, n), seed) - 1.0) * half_range


def _activation_profile_for_shape(
    profile: Mapping[str, Any], shape: Mapping[str, Any]
) -> Mapping[str, Any]:
    if profile["generator"]["kind"] == "rmsnorm_persistent_channels" and int(
        profile["generator"]["outlier_channels"]
    ) >= int(shape["k"]):
        # Contract tests may shrink K below the scoring outlier count while
        # preserving a small persistent subset.
        return dict(
            profile,
            generator=dict(
                profile["generator"], outlier_channels=max(1, int(shape["k"]) // 16)
            ),
        )
    return profile


def _generate_activation(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    profile = _activation_profile_for_shape(profile, shape)
    kind = profile["generator"]["kind"]
    if kind == "rmsnorm_persistent_channels":
        return _persistent_rmsnorm_activation(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
    if kind == "post_gelu_gaussian_mixture":
        return _post_gelu_activation(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
    if kind == "post_swiglu_independent_mixture":
        return _post_swiglu_activation(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
    raise DenseGemmContractError(f"{profile['input_id']}: unsupported generator {kind}")


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    shape_override: tuple[int, int, int] | None = None,
) -> DenseGemmInstance:
    """Generate public A/B tensors and place them on the target before timing.

    ``shape_override`` exists only for dimension-reduced contract/CPU tests.  A
    scoring runner must leave it as ``None``.
    """

    profile = _input_row(manifest, input_id)
    original_shape = _shape_row(profile, shape_id)
    _require(
        0 <= sample_index < original_shape["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )
    shape: Mapping[str, Any]
    if shape_override is None:
        shape = original_shape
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

    activation = _generate_activation(
        profile, shape, master_seed=master_seed, sample_index=sample_index
    )

    weight = _ordinary_dense_weight(
        profile, shape, master_seed=master_seed, sample_index=sample_index
    )
    dtype = _DTYPES[profile["dtype"]]
    target = torch.device(device)
    a = activation.to(dtype=dtype).contiguous().to(device=target)
    b = weight.to(dtype=dtype).contiguous().to(device=target)
    instance = DenseGemmInstance(input_id, shape_id, sample_index, a, b)
    _require(
        instance.shape == (int(shape["m"]), int(shape["k"]), int(shape["n"])),
        f"{input_id}/{shape_id}: materialized shape mismatch",
    )
    _require(
        torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),
        f"{input_id}/{shape_id}: nonfinite generated operand",
    )
    return instance
