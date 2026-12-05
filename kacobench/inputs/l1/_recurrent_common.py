# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared primitives for the KACo L1 Recurrent Computation input materializers.

The three recurrent logical cases -- ``elementwise_vector_state_recurrence``
(Mamba-1), ``direct_matrix_state_recurrence`` (Mamba-2/SSD), and
``corrective_matrix_state_recurrence`` (gated DeltaNet) -- share a seed contract,
random-number helpers and a small set of exact operator transforms.
Each case module defines its operands and generates its incoming state.

Scope note: these modules materialize the *inputs* consumed at the recurrent L1
boundary and the recurrence trajectory needed to produce a causally consistent
incoming state.  Scoring, accuracy, timing, aggregation, candidate APIs, and GPU
execution are not fields or code paths in these authoring artifacts.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Mapping

import torch

from kacobench.inputs.l1 import _common
from kacobench.inputs.l1._common import generator as generator
from kacobench.inputs.l1._common import rand as rand
from kacobench.inputs.l1._common import randn as randn


class RecurrentContractError(ValueError):
    """A recurrent manifest, materialized operand, or trajectory violates contract."""


require = partial(_common.require, error=RecurrentContractError)
derive_component_seed = partial(
    _common.derive_component_seed, error=RecurrentContractError
)


def spec_seed(master_seed: int, spec: Mapping[str, Any], component: str) -> int:
    """Component seed at the ``(input_id, shape_id, sample_index)`` of ``spec``."""

    return derive_component_seed(
        master_seed, spec["input_id"], spec["shape_id"], spec["sample_index"], component
    )


def require_finite(instance: Any) -> None:
    """Every operand, then the incoming state, must be finite."""

    for name, tensor in instance.operands.items():
        require(
            bool(torch.isfinite(tensor).all().item()),
            f"{instance.input_id}: nonfinite operand {name}",
        )
    require(
        bool(torch.isfinite(instance.incoming_state).all().item()),
        f"{instance.input_id}: nonfinite incoming state",
    )


def softplus(value: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.softplus(value)


def l2_normalize(
    value: torch.Tensor, *, dim: int = -1, eps: float = 1e-6
) -> torch.Tensor:
    """Exact FLA/HF ``l2norm``: divide by ``sqrt(sum(x^2) + eps)`` along ``dim``.

    This matches ``modeling_qwen3_5.l2norm`` (eps inside the square root),
    which is the boundary-defining Q/K normalization for the corrective case.
    """

    return value / torch.sqrt(value.square().sum(dim=dim, keepdim=True) + eps)
