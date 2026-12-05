# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the KACo L1 ``direct_matrix_state_recurrence`` inputs.

Public case: **Direct Matrix-State Recurrence** (Mamba-2/SSD).  Per head ``h``
the matrix-state recurrence is::

    S_t^(h) = a_t^(h) * S_{t-1}^(h) + dt_t^(h) * outer(x_t^(h), B_t^(g(h)))
    y_t^(h) = S_t^(h) @ C_t^(g(h)) + D^(h) * x_t^(h)

The write is *direct*: its content is the current input ``x_t`` itself, not a
prediction read from the old state.  Per-head scalar decay, group-shared ``B``/
``C``, the direct outer-product write, and the per-head ``D`` skip are the
structural properties of this recurrence.

This module never loads a checkpoint or runs a model.  Pinned Granite-4.0-H-350M
artifacts give shape/dtype provenance; the code directly generates discretized
operands at the recurrent boundary. A sequence profile exposes zero incoming
state plus its full scored operand trajectory. A single-step profile evolves
only the unscored prefix, then exposes its causal incoming state and current
operands. Neither path evaluates scored work or stores output/final state.

Scope: answer-free input and causal warm-up materialization only. Scoring,
timing, accuracy, aggregation, candidate APIs, and GPU execution are out of
scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

import torch

from kacobench.inputs.l1 import _common, _recurrent_common as common
from kacobench.inputs.l1._recurrent_common import (
    RecurrentContractError,
    require,
    spec_seed as _seed,
    require_finite as _require_finite,
)


@dataclass(frozen=True)
class DirectMatrixRecurrenceInstance:
    """One answer-free scored trajectory or current step.

    ``operands`` contains exactly ``scored_steps`` boundary rows. Incoming state
    is exact zero for a reset sequence or the same-recurrence warm-up result.
    """

    input_id: str
    shape_id: str
    sample_index: int
    warmup_len: int
    scored_steps: int
    operands: dict[str, torch.Tensor]
    incoming_state: torch.Tensor

    @property
    def num_heads(self) -> int:
        return int(self.operands["a"].shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.operands["x"].shape[2])

    @property
    def state_size(self) -> int:
        return int(self.operands["B"].shape[2])

    @property
    def num_groups(self) -> int:
        return int(self.operands["B"].shape[1])


_input_row = partial(
    _common.input_row, error=RecurrentContractError, label="direct matrix input_id"
)


_shape_row = partial(_common.shape_row, error=RecurrentContractError)


def generate_operands(
    master_seed: int,
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    state_size: int,
    num_groups: int,
) -> dict[str, torch.Tensor]:
    """Draw the whole-sequence discretized operands for one matrix-state trajectory.

    Mirrors the quantities consumed by ``mamba2_selective_state_update``:

    * ``dt = softplus(dt_raw + dt_bias) > 0`` is the per-head timestep;
    * ``A^(h) = -(h+1)`` (the ``A=arange(1,n_heads+1)``/``A_log=log(A)`` init),
      so ``a_t = exp(dt*A)`` is a per-head scalar in ``(0,1)``;
    * ``x_t`` is the per-head ``head_dim`` input that drives the outer-product
      write and the ``D`` skip;
    * ``B_t``/``C_t`` are group-shared ``state_size`` vectors (``num_groups=1``
      shares one ``B`` and one ``C`` across all heads per step).
    """

    spec = {"input_id": input_id, "shape_id": shape_id, "sample_index": sample_index}

    a_negative = -torch.arange(1, num_heads + 1, dtype=torch.float32).reshape(
        1, num_heads
    )
    dt_raw = common.randn((seq_len, num_heads), _seed(master_seed, spec, "dt/raw"))
    dt_bias = common.randn((1, num_heads), _seed(master_seed, spec, "dt/bias")) - 4.0
    dt = common.softplus(dt_raw + dt_bias)
    a = torch.exp(dt * a_negative)

    x = common.randn((seq_len, num_heads, head_dim), _seed(master_seed, spec, "x"))
    b = common.randn((seq_len, num_groups, state_size), _seed(master_seed, spec, "B"))
    c = common.randn((seq_len, num_groups, state_size), _seed(master_seed, spec, "C"))

    # D is a learned per-head scalar skip initialized to ones; keep near one and
    # time-invariant (drawn once).
    d = 1.0 + 0.1 * common.randn((num_heads,), _seed(master_seed, spec, "D"))

    return {"a": a, "dt": dt, "x": x, "B": b, "C": c, "D": d}


def _head_group_index(num_heads: int, num_groups: int) -> torch.Tensor:
    heads_per_group = num_heads // num_groups
    return torch.arange(num_heads) // heads_per_group


def materialize_warmup_state(
    operands: Mapping[str, torch.Tensor],
    warmup_len: int,
) -> torch.Tensor:
    """Evolve only the unscored prefix and return its final incoming state."""

    a = operands["a"]
    dt = operands["dt"]
    x = operands["x"]
    b = operands["B"]
    require(0 <= warmup_len <= a.shape[0], "warmup_len outside generated operands")
    _, num_heads = a.shape
    head_dim = x.shape[2]
    num_groups, state_size = b.shape[1], b.shape[2]
    group_of_head = _head_group_index(num_heads, num_groups)

    state = torch.zeros((num_heads, head_dim, state_size), dtype=torch.float32)
    for t in range(warmup_len):
        b_h = b[t][group_of_head]  # [num_heads, state_size] group-shared broadcast
        # dB = dt * B (per head); dBx = dB * x -> direct outer product of x and B.
        d_b = (dt[t].unsqueeze(-1) * b_h).unsqueeze(1)  # [num_heads, 1, state_size]
        d_bx = d_b * x[t].unsqueeze(-1)  # [num_heads, head_dim, state_size]
        state = a[t].reshape(num_heads, 1, 1) * state + d_bx
    return state


def _build_instance(
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    seq_len: int,
    warmup_len: int,
    scored_steps: int,
    num_heads: int,
    head_dim: int,
    state_size: int,
    num_groups: int,
) -> DirectMatrixRecurrenceInstance:
    """Generate one answer-free sequence/current-step input at explicit dimensions."""

    require(
        seq_len == warmup_len + scored_steps,
        f"{input_id}: seq_len must equal warmup_len + scored_steps",
    )
    require(
        (warmup_len == 0 and scored_steps > 0)
        or (warmup_len > 0 and scored_steps == 1),
        f"{input_id}: expected a zero-state sequence or warm-up-backed single step",
    )
    require(
        num_heads % num_groups == 0, f"{input_id}: num_heads must divide by num_groups"
    )
    whole = generate_operands(
        master_seed,
        input_id,
        shape_id,
        sample_index,
        seq_len=int(seq_len),
        num_heads=int(num_heads),
        head_dim=int(head_dim),
        state_size=int(state_size),
        num_groups=int(num_groups),
    )
    incoming_state = materialize_warmup_state(whole, int(warmup_len))
    operands = {
        name: tensor if name == "D" else tensor[int(warmup_len) :]
        for name, tensor in whole.items()
    }
    instance = DirectMatrixRecurrenceInstance(
        input_id=input_id,
        shape_id=shape_id,
        sample_index=sample_index,
        warmup_len=int(warmup_len),
        scored_steps=int(scored_steps),
        operands=operands,
        incoming_state=incoming_state,
    )
    _require_finite(instance)
    return instance


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    shape_override: Mapping[str, int] | None = None,
) -> DirectMatrixRecurrenceInstance:
    """Generate incoming state and scored operands for one READY instance."""

    profile = _input_row(manifest, input_id)
    require(
        profile.get("materialization_status") == "READY",
        f"{input_id}: input is BLOCKED (no frozen length provenance); cannot materialize an instance",
    )
    shape = dict(_shape_row(profile, shape_id))
    require(
        0 <= sample_index < shape["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )
    if shape_override is not None:
        shape.update({key: int(value) for key, value in shape_override.items()})
        require(
            shape["seq_len"] == shape["warmup_len"] + shape["scored_steps"],
            "shape_override must keep seq_len = warmup_len + scored_steps",
        )
        require(
            shape["num_heads"] % shape["num_groups"] == 0,
            "override heads must divide by groups",
        )
        require(
            (shape["warmup_len"] == 0 and shape["scored_steps"] > 0)
            or (shape["warmup_len"] > 0 and shape["scored_steps"] == 1),
            "override must keep a zero-state sequence or warm-up-backed single step",
        )

    return _build_instance(
        input_id,
        shape_id,
        sample_index,
        master_seed=master_seed,
        seq_len=int(shape["seq_len"]),
        warmup_len=int(shape["warmup_len"]),
        scored_steps=int(shape["scored_steps"]),
        num_heads=int(shape["num_heads"]),
        head_dim=int(shape["head_dim"]),
        state_size=int(shape["state_size"]),
        num_groups=int(shape["num_groups"]),
    )
