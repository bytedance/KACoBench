# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the KACo L1 ``elementwise_vector_state_recurrence`` inputs.

Public case: **Elementwise Vector-State Recurrence** (Mamba-1 selective SSM).
Per channel ``d`` and state index ``n`` the diagonal recurrence is::

    h_t[d, n] = a_t[d, n] * h_{t-1}[d, n] + u_t[d] * B_t[n]
    y_t[d]    = sum_n C_t[n] * h_t[d, n] + D[d] * x_t[d]

This module never loads a checkpoint or runs a model.  Pinned L3 artifacts give
shape/dtype provenance; the code directly generates discretized boundary
operands. A sequence input exposes an exact zero incoming state plus the full
scored operand trajectory. A single-step input evolves only its unscored warm-up
prefix and exposes the causal incoming state plus current operands. Neither path
evaluates scored work or stores output/final state.

Scope: answer-free input and causal warm-up materialization only. Scoring, timing,
accuracy, aggregation, candidate APIs, and GPU execution are out of scope.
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
class ElementwiseRecurrenceInstance:
    """One answer-free scored trajectory or current step.

    ``operands`` contains exactly ``scored_steps`` boundary rows.
    ``incoming_state`` is zero when ``warmup_len=0`` or is produced by the same
    recurrence over the unscored prefix. No scored output/state is materialized.
    """

    input_id: str
    shape_id: str
    sample_index: int
    warmup_len: int
    scored_steps: int
    operands: dict[str, torch.Tensor]
    incoming_state: torch.Tensor

    @property
    def d_inner(self) -> int:
        return int(self.operands["a"].shape[1])

    @property
    def d_state(self) -> int:
        return int(self.operands["a"].shape[2])


_input_row = partial(
    _common.input_row, error=RecurrentContractError, label="elementwise input_id"
)


_shape_row = partial(_common.shape_row, error=RecurrentContractError)


def generate_operands(
    master_seed: int,
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    seq_len: int,
    d_inner: int,
    d_state: int,
) -> dict[str, torch.Tensor]:
    """Draw the whole-sequence discretized operands for one trajectory.

    Each operand block is drawn once with its own labeled seed, so drawing the
    single-step and sequence trajectories from the same coordinate produces the
    same underlying steps.  The construction mirrors the discretized quantities
    consumed by ``selective_scan_ref``:

    * ``delta_t = softplus(dt_raw + dt_bias) > 0`` is the per-channel timestep;
    * ``A[d, n] = -(n + 1)`` is the S4D-real initialization, so
      ``a_t = exp(delta_t * A)`` lies in ``(0, 1)`` and decays with ``n``;
    * ``u_t = delta_t * x_t`` is the discretized input drive that also feeds the
      ``D`` skip through the shared ``x_t``;
    * ``B_t`` / ``C_t`` are single ``d_state`` vectors broadcast over channels.
    """

    spec = {"input_id": input_id, "shape_id": shape_id, "sample_index": sample_index}

    # A is the static, per-(channel,state) S4D-real init; broadcast over channels.
    state_index = torch.arange(1, d_state + 1, dtype=torch.float32)
    a_negative = -state_index.reshape(1, 1, d_state).expand(seq_len, d_inner, d_state)

    # Selective per-channel timestep: softplus keeps delta strictly positive.
    dt_raw = common.randn((seq_len, d_inner), _seed(master_seed, spec, "delta/raw"))
    dt_bias = common.randn((1, d_inner), _seed(master_seed, spec, "delta/bias")) - 4.0
    delta = common.softplus(dt_raw + dt_bias)

    a = torch.exp(delta.unsqueeze(-1) * a_negative)

    x = common.randn((seq_len, d_inner), _seed(master_seed, spec, "x"))
    u = delta * x

    b = common.randn((seq_len, d_state), _seed(master_seed, spec, "B"))
    c = common.randn((seq_len, d_state), _seed(master_seed, spec, "C"))

    # D is a learned per-channel skip initialized to ones in the source; keep it
    # near one and time-invariant (drawn once, not per step).
    d = 1.0 + 0.1 * common.randn((d_inner,), _seed(master_seed, spec, "D"))

    return {"a": a, "u": u, "B": b, "C": c, "x": x, "D": d}


def materialize_warmup_state(
    operands: Mapping[str, torch.Tensor],
    warmup_len: int,
) -> torch.Tensor:
    """Evolve only the unscored prefix and return its final incoming state."""

    a = operands["a"]
    u = operands["u"]
    b = operands["B"]
    require(0 <= warmup_len <= a.shape[0], "warmup_len outside generated operands")
    state = torch.zeros((a.shape[1], a.shape[2]), dtype=torch.float32)
    for t in range(warmup_len):
        state = a[t] * state + u[t].unsqueeze(-1) * b[t].unsqueeze(0)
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
    d_inner: int,
    d_state: int,
) -> ElementwiseRecurrenceInstance:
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
    whole = generate_operands(
        master_seed,
        input_id,
        shape_id,
        sample_index,
        seq_len=int(seq_len),
        d_inner=int(d_inner),
        d_state=int(d_state),
    )
    incoming_state = materialize_warmup_state(whole, int(warmup_len))
    operands = {
        name: tensor if name == "D" else tensor[int(warmup_len) :]
        for name, tensor in whole.items()
    }
    instance = ElementwiseRecurrenceInstance(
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
) -> ElementwiseRecurrenceInstance:
    """Generate incoming state and scored operands for one READY instance.

    ``shape_override`` (keys ``seq_len``/``warmup_len``/``scored_steps``/
    ``d_inner``/``d_state``) exists only for dimension-reduced contract tests; a
    manifest-driven materializer leaves it ``None``.
    """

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
        d_inner=int(shape["d_inner"]),
        d_state=int(shape["d_state"]),
    )
