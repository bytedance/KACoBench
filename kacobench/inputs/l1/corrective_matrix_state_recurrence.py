# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Answer-free inputs for L1 corrective matrix-state recurrence.

Per head the public recurrence is::

    Stilde = alpha * S_prev
    p      = Stilde.T @ k
    e      = v - p
    S      = Stilde + beta * outer(k, e)
    y      = S.T @ (q / sqrt(d_k))

The materializer directly generates the public q/k/v/alpha/beta boundary.  A
zero-state sequence exposes all scored operands with an exact-zero incoming
state.  A current-step profile runs only the same recurrence over its unscored
warm-up prefix and exposes the resulting state plus one current operand set.  It
never executes scored work or stores outputs/final state.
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
)


_L2NORM_EPS = 1e-6


@dataclass(frozen=True)
class CorrectiveRecurrenceInstance:
    input_id: str
    shape_id: str
    sample_index: int
    warmup_len: int
    scored_steps: int
    operands: dict[str, torch.Tensor]
    incoming_state: torch.Tensor

    @property
    def num_heads(self) -> int:
        return int(self.operands["q"].shape[1])

    @property
    def key_head_dim(self) -> int:
        return int(self.operands["q"].shape[2])

    @property
    def value_head_dim(self) -> int:
        return int(self.operands["v"].shape[2])


def _validate_shape(input_id: str, shape: Mapping[str, Any]) -> None:
    fields = (
        "seq_len",
        "warmup_len",
        "scored_steps",
        "num_v_heads",
        "num_k_heads",
        "key_head_dim",
        "value_head_dim",
        "numeric_samples",
    )
    for field in fields:
        require(
            type(shape.get(field)) is int and shape[field] >= 0,
            f"{input_id}: invalid {field}",
        )
    require(
        shape["numeric_samples"] > 0, f"{input_id}: numeric_samples must be positive"
    )
    require(
        shape["num_v_heads"] == shape["num_k_heads"] > 0,
        f"{input_id}: this Qwen scene requires equal positive key/value heads",
    )
    require(
        shape["key_head_dim"] > 0 and shape["value_head_dim"] > 0,
        f"{input_id}: head dimensions must be positive",
    )
    require(
        shape["seq_len"] == shape["warmup_len"] + shape["scored_steps"],
        f"{input_id}: seq_len must equal warmup_len + scored_steps",
    )


_input_row = partial(
    _common.input_row, error=RecurrentContractError, label="corrective input_id"
)


_shape_row = partial(_common.shape_row, error=RecurrentContractError)


def generate_operands(
    master_seed: int,
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    seq_len: int,
    num_v_heads: int,
    num_k_heads: int,
    key_head_dim: int,
    value_head_dim: int,
) -> dict[str, torch.Tensor]:
    """Directly draw q/k/v/alpha/beta at the public recurrence boundary."""

    require(
        num_v_heads == num_k_heads,
        "corrective scene requires equal key/value head counts",
    )
    spec = {"input_id": input_id, "shape_id": shape_id, "sample_index": sample_index}
    q = common.l2_normalize(
        common.randn(
            (seq_len, num_v_heads, key_head_dim), _seed(master_seed, spec, "q")
        ),
        dim=-1,
        eps=_L2NORM_EPS,
    )
    k = common.l2_normalize(
        common.randn(
            (seq_len, num_k_heads, key_head_dim), _seed(master_seed, spec, "k")
        ),
        dim=-1,
        eps=_L2NORM_EPS,
    )
    v = common.randn(
        (seq_len, num_v_heads, value_head_dim), _seed(master_seed, spec, "v")
    )

    # Exact coefficient chain, with documented Qwen3.5 initialization choices.
    a_source = 0.01 + 15.99 * common.rand(
        (1, num_v_heads), _seed(master_seed, spec, "alpha/A")
    )
    a_raw = common.randn((seq_len, num_v_heads), _seed(master_seed, spec, "alpha/raw"))
    g = -a_source * common.softplus(a_raw + 1.0)
    alpha = torch.exp(g)
    beta = torch.sigmoid(
        common.randn((seq_len, num_v_heads), _seed(master_seed, spec, "beta/raw"))
    )
    return {"q": q, "k": k, "v": v, "alpha": alpha, "beta": beta}


def materialize_warmup_state(
    operands: Mapping[str, torch.Tensor], warmup_len: int
) -> torch.Tensor:
    """Run only the unscored corrective updates and return the causal state."""

    q, k, v = operands["q"], operands["k"], operands["v"]
    alpha, beta = operands["alpha"], operands["beta"]
    require(0 <= warmup_len <= q.shape[0], "warmup_len outside generated operands")
    state = torch.zeros((q.shape[1], q.shape[2], v.shape[2]), dtype=torch.float32)
    for t in range(warmup_len):
        decayed = alpha[t].reshape(-1, 1, 1) * state
        prediction = torch.einsum("hkv,hk->hv", decayed, k[t])
        error = v[t] - prediction
        state = decayed + beta[t].reshape(-1, 1, 1) * (
            k[t].unsqueeze(-1) * error.unsqueeze(-2)
        )
    return state


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    shape_override: Mapping[str, int] | None = None,
) -> CorrectiveRecurrenceInstance:
    profile = _input_row(manifest, input_id)
    shape = dict(_shape_row(profile, shape_id))
    require(
        0 <= sample_index < shape["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )
    if shape_override is not None:
        shape.update({key: int(value) for key, value in shape_override.items()})
        _validate_shape(input_id, shape)
        require(
            (shape["warmup_len"] == 0 and shape["scored_steps"] > 0)
            or (shape["warmup_len"] > 0 and shape["scored_steps"] == 1),
            "override must keep a zero-state sequence or warm-up-backed single step",
        )
    whole = generate_operands(
        master_seed,
        input_id,
        shape_id,
        sample_index,
        seq_len=shape["seq_len"],
        num_v_heads=shape["num_v_heads"],
        num_k_heads=shape["num_k_heads"],
        key_head_dim=shape["key_head_dim"],
        value_head_dim=shape["value_head_dim"],
    )
    incoming = materialize_warmup_state(whole, shape["warmup_len"])
    operands = {name: tensor[shape["warmup_len"] :] for name, tensor in whole.items()}
    instance = CorrectiveRecurrenceInstance(
        input_id,
        shape_id,
        sample_index,
        shape["warmup_len"],
        shape["scored_steps"],
        operands,
        incoming,
    )
    _require_finite(instance)
    return instance


def _require_finite(instance: CorrectiveRecurrenceInstance) -> None:
    require(
        bool(torch.isfinite(instance.incoming_state).all()),
        f"{instance.input_id}: nonfinite incoming state",
    )
    for name, tensor in instance.operands.items():
        require(
            bool(torch.isfinite(tensor).all()), f"{instance.input_id}: nonfinite {name}"
        )
