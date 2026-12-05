# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Private L1 references and score-contract primitives.

This evaluator-only module is intentionally outside the answer-free
``kacobench`` package copied into solver workspaces.  It consumes an already
materialized instance and computes the private
output of the public operator.  It does not load a checkpoint, regenerate a
warm-up, expose a seed, or provide a candidate/timing runner.

The public materializers keep their own structural contracts.  The small
dispatch below only connects those contracts to their corresponding private
operator formula.  In particular, recurrent instances already contain the
incoming state produced by their causal warm-up; the declared scored sequence
is evaluated here from that incoming state without rerunning or storing the
warm-up.  A single scored step is the degenerate length-one sequence.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch

from kacobench.inputs.l1 import (
    batched_gemm,
    dense_gemm,
    depthwise_convolution,
    grouped_gemm,
)
from kacobench.inputs.l1 import indexed_dot_product, indexed_sum, regular_convolution
from kacobench.inputs.l1 import corrective_matrix_state_recurrence
from kacobench.inputs.l1 import (
    direct_matrix_state_recurrence,
    elementwise_vector_state_recurrence,
)


class PrivateReferenceError(ValueError):
    """The private reference or its input/output contract is invalid."""


def _error(condition: bool, message: str) -> None:
    if not condition:
        raise PrivateReferenceError(message)


def _as_reference(tensor: torch.Tensor) -> torch.Tensor:
    _error(isinstance(tensor, torch.Tensor), "reference operands must be tensors")
    _error(
        bool(torch.isfinite(tensor).all().item()),
        "reference operand contains non-finite values",
    )
    return tensor.to(dtype=torch.float64)


def _reference_dense(instance: dense_gemm.DenseGemmInstance) -> torch.Tensor:
    return torch.matmul(_as_reference(instance.a), _as_reference(instance.b))


def _reference_batched(instance: batched_gemm.BatchedGemmInstance) -> torch.Tensor:
    left = _as_reference(instance.left)
    right = _as_reference(instance.logical_right_view())
    if instance.product == "qk_scores":
        return torch.bmm(left, right.transpose(1, 2))
    if instance.product == "pv_context":
        return torch.bmm(left, right)
    raise PrivateReferenceError(f"unsupported batched product {instance.product!r}")


def _reference_grouped(
    instance: grouped_gemm.GroupedGemmInstance,
) -> tuple[torch.Tensor, ...]:
    _error(bool(instance.experts), "grouped reference requires active experts")
    return tuple(
        torch.matmul(_as_reference(expert.a), _as_reference(expert.b))
        for expert in instance.experts
    )


def _reference_indexed_dot(
    instance: indexed_dot_product.IndexedDotProductInstance,
) -> tuple[torch.Tensor, ...]:
    q = _as_reference(instance.q)
    k = _as_reference(instance.k)
    outputs: list[torch.Tensor] = []
    for block in instance.blocks:
        query_rows = q[:, block.query_start : block.query_start + block.query_size, :]
        key_rows = k[:, block.key_start : block.key_start + block.key_size, :]
        outputs.append(torch.bmm(query_rows, key_rows.transpose(1, 2)))
    return tuple(outputs)


def _reference_octo(instance: indexed_sum.OctoAggregationInstance) -> torch.Tensor:
    weights = _as_reference(instance.weights)
    values = _as_reference(instance.values)
    offsets = (
        instance.destination_offsets.detach()
        .to(device="cpu", dtype=torch.long)
        .tolist()
    )
    source_indices = instance.source_indices.detach().to(
        device=values.device, dtype=torch.long
    )
    output = torch.empty(
        (instance.num_heads, instance.num_tokens, instance.head_dim),
        dtype=torch.float64,
        device=values.device,
    )
    for destination in range(instance.num_tokens):
        lo, hi = offsets[destination], offsets[destination + 1]
        _error(hi > lo, f"IX-S01 destination {destination} has no source rows")
        source = source_indices[lo:hi]
        output[:, destination, :] = torch.einsum(
            "hf,hfd->hd", weights[:, lo:hi], values.index_select(1, source)
        )
    return output


def _reference_routed(instance: indexed_sum.RoutedAggregationInstance) -> torch.Tensor:
    weights = _as_reference(instance.weights)
    values = _as_reference(instance.values)
    return (weights.unsqueeze(-1) * values).sum(dim=1)


def _reference_regular(
    instance: regular_convolution.RegularConvInstance,
) -> torch.Tensor:
    return regular_convolution.regular_conv_apply(
        _as_reference(instance.x),
        _as_reference(instance.weight),
        None if instance.bias is None else _as_reference(instance.bias),
        instance.conv_spec,
        instance.spatial_rank,
    )


def _reference_depthwise(
    instance: depthwise_convolution.DepthwiseConvInstance,
) -> torch.Tensor:
    return depthwise_convolution.depthwise_conv_apply(
        _as_reference(instance.x),
        _as_reference(instance.weight),
        None if instance.bias is None else _as_reference(instance.bias),
        instance.conv_spec,
        instance.spatial_rank,
    )


def _elementwise_sequence(
    operands: Mapping[str, torch.Tensor],
    incoming: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Evaluate the Mamba-1 diagonal recurrence over a declared scored sequence.

    ``operands`` carries ``T = scored_steps`` boundary rows (``T == 1`` is the
    degenerate single-step regime).  The recurrence is evaluated causally from
    ``incoming``; ``output`` stacks the per-step ``y_t`` over ``T`` and
    ``new_state`` is the state after the final scored step.
    """

    operands = {name: _as_reference(value) for name, value in operands.items()}
    incoming = _as_reference(incoming)
    steps = int(operands["a"].shape[0])
    _error(steps >= 1, "elementwise reference needs at least one scored step")
    d = operands["D"]
    state = incoming
    outputs: list[torch.Tensor] = []
    for t in range(steps):
        state = operands["a"][t] * state
        state = state + operands["u"][t].unsqueeze(-1) * operands["B"][t].unsqueeze(0)
        y = torch.einsum("dn,n->d", state, operands["C"][t])
        outputs.append(y + d * operands["x"][t])
    return {"output": torch.stack(outputs, dim=0), "new_state": state}


def _reference_elementwise(
    instance: elementwise_vector_state_recurrence.ElementwiseRecurrenceInstance,
) -> dict[str, torch.Tensor]:
    _error(
        int(instance.scored_steps) == int(instance.operands["a"].shape[0]),
        "elementwise operand rows must match declared scored_steps",
    )
    return _elementwise_sequence(instance.operands, instance.incoming_state)


def _direct_sequence(
    operands: Mapping[str, torch.Tensor],
    incoming: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Evaluate the Mamba-2/SSD matrix-state recurrence over a scored sequence.

    ``operands`` carries ``T = scored_steps`` boundary rows.  The per-head scalar
    decay, group-shared ``B``/``C``, direct outer-product write, and per-head
    ``D`` skip are applied causally from ``incoming``; ``output`` stacks ``y_t``
    over ``T`` and ``new_state`` is the state after the final scored step.
    """

    operands = {name: _as_reference(value) for name, value in operands.items()}
    incoming = _as_reference(incoming)
    steps = int(operands["a"].shape[0])
    _error(steps >= 1, "direct-matrix reference needs at least one scored step")
    heads = int(operands["a"].shape[1])
    groups = int(operands["B"].shape[1])
    _error(heads % groups == 0, "direct-matrix head/group geometry is invalid")
    group_of_head = torch.arange(heads, device=incoming.device) // (heads // groups)
    d = operands["D"].reshape(heads, 1)
    state = incoming
    outputs: list[torch.Tensor] = []
    for t in range(steps):
        b_head = operands["B"][t].index_select(0, group_of_head)
        c_head = operands["C"][t].index_select(0, group_of_head)
        state = operands["a"][t].reshape(heads, 1, 1) * state
        state = state + operands["dt"][t].reshape(heads, 1, 1) * operands["x"][
            t
        ].unsqueeze(-1) * b_head.unsqueeze(1)
        y = torch.einsum("hds,hs->hd", state, c_head)
        outputs.append(y + d * operands["x"][t])
    return {"output": torch.stack(outputs, dim=0), "new_state": state}


def _reference_direct(
    instance: direct_matrix_state_recurrence.DirectMatrixRecurrenceInstance,
) -> dict[str, torch.Tensor]:
    _error(
        int(instance.scored_steps) == int(instance.operands["a"].shape[0]),
        "direct-matrix operand rows must match declared scored_steps",
    )
    return _direct_sequence(instance.operands, instance.incoming_state)


def _corrective_sequence(
    operands: Mapping[str, torch.Tensor],
    incoming: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Evaluate the gated DeltaNet corrective recurrence over a scored sequence.

    Follows the public formula and its declared update order exactly, per head
    ``h`` with state ``S[h]`` of shape ``[key_head_dim, value_head_dim]``::

        Stilde = alpha_t * S_{t-1}            # decay (per-head scalar)
        p      = Stilde^T @ k_t               # prediction  -> [value_head_dim]
        e      = v_t - p                      # error
        S_t    = Stilde + beta_t * outer(k_t, e)   # corrective write
        y_t    = S_t^T @ (q_t / sqrt(d_k))    # query output

    ``operands`` carries ``T = scored_steps`` boundary rows (``T == 1`` is the
    degenerate single-step regime).  The recurrence is evaluated causally from
    ``incoming``; ``output`` stacks ``y_t`` over ``T`` and ``new_state`` is the
    state after the final scored step.  ``q``/``k`` are already L2-normalized at
    the boundary; the ``1/sqrt(d_k)`` query read is applied here.
    """

    operands = {name: _as_reference(value) for name, value in operands.items()}
    incoming = _as_reference(incoming)
    q, k, v = operands["q"], operands["k"], operands["v"]
    alpha, beta = operands["alpha"], operands["beta"]
    steps = int(q.shape[0])
    _error(steps >= 1, "corrective reference needs at least one scored step")
    key_head_dim = int(q.shape[2])
    _error(key_head_dim > 0, "corrective key head dim must be positive")
    scale = 1.0 / math.sqrt(key_head_dim)
    state = incoming
    outputs: list[torch.Tensor] = []
    for t in range(steps):
        decayed = alpha[t].reshape(-1, 1, 1) * state
        prediction = torch.einsum("hkv,hk->hv", decayed, k[t])
        error = v[t] - prediction
        state = decayed + beta[t].reshape(-1, 1, 1) * (
            k[t].unsqueeze(-1) * error.unsqueeze(-2)
        )
        outputs.append(torch.einsum("hkv,hk->hv", state, q[t] * scale))
    return {"output": torch.stack(outputs, dim=0), "new_state": state}


def _reference_corrective(
    instance: corrective_matrix_state_recurrence.CorrectiveRecurrenceInstance,
) -> dict[str, torch.Tensor]:
    _error(
        int(instance.scored_steps) == int(instance.operands["q"].shape[0]),
        "corrective operand rows must match declared scored_steps",
    )
    return _corrective_sequence(instance.operands, instance.incoming_state)


def compute_private_reference(instance: Any) -> Any:
    """Compute one private reference from a materialized READY instance.

    The return type mirrors the public relation: tensors for ordinary products
    and convolutions, and tuples of tensors for grouped/block-selected products.
    """

    with torch.inference_mode():
        if isinstance(instance, dense_gemm.DenseGemmInstance):
            result = _reference_dense(instance)
        elif isinstance(instance, batched_gemm.BatchedGemmInstance):
            result = _reference_batched(instance)
        elif isinstance(instance, grouped_gemm.GroupedGemmInstance):
            result = _reference_grouped(instance)
        elif isinstance(instance, indexed_dot_product.IndexedDotProductInstance):
            result = _reference_indexed_dot(instance)
        elif isinstance(instance, indexed_sum.OctoAggregationInstance):
            result = _reference_octo(instance)
        elif isinstance(instance, indexed_sum.RoutedAggregationInstance):
            result = _reference_routed(instance)
        elif isinstance(instance, regular_convolution.RegularConvInstance):
            result = _reference_regular(instance)
        elif isinstance(instance, depthwise_convolution.DepthwiseConvInstance):
            result = _reference_depthwise(instance)
        elif isinstance(
            instance, elementwise_vector_state_recurrence.ElementwiseRecurrenceInstance
        ):
            result = _reference_elementwise(instance)
        elif isinstance(
            instance, direct_matrix_state_recurrence.DirectMatrixRecurrenceInstance
        ):
            result = _reference_direct(instance)
        elif isinstance(
            instance, corrective_matrix_state_recurrence.CorrectiveRecurrenceInstance
        ):
            result = _reference_corrective(instance)
        else:
            raise PrivateReferenceError(
                f"no private reference for {type(instance).__name__}"
            )
    for tensor in _iter_tensors(result):
        _error(
            tensor.dtype == torch.float64, "private reference must use float64 output"
        )
        _error(
            bool(torch.isfinite(tensor).all().item()),
            "private reference produced non-finite output",
        )
    return result


def _iter_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for key in sorted(value):
            yield from _iter_tensors(value[key])
    elif isinstance(value, (tuple, list)):
        for nested in value:
            yield from _iter_tensors(nested)
    else:
        raise PrivateReferenceError(
            f"reference contains unsupported value {type(value).__name__}"
        )


def _structure(value: Any) -> tuple[Any, ...]:
    if isinstance(value, torch.Tensor):
        return (("tensor", tuple(value.shape)),)
    if isinstance(value, Mapping):
        return (
            ("mapping", tuple((key, _structure(value[key])) for key in sorted(value))),
        )
    if isinstance(value, (tuple, list)):
        return (("sequence", tuple(_structure(nested) for nested in value)),)
    raise PrivateReferenceError(f"unsupported output value {type(value).__name__}")


def check_accuracy_contract(
    candidate: Any,
    reference: Any,
    instance: Any,
    *,
    accuracy_mode: str | None = None,
    relative_l2_max: float,
    expose_metrics: bool = True,
) -> dict[str, Any]:
    """Compare one candidate output using relative-L2 as the sole quality metric."""

    reference_structure = _structure(reference)
    try:
        candidate_structure = _structure(candidate)
    except PrivateReferenceError:
        candidate_structure = None
    structural = candidate_structure == reference_structure
    if not structural:
        return {
            "passed": False,
            "structural": False,
            "metrics": {},
            "metric_checks": {},
        }
    candidate_tensors = list(_iter_tensors(candidate))
    finite = all(
        bool(torch.isfinite(tensor).all().item()) for tensor in candidate_tensors
    )
    real_floating = all(
        tensor.is_floating_point() and not tensor.is_complex()
        for tensor in candidate_tensors
    )
    if not finite or not real_floating:
        return {
            "passed": False,
            "structural": True,
            "metrics": {},
            "metric_checks": {"finite": finite, "real_floating_dtype": real_floating},
        }
    candidate_flat = torch.cat(
        [tensor.to(dtype=torch.float64).reshape(-1) for tensor in candidate_tensors]
    )
    reference_flat = torch.cat(
        [_as_reference(t).reshape(-1) for t in _iter_tensors(reference)]
    )
    delta = candidate_flat - reference_flat
    ref_norm = torch.linalg.vector_norm(reference_flat).clamp_min(1e-30)
    relative_l2 = float((torch.linalg.vector_norm(delta) / ref_norm).item())
    bound = float(relative_l2_max)
    _error(
        math.isfinite(bound) and bound >= 0,
        "relative-L2 bound must be finite and nonnegative",
    )
    metric_checks = {
        "finite": True,
        "real_floating_dtype": True,
        "relative_l2": relative_l2 <= bound,
    }
    return {
        "passed": all(metric_checks.values()),
        "structural": True,
        "metrics": {"relative_l2": relative_l2} if expose_metrics else {},
        "metric_checks": metric_checks,
    }


__all__ = [
    "PrivateReferenceError",
    "check_accuracy_contract",
    "compute_private_reference",
]
