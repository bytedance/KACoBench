# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Trusted runtime helpers for formal schema-v3 L1 Case leaves.

The public Case generator returns one complete answer-free payload for a
caller-supplied seed.  This module adapts that payload to the evaluator-only
reference and fixed/runtime views.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from kacobench.evaluation.grading.l1_reference import compute_private_reference
from kacobench.inputs.l1 import (
    batched_gemm,
    corrective_matrix_state_recurrence,
    dense_gemm,
    depthwise_convolution,
    direct_matrix_state_recurrence,
    elementwise_vector_state_recurrence,
    grouped_gemm,
    indexed_dot_product,
    indexed_sum,
    regular_convolution,
)
from kacobench.inputs.l1.case_generator import (
    L1CaseGeneratorError,
    load_case_meta as _load_formal_meta,
    materialize_case_input,
    public_payload_from_instance,
)
from kacobench.evaluation.l1.public import (
    int8_reference,
    project_candidate_inputs,
    tree_relative_l2_error,
)


class L1CaseRuntimeError(ValueError):
    """A formal Case or generated public payload violates the runtime ABI."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise L1CaseRuntimeError(message)


def load_case_meta(case_dir: str | Path) -> dict[str, Any]:
    """Load a formal L1 Case leaf through the shared generator-side loader."""

    try:
        return _load_formal_meta(Path(case_dir))
    except L1CaseGeneratorError as exc:
        raise L1CaseRuntimeError(str(exc)) from exc


def is_formal_l1_case_dir(case_dir: str | Path) -> bool:
    try:
        load_case_meta(case_dir)
    except L1CaseRuntimeError:
        return False
    return True


def _coordinate(meta: Mapping[str, Any]) -> tuple[str, str, int]:
    provenance = meta.get("provenance") or {}
    input_id = provenance.get("source_profile_id")
    shape_id = provenance.get("source_shape_id")
    _require(
        isinstance(input_id, str) and input_id,
        f"{meta.get('case_id')}: source profile missing",
    )
    _require(
        isinstance(shape_id, str) and shape_id,
        f"{meta.get('case_id')}: source shape missing",
    )
    return input_id, shape_id, 0


def _instance_from_payload(meta: Mapping[str, Any], payload: Mapping[str, Any]) -> Any:
    """Reconstruct the evaluator's typed view from the answer-free payload.

    The coordinate fields exist only to reuse audited reference/projection
    primitives.  They are never returned to the candidate or used as the
    formal Case identity.
    """

    input_id, shape_id, sample_index = _coordinate(meta)
    logical_case = meta["problem_id"]
    p = dict(payload)
    common = {"input_id": input_id, "shape_id": shape_id, "sample_index": sample_index}

    if logical_case == "dense_gemm":
        return dense_gemm.DenseGemmInstance(**common, a=p["a"], b=p["b"])
    if logical_case == "batched_gemm":
        return batched_gemm.BatchedGemmInstance(
            **common,
            product=str(p["product"]),
            hq=int(p["hq"]),
            hkv=int(p["hkv"]),
            left=p["left"],
            right_physical=p["right_physical"],
        )
    if logical_case == "grouped_gemm":
        experts = tuple(
            grouped_gemm.GroupedGemmExpert(
                **common,
                group_index=int(row["group_index"]),
                operator_role=str(row["operator_role"]),
                a=row["a"],
                b=row["b"],
            )
            for row in p["experts"]
        )
        return grouped_gemm.GroupedGemmInstance(**common, experts=experts)
    if logical_case == "indexed_dot_product":
        groups = tuple(
            row
            if isinstance(row, indexed_dot_product.TokenGroup)
            else indexed_dot_product.TokenGroup(**row)
            for row in p["groups"]
        )
        blocks = tuple(
            row
            if isinstance(row, indexed_dot_product.AllowedBlock)
            else indexed_dot_product.AllowedBlock(**row)
            for row in p["blocks"]
        )
        return indexed_dot_product.IndexedDotProductInstance(
            **common,
            q=p["q"],
            k=p["k"],
            groups=groups,
            blocks=blocks,
        )
    if logical_case == "indexed_sum":
        if "destination_offsets" in p:
            return indexed_sum.OctoAggregationInstance(
                **common,
                weights=p["weights"],
                values=p["values"],
                source_indices=p["source_indices"],
                destination_offsets=p["destination_offsets"],
            )
        return indexed_sum.RoutedAggregationInstance(
            **common,
            weights=p["weights"],
            values=p["values"],
            expert_ids=p["expert_ids"],
        )
    if logical_case == "regular_convolution":
        return regular_convolution.RegularConvInstance(
            **common,
            x=p["x"],
            weight=p["weight"],
            bias=p.get("bias"),
            spatial_rank=int(p["spatial_rank"]),
            conv_spec=p["conv_spec"],
            components={},
        )
    if logical_case == "depthwise_convolution":
        return depthwise_convolution.DepthwiseConvInstance(
            **common,
            x=p["x"],
            weight=p["weight"],
            bias=p.get("bias"),
            spatial_rank=int(p["spatial_rank"]),
            conv_spec=p["conv_spec"],
        )
    recurrent_common = {
        **common,
        "warmup_len": int(p["warmup_len"]),
        "scored_steps": int(p["scored_steps"]),
        "operands": dict(p["operands"]),
        "incoming_state": p["incoming_state"],
    }
    if logical_case == "elementwise_vector_state_recurrence":
        return elementwise_vector_state_recurrence.ElementwiseRecurrenceInstance(
            **recurrent_common
        )
    if logical_case == "direct_matrix_state_recurrence":
        return direct_matrix_state_recurrence.DirectMatrixRecurrenceInstance(
            **recurrent_common
        )
    if logical_case == "corrective_matrix_state_recurrence":
        return corrective_matrix_state_recurrence.CorrectiveRecurrenceInstance(
            **recurrent_common
        )
    raise L1CaseRuntimeError(
        f"{meta.get('case_id')}: unsupported logical case {logical_case!r}"
    )


def materialize_case_instance(
    meta: Mapping[str, Any],
    seed: int,
    *,
    device: str | torch.device,
) -> Any:
    """Generate one formal public payload and return its trusted typed view."""

    payload = materialize_case_input(meta, seed, device=device)
    _require(
        isinstance(payload, Mapping) and bool(payload),
        f"{meta.get('case_id')}: empty payload",
    )
    return _instance_from_payload(meta, payload)


def accuracy_mode_from_meta(meta: Mapping[str, Any]) -> str:
    """Resolve the formal Case's declared floating execution dtype."""

    declared = meta.get("dtype")
    if isinstance(declared, Mapping):
        declared = declared.get("execution_target")
    elif isinstance(declared, list):
        floating = [
            name for name in declared if name in {"float16", "bfloat16", "float32"}
        ]
        _require(
            len(floating) == 1,
            f"{meta.get('case_id')}: formal floating dtype is ambiguous {declared!r}",
        )
        declared = floating[0]
    _require(
        declared in {"float16", "bfloat16", "float32"},
        f"{meta.get('case_id')}: unsupported formal execution dtype {declared!r}",
    )
    return str(declared)


def _logical_case_for_instance(instance: Any) -> str:
    mappings = (
        (dense_gemm.DenseGemmInstance, "dense_gemm"),
        (batched_gemm.BatchedGemmInstance, "batched_gemm"),
        (grouped_gemm.GroupedGemmInstance, "grouped_gemm"),
        (indexed_dot_product.IndexedDotProductInstance, "indexed_dot_product"),
        (indexed_sum.OctoAggregationInstance, "indexed_sum"),
        (indexed_sum.RoutedAggregationInstance, "indexed_sum"),
        (regular_convolution.RegularConvInstance, "regular_convolution"),
        (depthwise_convolution.DepthwiseConvInstance, "depthwise_convolution"),
        (
            elementwise_vector_state_recurrence.ElementwiseRecurrenceInstance,
            "elementwise_vector_state_recurrence",
        ),
        (
            direct_matrix_state_recurrence.DirectMatrixRecurrenceInstance,
            "direct_matrix_state_recurrence",
        ),
        (
            corrective_matrix_state_recurrence.CorrectiveRecurrenceInstance,
            "corrective_matrix_state_recurrence",
        ),
    )
    for cls, logical in mappings:
        if isinstance(instance, cls):
            return logical
    raise L1CaseRuntimeError(
        f"unsupported formal L1 instance {type(instance).__name__}"
    )


def candidate_build_input(instance: Any) -> dict[str, Any]:
    """Return only fixed/build-visible operands, without evaluator-only coordinates."""

    logical = _logical_case_for_instance(instance)
    build_input, _runtime_input = project_candidate_inputs(
        logical, public_payload_from_instance(instance)
    )
    return build_input


def candidate_runtime_input(
    instance: Any,
    *,
    recurrent_operands: Mapping[str, torch.Tensor] | None = None,
    incoming_state: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Return only runtime operands, without profile/shape/sample identity."""

    if recurrent_operands is not None or incoming_state is not None:
        # Continuation checks replace only current recurrent operands/state;
        # construct that public realization before applying the same projector.
        _require(
            hasattr(instance, "operands") and hasattr(instance, "incoming_state"),
            "runtime overrides are valid only for recurrent L1 cases",
        )
        payload = public_payload_from_instance(instance)
        operands = (
            instance.operands if recurrent_operands is None else recurrent_operands
        )
        payload["operands"] = dict(operands)
        payload["incoming_state"] = (
            instance.incoming_state if incoming_state is None else incoming_state
        )
    else:
        payload = public_payload_from_instance(instance)
    logical = _logical_case_for_instance(instance)
    _build_input, runtime_input = project_candidate_inputs(logical, payload)
    return runtime_input


def replace_runtime_operands(instance: Any, rerolled: Any) -> Any:
    """Keep one operator's fixed values while replacing every runtime operand."""

    if isinstance(instance, dense_gemm.DenseGemmInstance):
        return dataclasses.replace(instance, a=rerolled.a)
    if isinstance(instance, batched_gemm.BatchedGemmInstance):
        return dataclasses.replace(
            instance, left=rerolled.left, right_physical=rerolled.right_physical
        )
    if isinstance(instance, grouped_gemm.GroupedGemmInstance):
        # Expert occupancy/roles come from the profile, so both draws align 1:1.
        experts = tuple(
            dataclasses.replace(fixed, a=runtime.a)
            for fixed, runtime in zip(instance.experts, rerolled.experts, strict=True)
        )
        return dataclasses.replace(instance, experts=experts)
    if isinstance(
        instance,
        (
            indexed_dot_product.IndexedDotProductInstance,
            indexed_sum.OctoAggregationInstance,
            indexed_sum.RoutedAggregationInstance,
        ),
    ):
        return rerolled
    if isinstance(instance, regular_convolution.RegularConvInstance):
        return dataclasses.replace(
            instance, x=rerolled.x, components=rerolled.components
        )
    if isinstance(instance, depthwise_convolution.DepthwiseConvInstance):
        return dataclasses.replace(instance, x=rerolled.x)
    if isinstance(
        instance,
        (
            elementwise_vector_state_recurrence.ElementwiseRecurrenceInstance,
            direct_matrix_state_recurrence.DirectMatrixRecurrenceInstance,
        ),
    ):
        operands = dict(rerolled.operands)
        operands["D"] = instance.operands["D"]
        return dataclasses.replace(
            instance, operands=operands, incoming_state=rerolled.incoming_state
        )
    if isinstance(
        instance, corrective_matrix_state_recurrence.CorrectiveRecurrenceInstance
    ):
        return dataclasses.replace(
            instance,
            operands=dict(rerolled.operands),
            incoming_state=rerolled.incoming_state,
        )
    raise L1CaseRuntimeError(f"unsupported L1 instance {type(instance).__name__}")


def recurrent_continuation_operands(
    instance: Any,
    *,
    master_seed: int,
    future_steps: int = 2,
) -> tuple[Mapping[str, torch.Tensor], ...]:
    """Generate deterministic private future operands for a causal continuation.

    The committed generator draws whole operand blocks, whose RNG stream is not
    prefix-stable when ``seq_len`` changes.  Future values therefore use a
    separate evaluator-private continuation seed rather than pretending to
    extend the original draw.  They retain the same generator/distribution and
    the candidate/reference states are carried forward from the scored step.
    """

    payload = "\0".join(
        (
            "kaco-l1-runtime",
            str(master_seed),
            str(instance.input_id),
            str(instance.shape_id),
            str(instance.sample_index),
            "recurrent-rollout",
        )
    ).encode("utf-8")
    continuation_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & (
        (1 << 63) - 1
    )
    if isinstance(
        instance, elementwise_vector_state_recurrence.ElementwiseRecurrenceInstance
    ):
        whole = elementwise_vector_state_recurrence.generate_operands(
            continuation_seed,
            instance.input_id,
            instance.shape_id,
            instance.sample_index,
            seq_len=future_steps,
            d_inner=instance.d_inner,
            d_state=instance.d_state,
        )
    elif isinstance(
        instance, direct_matrix_state_recurrence.DirectMatrixRecurrenceInstance
    ):
        whole = direct_matrix_state_recurrence.generate_operands(
            continuation_seed,
            instance.input_id,
            instance.shape_id,
            instance.sample_index,
            seq_len=future_steps,
            num_heads=instance.num_heads,
            head_dim=instance.head_dim,
            state_size=instance.state_size,
            num_groups=instance.num_groups,
        )
    elif isinstance(
        instance, corrective_matrix_state_recurrence.CorrectiveRecurrenceInstance
    ):
        whole = corrective_matrix_state_recurrence.generate_operands(
            continuation_seed,
            instance.input_id,
            instance.shape_id,
            instance.sample_index,
            seq_len=future_steps,
            num_v_heads=instance.num_heads,
            num_k_heads=instance.num_heads,
            key_head_dim=instance.key_head_dim,
            value_head_dim=instance.value_head_dim,
        )
    else:
        raise L1CaseRuntimeError(
            "continuation operands are defined only for recurrent inputs"
        )
    device = instance.incoming_state.device
    future: list[Mapping[str, torch.Tensor]] = []
    for step in range(future_steps):
        future.append(
            {
                name: (
                    instance.operands["D"]
                    if name == "D"
                    else tensor[step : step + 1].to(device=device)
                )
                for name, tensor in whole.items()
            }
        )
    return tuple(future)


def private_reference(instance: Any) -> Any:
    return compute_private_reference(instance)


def int8_relative_l2(
    meta: Mapping[str, Any], instance: Any, reference: Any | None = None
) -> float:
    """Measure the frozen INT8 reference against FP64 on this exact evaluator input."""

    build_input = candidate_build_input(instance)
    runtime_input = candidate_runtime_input(instance)
    int8_output = int8_reference(meta, build_input, runtime_input)
    fp64_output = private_reference(instance) if reference is None else reference
    return tree_relative_l2_error(fp64_output, int8_output)


def _recurrent_native(instance: Any) -> dict[str, torch.Tensor]:
    operands = {
        name: value.to(torch.float32) for name, value in instance.operands.items()
    }
    state = instance.incoming_state.to(torch.float32)
    output_dtype = next(
        value.dtype for value in instance.operands.values() if value.is_floating_point()
    )
    outputs: list[torch.Tensor] = []

    if isinstance(
        instance, elementwise_vector_state_recurrence.ElementwiseRecurrenceInstance
    ):
        for t in range(int(instance.scored_steps)):
            state = operands["a"][t] * state
            state = state + operands["u"][t].unsqueeze(-1) * operands["B"][t].unsqueeze(
                0
            )
            y = torch.einsum("dn,n->d", state, operands["C"][t])
            outputs.append(y + operands["D"] * operands["x"][t])
    elif isinstance(
        instance, direct_matrix_state_recurrence.DirectMatrixRecurrenceInstance
    ):
        heads = int(operands["a"].shape[1])
        groups = int(operands["B"].shape[1])
        group_of_head = torch.arange(heads, device=state.device) // (heads // groups)
        d = operands["D"].reshape(heads, 1)
        for t in range(int(instance.scored_steps)):
            b_head = operands["B"][t].index_select(0, group_of_head)
            c_head = operands["C"][t].index_select(0, group_of_head)
            state = operands["a"][t].reshape(heads, 1, 1) * state
            state = state + operands["dt"][t].reshape(heads, 1, 1) * operands["x"][
                t
            ].unsqueeze(-1) * b_head.unsqueeze(1)
            y = torch.einsum("hds,hs->hd", state, c_head)
            outputs.append(y + d * operands["x"][t])
    elif isinstance(
        instance, corrective_matrix_state_recurrence.CorrectiveRecurrenceInstance
    ):
        scale = float(operands["q"].shape[-1]) ** -0.5
        for t in range(int(instance.scored_steps)):
            state = operands["alpha"][t].reshape(-1, 1, 1) * state
            prediction = torch.einsum("hkv,hk->hv", state, operands["k"][t])
            error = operands["v"][t] - prediction
            state = state + operands["beta"][t].reshape(-1, 1, 1) * torch.einsum(
                "hk,hv->hkv",
                operands["k"][t],
                error,
            )
            outputs.append(torch.einsum("hkv,hk->hv", state, operands["q"][t] * scale))
    else:
        raise L1CaseRuntimeError(
            f"unsupported recurrent instance {type(instance).__name__}"
        )
    return {"output": torch.stack(outputs).to(output_dtype), "new_state": state}


def native_baseline(instance: Any) -> Any:
    """Execute the public operation in its declared deployment arithmetic.

    This callable is used only for latency baselines and timed-output
    verification.  Correctness remains anchored to the private FP64 reference.
    """

    with torch.inference_mode():
        if isinstance(instance, dense_gemm.DenseGemmInstance):
            return torch.matmul(instance.a, instance.b)
        if isinstance(instance, batched_gemm.BatchedGemmInstance):
            right = instance.logical_right_view()
            return (
                torch.bmm(instance.left, right.transpose(1, 2))
                if instance.product == "qk_scores"
                else torch.bmm(instance.left, right)
            )
        if isinstance(instance, grouped_gemm.GroupedGemmInstance):
            return tuple(
                torch.matmul(expert.a, expert.b) for expert in instance.experts
            )
        if isinstance(instance, indexed_dot_product.IndexedDotProductInstance):
            return tuple(
                torch.bmm(
                    instance.q[
                        :, block.query_start : block.query_start + block.query_size, :
                    ],
                    instance.k[
                        :, block.key_start : block.key_start + block.key_size, :
                    ].transpose(1, 2),
                )
                for block in instance.blocks
            )
        if isinstance(instance, indexed_sum.OctoAggregationInstance):
            output = torch.empty(
                (instance.num_heads, instance.num_tokens, instance.head_dim),
                dtype=instance.values.dtype,
                device=instance.values.device,
            )
            offsets = instance.destination_offsets.to(
                device="cpu", dtype=torch.long
            ).tolist()
            source_indices = instance.source_indices.to(
                device=instance.values.device, dtype=torch.long
            )
            for destination in range(instance.num_tokens):
                lo, hi = offsets[destination], offsets[destination + 1]
                output[:, destination, :] = torch.einsum(
                    "hf,hfd->hd",
                    instance.weights[:, lo:hi],
                    instance.values.index_select(1, source_indices[lo:hi]),
                )
            return output
        if isinstance(instance, indexed_sum.RoutedAggregationInstance):
            return (instance.weights.unsqueeze(-1) * instance.values).sum(dim=1)
        if isinstance(instance, regular_convolution.RegularConvInstance):
            return regular_convolution.regular_conv_apply(
                instance.x,
                instance.weight,
                instance.bias,
                instance.conv_spec,
                instance.spatial_rank,
            )
        if isinstance(instance, depthwise_convolution.DepthwiseConvInstance):
            return depthwise_convolution.depthwise_conv_apply(
                instance.x,
                instance.weight,
                instance.bias,
                instance.conv_spec,
                instance.spatial_rank,
            )
        return _recurrent_native(instance)


def flatten_output(value: Any) -> torch.Tensor:
    """Flatten a tensor tree for the generic timed-output verifier."""

    leaves: list[torch.Tensor] = []

    def visit(node: Any) -> None:
        if isinstance(node, torch.Tensor):
            leaves.append(node.reshape(-1))
        elif isinstance(node, Mapping):
            for key in sorted(node):
                visit(node[key])
        elif isinstance(node, (tuple, list)):
            for nested in node:
                visit(nested)
        else:
            raise L1CaseRuntimeError(f"unsupported output leaf {type(node).__name__}")

    visit(value)
    _require(bool(leaves), "output tree contains no tensors")
    dtype = (
        torch.float32
        if any(leaf.is_floating_point() for leaf in leaves)
        else leaves[0].dtype
    )
    return torch.cat([leaf.to(dtype=dtype) for leaf in leaves])


__all__ = [
    "L1CaseRuntimeError",
    "accuracy_mode_from_meta",
    "candidate_build_input",
    "candidate_runtime_input",
    "flatten_output",
    "int8_relative_l2",
    "is_formal_l1_case_dir",
    "load_case_meta",
    "materialize_case_instance",
    "native_baseline",
    "private_reference",
    "recurrent_continuation_operands",
    "replace_runtime_operands",
]
