# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Answer-free public execution protocol for formal schema-v3 L1 cases.

The author-side generator produces one complete payload for a caller-supplied
seed.  This module performs the only supported projection of that payload into
the fixed/build-time and runtime views received by a candidate.  It deliberately
contains no generator, seed derivation, distribution, provenance, scoring, or
private-reference logic, so it is safe to ship in solver workspaces.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F


class FormalL1PublicError(ValueError):
    """A formal L1 public payload or execution contract is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FormalL1PublicError(message)


def _clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, Mapping):
        return {str(key): _clone(nested) for key, nested in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone(nested) for nested in value)
    if isinstance(value, list):
        return [_clone(nested) for nested in value]
    return copy.deepcopy(value)


def project_candidate_inputs(
    meta: Mapping[str, Any] | str,
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split one complete generated payload into candidate build/run views."""

    _require(
        isinstance(payload, Mapping) and bool(payload), "formal L1 payload is empty"
    )
    logical = meta if isinstance(meta, str) else str(meta.get("problem_id", ""))
    p = dict(payload)

    if logical == "dense_gemm":
        build, runtime = {"b": p["b"]}, {"a": p["a"]}
    elif logical == "batched_gemm":
        build = {key: p[key] for key in ("product", "hq", "hkv")}
        runtime = {key: p[key] for key in ("left", "right_physical")}
    elif logical == "grouped_gemm":
        experts = p["experts"]
        _require(
            isinstance(experts, (list, tuple)) and bool(experts),
            "grouped payload has no experts",
        )
        build = {
            "experts": [
                {
                    "group_index": row["group_index"],
                    "operator_role": row["operator_role"],
                    "b": row["b"],
                }
                for row in experts
            ]
        }
        runtime = {
            "experts": [
                {
                    "group_index": row["group_index"],
                    "operator_role": row["operator_role"],
                    "a": row["a"],
                }
                for row in experts
            ]
        }
    elif logical == "indexed_dot_product":
        build = {}
        runtime = {key: p[key] for key in ("q", "k", "groups", "blocks")}
    elif logical == "indexed_sum":
        build = {}
        if "destination_offsets" in p:
            runtime = {
                key: p[key]
                for key in (
                    "weights",
                    "values",
                    "source_indices",
                    "destination_offsets",
                )
            }
        else:
            runtime = {key: p[key] for key in ("weights", "values", "expert_ids")}
    elif logical in {"regular_convolution", "depthwise_convolution"}:
        build = {key: p[key] for key in ("weight", "bias", "spatial_rank", "conv_spec")}
        runtime = {"x": p["x"]}
    elif logical in {
        "elementwise_vector_state_recurrence",
        "direct_matrix_state_recurrence",
    }:
        operands = p["operands"]
        _require(
            isinstance(operands, Mapping) and "D" in operands,
            f"{logical}: D is missing",
        )
        build = {"D": operands["D"]}
        runtime = {
            "operands": {key: value for key, value in operands.items() if key != "D"},
            "incoming_state": p["incoming_state"],
        }
    elif logical == "corrective_matrix_state_recurrence":
        operands = p["operands"]
        _require(
            isinstance(operands, Mapping), "corrective recurrence operands are missing"
        )
        build = {}
        runtime = {"operands": dict(operands), "incoming_state": p["incoming_state"]}
    else:
        raise FormalL1PublicError(f"unsupported formal L1 logical case {logical!r}")

    return _clone(build), _clone(runtime)


def public_input_keys(meta: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Return the top-level candidate ABI without exposing generation details."""

    logical = str(meta.get("problem_id", ""))
    if logical == "dense_gemm":
        build, runtime = {"b": "tensor"}, {"a": "tensor"}
    elif logical == "batched_gemm":
        build = {"product": "str", "hq": "int", "hkv": "int"}
        runtime = {"left": "tensor", "right_physical": "tensor"}
    elif logical == "grouped_gemm":
        build = runtime = {"experts": "list"}
    elif logical == "indexed_dot_product":
        build, runtime = (
            {},
            {"q": "tensor", "k": "tensor", "groups": "list", "blocks": "list"},
        )
    elif logical == "indexed_sum":
        build, runtime = (
            {},
            {"weights": "tensor", "values": "tensor", "indices": "tensor"},
        )
    elif logical in {"regular_convolution", "depthwise_convolution"}:
        build = {
            "weight": "tensor",
            "bias": "tensor_or_none",
            "spatial_rank": "int",
            "conv_spec": "dict",
        }
        runtime = {"x": "tensor"}
    elif logical in {
        "elementwise_vector_state_recurrence",
        "direct_matrix_state_recurrence",
    }:
        build, runtime = (
            {"D": "tensor"},
            {"operands": "dict", "incoming_state": "tensor"},
        )
    elif logical == "corrective_matrix_state_recurrence":
        build, runtime = {}, {"operands": "dict", "incoming_state": "tensor"}
    else:
        return {"build_input_keys": {}, "run_input_keys": {}}
    return {"build_input_keys": build, "run_input_keys": runtime}


def _reference_recurrence(
    logical: str,
    build: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    operands = {
        name: value.to(torch.float32) for name, value in runtime["operands"].items()
    }
    if "D" in build:
        operands["D"] = build["D"].to(torch.float32)
    state = runtime["incoming_state"].to(torch.float32)
    output_dtype = next(
        value.dtype
        for value in runtime["operands"].values()
        if value.is_floating_point()
    )
    steps = int(next(iter(runtime["operands"].values())).shape[0])
    outputs: list[torch.Tensor] = []
    if logical == "elementwise_vector_state_recurrence":
        for t in range(steps):
            state = operands["a"][t] * state
            state = state + operands["u"][t].unsqueeze(-1) * operands["B"][t].unsqueeze(
                0
            )
            outputs.append(
                torch.einsum("dn,n->d", state, operands["C"][t])
                + operands["D"] * operands["x"][t]
            )
    elif logical == "direct_matrix_state_recurrence":
        heads, groups = int(operands["a"].shape[1]), int(operands["B"].shape[1])
        group_of_head = torch.arange(heads, device=state.device) // (heads // groups)
        d = operands["D"].reshape(heads, 1)
        for t in range(steps):
            b_head = operands["B"][t].index_select(0, group_of_head)
            c_head = operands["C"][t].index_select(0, group_of_head)
            state = operands["a"][t].reshape(heads, 1, 1) * state
            state = state + operands["dt"][t].reshape(heads, 1, 1) * operands["x"][
                t
            ].unsqueeze(-1) * b_head.unsqueeze(1)
            outputs.append(
                torch.einsum("hds,hs->hd", state, c_head) + d * operands["x"][t]
            )
    else:
        scale = float(operands["q"].shape[-1]) ** -0.5
        for t in range(steps):
            state = operands["alpha"][t].reshape(-1, 1, 1) * state
            prediction = torch.einsum("hkv,hk->hv", state, operands["k"][t])
            error = operands["v"][t] - prediction
            state = state + operands["beta"][t].reshape(-1, 1, 1) * torch.einsum(
                "hk,hv->hkv", operands["k"][t], error
            )
            outputs.append(torch.einsum("hkv,hk->hv", state, operands["q"][t] * scale))
    return {"output": torch.stack(outputs).to(output_dtype), "new_state": state}


def public_reference(
    meta: Mapping[str, Any],
    build: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> Any:
    """Execute the public native operation for one already-generated proxy."""

    logical = str(meta.get("problem_id", ""))
    with torch.inference_mode():
        if logical == "dense_gemm":
            return torch.matmul(runtime["a"], build["b"])
        if logical == "batched_gemm":
            left, right = runtime["left"], runtime["right_physical"]
            hq, hkv = int(build["hq"]), int(build["hkv"])
            if hq != hkv:
                _require(hq % hkv == 0, "batched GQA head ratio is invalid")
                right = right.repeat_interleave(hq // hkv, dim=0)
            return (
                torch.bmm(left, right.transpose(1, 2))
                if build["product"] == "qk_scores"
                else torch.bmm(left, right)
            )
        if logical == "grouped_gemm":
            _require(
                len(build["experts"]) == len(runtime["experts"]),
                "grouped expert count drift",
            )
            return tuple(
                torch.matmul(run["a"], fixed["b"])
                for fixed, run in zip(build["experts"], runtime["experts"])
            )
        if logical == "indexed_dot_product":
            q, k = runtime["q"], runtime["k"]
            return tuple(
                torch.bmm(
                    q[
                        :,
                        int(block["query_start"]) : int(
                            block["query_start"] + block["query_size"]
                        ),
                        :,
                    ],
                    k[
                        :,
                        int(block["key_start"]) : int(
                            block["key_start"] + block["key_size"]
                        ),
                        :,
                    ].transpose(1, 2),
                )
                for block in runtime["blocks"]
            )
        if logical == "indexed_sum":
            weights, values = runtime["weights"], runtime["values"]
            if "destination_offsets" not in runtime:
                return (weights.unsqueeze(-1) * values).sum(dim=1)
            offsets = (
                runtime["destination_offsets"]
                .to(device="cpu", dtype=torch.long)
                .tolist()
            )
            source = runtime["source_indices"].to(
                device=values.device, dtype=torch.long
            )
            output = torch.empty(
                (weights.shape[0], len(offsets) - 1, values.shape[-1]),
                dtype=values.dtype,
                device=values.device,
            )
            for destination, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
                output[:, destination, :] = torch.einsum(
                    "hf,hfd->hd",
                    weights[:, lo:hi],
                    values.index_select(1, source[lo:hi]),
                )
            return output
        if logical in {"regular_convolution", "depthwise_convolution"}:
            conv, rank = build["conv_spec"], int(build["spatial_rank"])
            if logical == "depthwise_convolution":
                groups = int(conv["groups"])
                if rank == 1:
                    padded = F.pad(
                        runtime["x"], (int(conv["left_pad"]), int(conv["right_pad"]))
                    )
                    return F.conv1d(
                        padded,
                        build["weight"],
                        build["bias"],
                        stride=1,
                        padding=0,
                        dilation=1,
                        groups=groups,
                    )
                return F.conv2d(
                    runtime["x"],
                    build["weight"],
                    build["bias"],
                    stride=(1, 1),
                    padding=tuple(conv["padding"]),
                    dilation=(1, 1),
                    groups=groups,
                )
            fn = F.conv1d if rank == 1 else F.conv2d
            return fn(
                runtime["x"],
                build["weight"],
                build["bias"],
                stride=conv["stride"],
                padding=conv["padding"],
                dilation=conv["dilation"],
                groups=1,
            )
        if logical in {
            "elementwise_vector_state_recurrence",
            "direct_matrix_state_recurrence",
            "corrective_matrix_state_recurrence",
        }:
            return _reference_recurrence(logical, build, runtime)
    raise FormalL1PublicError(f"unsupported formal L1 logical case {logical!r}")


def _int8_dequantize(value: Any) -> Any:
    """Apply the frozen per-tensor symmetric INT8 rule to a tensor tree."""

    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            return value.detach().clone()
        work = value.detach().to(dtype=torch.float32)
        _require(
            bool(torch.isfinite(work).all().item()),
            "INT8 reference input is non-finite",
        )
        amax = work.abs().amax()
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        quantized = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
        return quantized.to(torch.float32) * scale
    if isinstance(value, Mapping):
        return {str(key): _int8_dequantize(nested) for key, nested in value.items()}
    if isinstance(value, tuple):
        return tuple(_int8_dequantize(nested) for nested in value)
    if isinstance(value, list):
        return [_int8_dequantize(nested) for nested in value]
    return copy.deepcopy(value)


def int8_reference(
    meta: Mapping[str, Any],
    build: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> Any:
    """Run the frozen INT8 quality reference on one projected L1 input."""

    template = public_reference(meta, build, runtime)
    computed = public_reference(
        meta, _int8_dequantize(build), _int8_dequantize(runtime)
    )

    def cast_like(value: Any, expected: Any) -> Any:
        if isinstance(expected, torch.Tensor):
            _require(
                isinstance(value, torch.Tensor),
                "INT8 reference output structure differs",
            )
            return value.to(dtype=expected.dtype)
        if isinstance(expected, Mapping):
            _require(
                isinstance(value, Mapping) and set(value) == set(expected),
                "INT8 reference mapping structure differs",
            )
            return {key: cast_like(value[key], expected[key]) for key in expected}
        if isinstance(expected, tuple):
            _require(
                isinstance(value, tuple) and len(value) == len(expected),
                "INT8 reference tuple structure differs",
            )
            return tuple(
                cast_like(item, target) for item, target in zip(value, expected)
            )
        if isinstance(expected, list):
            _require(
                isinstance(value, list) and len(value) == len(expected),
                "INT8 reference list structure differs",
            )
            return [cast_like(item, target) for item, target in zip(value, expected)]
        raise FormalL1PublicError(
            f"unsupported INT8 output leaf {type(expected).__name__}"
        )

    return cast_like(computed, template)


def flatten_tensor_tree(value: Any) -> torch.Tensor:
    """Flatten a public output tree for proxy metrics and timing verification."""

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
            raise FormalL1PublicError(f"unsupported output leaf {type(node).__name__}")

    visit(value)
    _require(bool(leaves), "output tree contains no tensors")
    return torch.cat([leaf.to(dtype=torch.float32) for leaf in leaves])


def tensor_tree_signature(value: Any) -> Any:
    """Return the structural tensor contract without reading tensor values."""

    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape))
    if isinstance(value, Mapping):
        return (
            "dict",
            tuple(
                (str(key), tensor_tree_signature(value[key])) for key in sorted(value)
            ),
        )
    if isinstance(value, (tuple, list)):
        # Tuples and lists are interchangeable output containers (grading accepts either).
        return ("sequence", tuple(tensor_tree_signature(nested) for nested in value))
    raise FormalL1PublicError(f"unsupported output leaf {type(value).__name__}")


def tree_relative_l2_error(reference: Any, candidate: Any) -> float:
    """Compute the sole L1 quality metric over matching output trees."""

    _require(
        tensor_tree_signature(reference) == tensor_tree_signature(candidate),
        "relative-L2 output structure differs",
    )
    reference_leaves: list[torch.Tensor] = []
    candidate_leaves: list[torch.Tensor] = []

    def visit(node: Any, leaves: list[torch.Tensor]) -> None:
        if isinstance(node, torch.Tensor):
            leaves.append(node.reshape(-1).to(dtype=torch.float64))
        elif isinstance(node, Mapping):
            for key in sorted(node):
                visit(node[key], leaves)
        elif isinstance(node, (tuple, list)):
            for nested in node:
                visit(nested, leaves)
        else:
            raise FormalL1PublicError(f"unsupported output leaf {type(node).__name__}")

    visit(reference, reference_leaves)
    visit(candidate, candidate_leaves)
    ref = torch.cat(reference_leaves)
    cand = torch.cat(candidate_leaves)
    _require(
        bool(torch.isfinite(cand).all().item()), "relative-L2 candidate is non-finite"
    )
    return float(
        (
            torch.linalg.vector_norm(cand - ref)
            / torch.linalg.vector_norm(ref).clamp_min(1e-30)
        ).item()
    )


__all__ = [
    "FormalL1PublicError",
    "flatten_tensor_tree",
    "int8_reference",
    "project_candidate_inputs",
    "public_input_keys",
    "public_reference",
    "tensor_tree_signature",
    "tree_relative_l2_error",
]
