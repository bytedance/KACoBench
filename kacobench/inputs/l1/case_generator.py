# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal single-seed input generator for committed L1 Case leaves.

Each Case leaf contains the materialization parameters used by its input generator.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


class L1CaseGeneratorError(ValueError):
    """A formal Case leaf or caller-supplied seed violates the Case ABI."""


_COORDINATE_FIELDS = {"input_id", "shape_id", "sample_index"}
_PRIVATE_GENERATION_FIELDS = {"components"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise L1CaseGeneratorError(message)


def load_case_meta(case_meta: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Read and validate one formal schema-v3 L1 Case leaf — the single L1 meta loader.

    ``case_meta`` is a meta mapping (deep-copied) or a leaf directory / ``meta.json`` path.
    """
    if isinstance(case_meta, Mapping):
        meta: Any = copy.deepcopy(dict(case_meta))
        where = case_meta.get("case_id") or "<meta>"
    else:
        where = Path(case_meta)
        if where.is_dir():
            where = where / "meta.json"
        try:
            meta = json.loads(where.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise L1CaseGeneratorError(
                f"cannot read formal L1 Case metadata from {where}: {exc}"
            ) from exc
    _require(
        isinstance(meta, dict)
        and meta.get("schema_version") == 3
        and meta.get("artifact_kind") == "kaco_l1_case"
        and meta.get("level") == "l1"
        and all(
            isinstance(meta.get(key), str) and meta[key]
            for key in ("problem_id", "case_id")
        ),
        f"{where}: not a formal schema-v3 L1 Case (requires schema_version 3, "
        "artifact_kind kaco_l1_case, level l1, problem_id and case_id)",
    )
    return meta


def _resolved_manifest(meta: Mapping[str, Any]) -> tuple[dict[str, Any], str, str]:
    case_id = meta["case_id"]
    resolved = meta.get("resolved_materialization")
    _require(
        isinstance(resolved, Mapping), f"{case_id}: missing resolved materialization"
    )
    profile = copy.deepcopy(resolved.get("profile"))
    _require(
        isinstance(profile, dict), f"{case_id}: resolved profile must be an object"
    )
    shapes = profile.get("shapes")
    _require(
        isinstance(shapes, list) and len(shapes) == 1,
        f"{case_id}: exactly one shape required",
    )
    shape = copy.deepcopy(shapes[0])
    _require(isinstance(shape, dict), f"{case_id}: resolved shape must be an object")
    _require(
        shape == meta.get("shape"), f"{case_id}: public and generator shapes disagree"
    )
    shape_id = shape.get("shape_id")
    _require(isinstance(shape_id, str) and shape_id, f"{case_id}: shape_id is required")

    # The per-operator materializers check an internal coordinate cardinality.
    # The formal Case ABI has no such field; inject a singleton only inside this
    # compatibility call and never expose it in the leaf or returned payload.
    shape["numeric_samples"] = 1
    profile["shapes"] = [shape]
    input_id = profile.get("input_id")
    _require(
        isinstance(input_id, str) and input_id, f"{case_id}: source profile ID missing"
    )

    header = copy.deepcopy(resolved.get("manifest_header"))
    dependencies = copy.deepcopy(resolved.get("dependencies", []))
    _require(isinstance(header, dict), f"{case_id}: manifest header must be an object")
    _require(isinstance(dependencies, list), f"{case_id}: dependencies must be a list")
    manifest = {
        **header,
        "family": meta.get("family"),
        # Frozen source manifests keep their internal historical field name;
        # the public benchmark hierarchy calls this problem_id.
        "logical_case": meta.get("problem_id"),
        "public_operation": meta.get("public_operation"),
        "inputs": [profile, *dependencies],
    }
    return manifest, input_id, shape_id


def _materialize(meta: Mapping[str, Any], seed: int, device: str | torch.device) -> Any:
    binding = meta.get("generator_binding")
    _require(
        isinstance(binding, Mapping),
        f"{meta.get('case_id')}: generator binding missing",
    )
    module_name = binding.get("implementation_module")
    _require(
        isinstance(module_name, str) and module_name, "implementation module missing"
    )
    module = importlib.import_module(module_name)
    manifest, input_id, shape_id = _resolved_manifest(meta)
    common = {
        "master_seed": seed,
    }

    logical_case = meta["problem_id"]
    if logical_case == "indexed_sum":
        if input_id == "IX-S01":
            return module.materialize_octo_instance(
                manifest, shape_id, 0, device=device, **common
            )
        _require(
            input_id == "IX-S02", f"{meta['case_id']}: unknown indexed-sum profile"
        )
        return module.materialize_routed_instance(
            manifest, shape_id, 0, device=device, **common
        )

    materializer = getattr(module, "materialize_instance", None)
    _require(
        callable(materializer), f"{meta['case_id']}: materialize_instance is missing"
    )
    if logical_case in {
        "elementwise_vector_state_recurrence",
        "direct_matrix_state_recurrence",
        "corrective_matrix_state_recurrence",
    }:
        return materializer(manifest, input_id, shape_id, 0, **common)
    return materializer(manifest, input_id, shape_id, 0, device=device, **common)


def _public_value(
    value: Any,
    device: torch.device,
    floating_dtype: torch.dtype | None = None,
) -> Any:
    if isinstance(value, torch.Tensor):
        dtype = (
            floating_dtype
            if floating_dtype is not None and value.is_floating_point()
            else value.dtype
        )
        return value.to(device=device, dtype=dtype)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _public_value(
                getattr(value, field.name), device, floating_dtype
            )
            for field in dataclasses.fields(value)
            if field.name not in _COORDINATE_FIELDS | _PRIVATE_GENERATION_FIELDS
        }
    if isinstance(value, Mapping):
        return {
            str(key): _public_value(nested, device, floating_dtype)
            for key, nested in value.items()
        }
    if isinstance(value, tuple):
        return tuple(_public_value(nested, device, floating_dtype) for nested in value)
    if isinstance(value, list):
        return [_public_value(nested, device, floating_dtype) for nested in value]
    return value


def _execution_dtype(meta: Mapping[str, Any]) -> torch.dtype | None:
    declared = meta.get("dtype")
    if isinstance(declared, Mapping):
        declared = declared.get("execution_target")
    elif isinstance(declared, list):
        # Mixed tensor contracts (for example float values plus int64 route
        # indices) still have exactly one floating execution dtype. Integer
        # tensors retain their own dtype in _public_value.
        supported_nonfloating = {"int32", "int64", "bool"}
        floating = [
            name for name in declared if name in {"float16", "bfloat16", "float32"}
        ]
        _require(
            len(floating) == 1
            and all(
                name in supported_nonfloating
                or name in {"float16", "bfloat16", "float32"}
                for name in declared
            ),
            f"{meta.get('case_id')}: mixed dtype declaration is ambiguous {declared!r}",
        )
        declared = floating[0]
    if declared is None:
        return None
    dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    _require(
        declared in dtypes,
        f"{meta.get('case_id')}: unsupported execution dtype {declared!r}",
    )
    return dtypes[str(declared)]


def materialize_case_input(
    case_meta: Mapping[str, Any] | str | Path,
    seed: int,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Generate one complete public payload for one formal Case.

    ``seed`` is supplied by the shared evaluator protocol. L1 does not assign
    seed values, decide how many calls are made, or aggregate multiple calls.
    """

    _require(type(seed) is int, "seed must be an integer")
    meta = load_case_meta(case_meta)
    target = torch.device(device)
    instance = _materialize(meta, seed, target)
    payload = _public_value(instance, target, _execution_dtype(meta))
    _require(
        isinstance(payload, dict) and payload, f"{meta.get('case_id')}: empty payload"
    )
    return payload


def public_payload_from_instance(instance: Any) -> dict[str, Any]:
    """Project an already-materialized trusted instance back to its public payload.

    The formal grader uses this before applying the same answer-free candidate
    projection that handoff/self-check use.  Tensor devices and dtypes are
    preserved; only evaluator coordinates and private generator components are
    removed.
    """

    def first_device(value: Any) -> torch.device | None:
        if isinstance(value, torch.Tensor):
            return value.device
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                found = first_device(getattr(value, field.name))
                if found is not None:
                    return found
        if isinstance(value, Mapping):
            for nested in value.values():
                found = first_device(nested)
                if found is not None:
                    return found
        if isinstance(value, (tuple, list)):
            for nested in value:
                found = first_device(nested)
                if found is not None:
                    return found
        return None

    target = first_device(instance) or torch.device("cpu")
    payload = _public_value(instance, target)
    _require(
        isinstance(payload, dict) and payload,
        "materialized L1 instance has no public payload",
    )
    return payload
