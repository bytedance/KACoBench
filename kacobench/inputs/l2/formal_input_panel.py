# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Loader and writer helpers for L2 formal-input panel packages.

One ``(input variant, selected L3 source)`` package owns at most three distinct
depth-role inputs.  Depth is selected explicitly; dataset observations, seeds,
stack names and axis names are not selectors.  Parameter-free mechanisms may
declare no weights payload, and architecture scalars that genuinely differ by
selected depth are stored as depth inputs rather than promoted to variants.
"""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from kacobench.inputs.l2.materialized_l2 import (
    GRADER_PANEL_PURPOSE,
    SELF_CHECK_PANEL_PURPOSE,
    file_sha256,
    materialization_panel_purpose,
    tensor_spec,
    validate_phase_precision_context,
)


PANEL_MANIFEST_SCHEMA = "kaco_l2_formal_input_panel_v1"
PANEL_TENSOR_SCHEMA = "kaco_l2_formal_input_panel_tensor_bundle_v1"
GRADER_DEPTH_ROLES = ("shallow", "middle", "deep")
SELF_CHECK_DEPTH_ROLES = ("self_check",)
DEPTH_ROLES = (
    SELF_CHECK_DEPTH_ROLES
    if materialization_panel_purpose() == SELF_CHECK_PANEL_PURPOSE
    else GRADER_DEPTH_ROLES
)
_PAYLOAD_KINDS = ("weights", "activations", "states")


_REFERENCE_DTYPE_ALIASES = {
    "float16": "fp16",
    "bfloat16": "bf16",
    "float32": "fp32",
}


def source_meta_for_precision(
    meta: Mapping[str, Any],
    precision: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one formal source's reference dtype from its captured boundary."""
    directions = precision.get("activation_directions")
    boundary_inputs = (
        directions.get("boundary_inputs", {}).get("tensor_dtypes", {})
        if isinstance(directions, dict)
        else {}
    )
    if not isinstance(boundary_inputs, dict) or not boundary_inputs:
        tensor_dtypes = precision.get("tensor_dtypes", {})
        boundary_inputs = (
            tensor_dtypes.get("activations", {})
            if isinstance(tensor_dtypes, dict)
            else {}
        )
    floating = {
        str(value).removeprefix("torch.")
        for value in boundary_inputs.values()
        if str(value).removeprefix("torch.") in _REFERENCE_DTYPE_ALIASES
    }
    source_meta = copy.deepcopy(dict(meta))
    if len(floating) == 1:
        source_meta["reference_dtype"] = _REFERENCE_DTYPE_ALIASES[next(iter(floating))]
    return source_meta


def phase_precision_context(precision: Mapping[str, Any], device: str):
    """Recreate the captured source's autocast context on the selected device."""
    autocast = precision["autocast"]
    if not autocast["enabled"]:
        return contextlib.nullcontext()
    device_type = str(autocast["device_type"])
    if not device.startswith(device_type):
        return contextlib.nullcontext()
    dtype = getattr(torch, str(autocast["dtype"]), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError("formal panel declares an unsupported autocast dtype")
    return torch.autocast(device_type, dtype=dtype, enabled=True)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"formal-input panel metadata is missing: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(f"formal-input panel metadata must be an object: {path}")
    return value


def _validate_depth_roles(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("panel available_depth_roles must be a non-empty list")
    roles = tuple(value)
    known_roles = (*GRADER_DEPTH_ROLES, *SELF_CHECK_DEPTH_ROLES)
    if any(not isinstance(role, str) or role not in known_roles for role in roles):
        raise ValueError("panel contains an unknown depth role")
    if len(roles) != len(set(roles)):
        raise ValueError("panel depth roles must be unique")
    return roles


def _validate_semantic_scalars(value: Any, *, where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"panel {where} semantic scalars must be an object")
    for name, item in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"panel {where} semantic scalar names differ")
        if not isinstance(item, (str, int, float, bool)) or item is None:
            raise ValueError(
                f"panel {where} semantic scalar {name!r} is not a JSON scalar"
            )
    return value


def _load_payload(
    package: Path,
    entry: Mapping[str, Any],
    *,
    kind: str,
    depth_roles: tuple[str, ...],
) -> dict[str, dict[str, torch.Tensor]]:
    if kind not in _PAYLOAD_KINDS:
        raise AssertionError(kind)
    if not isinstance(entry, dict) or not {"file", "depth_specs"}.issubset(entry):
        raise ValueError(f"panel {kind} payload entry has an invalid schema")
    path = package / str(entry["file"])
    if Path(str(entry["file"])).name != entry["file"]:
        raise ValueError("panel payload file must be a simple filename")
    try:
        payload = torch.load(path, weights_only=True, map_location="cpu")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"formal-input panel payload is missing: {path}"
        ) from exc
    if not isinstance(payload, dict) or not {"schema", "kind", "depths"}.issubset(
        payload
    ):
        raise ValueError(f"panel {kind} payload envelope differs")
    if payload["schema"] != PANEL_TENSOR_SCHEMA or payload["kind"] != kind:
        raise ValueError(f"panel {kind} payload identity differs")
    depths = payload["depths"]
    if not isinstance(depths, dict) or set(depths) != set(depth_roles):
        raise ValueError(f"panel {kind} payload depth roles differ")
    specs = entry["depth_specs"]
    if not isinstance(specs, dict) or set(specs) != set(depth_roles):
        raise ValueError(f"panel {kind} manifest depth specs differ")
    result: dict[str, dict[str, torch.Tensor]] = {}
    for role in depth_roles:
        tensors = depths[role]
        if (
            not isinstance(tensors, dict)
            or not tensors
            or not all(
                isinstance(name, str) and name and isinstance(tensor, torch.Tensor)
                for name, tensor in tensors.items()
            )
        ):
            raise ValueError(f"panel {kind}.{role} must be a non-empty tensor mapping")
        copied = {
            name: tensor.detach().to("cpu").contiguous()
            for name, tensor in tensors.items()
        }
        expected = specs[role]
        if not isinstance(expected, dict) or set(expected) != set(copied):
            raise ValueError(f"panel {kind}.{role} tensor names differ")
        for name, tensor in copied.items():
            if list(tensor.shape) != expected[name]["shape"]:
                raise ValueError(f"panel {kind}.{role}.{name} shape differs")
        result[role] = copied
    return result


def load_formal_input_panel_manifest(package_dir: str | Path) -> dict[str, Any]:
    package = Path(package_dir)
    manifest = _read_json(package / "manifest.json")
    if manifest.get("schema") != PANEL_MANIFEST_SCHEMA:
        raise ValueError("unsupported formal-input panel manifest schema")
    if manifest.get("package_id") != package.name:
        raise ValueError("panel package_id must equal its directory name")
    for key in ("source_id", "family", "case_id", "input_id", "operation"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError(f"panel manifest requires {key}")
    purpose = manifest.get("panel_purpose")
    if purpose is None:
        purpose = (
            SELF_CHECK_PANEL_PURPOSE
            if manifest.get("available_depth_roles") == ["self_check"]
            else GRADER_PANEL_PURPOSE
        )
    if purpose not in {GRADER_PANEL_PURPOSE, SELF_CHECK_PANEL_PURPOSE}:
        raise ValueError("panel uses an unrecognized purpose")
    roles = _validate_depth_roles(manifest["available_depth_roles"])
    if (purpose == SELF_CHECK_PANEL_PURPOSE) != (roles == SELF_CHECK_DEPTH_ROLES):
        raise ValueError("panel depth roles differ from its purpose")
    if purpose == GRADER_PANEL_PURPOSE and "self_check" in roles:
        raise ValueError("grader panel cannot contain self-check inputs")
    depths = manifest.get("depths")
    if not isinstance(depths, dict) or set(depths) != set(roles):
        raise ValueError("panel depth metadata keys differ")
    payloads = manifest.get("payloads")
    if not isinstance(payloads, dict) or not {
        "weights",
        "activations",
        "states",
    }.issubset(payloads):
        raise ValueError(
            "panel payload declarations must cover weights/activations/states"
        )
    if payloads["activations"] is None:
        raise ValueError("panel activation payload cannot be null")
    global_scalars = _validate_semantic_scalars(
        manifest.get("semantic_scalars"),
        where="global",
    )
    depth_scalars = manifest.get("depth_semantic_scalars")
    if depth_scalars is not None:
        if not isinstance(depth_scalars, dict) or set(depth_scalars) != set(roles):
            raise ValueError("panel depth semantic scalar roles differ")
        names: set[str] | None = None
        for role in roles:
            values = _validate_semantic_scalars(
                depth_scalars[role],
                where=f"depth {role}",
            )
            if set(values) & set(global_scalars):
                raise ValueError("panel global/depth semantic scalars overlap")
            if names is None:
                names = set(values)
            elif set(values) != names:
                raise ValueError(
                    "panel depth semantic scalar names differ across roles"
                )
    if (
        not isinstance(manifest.get("input_binding"), dict)
        or not manifest["input_binding"]
    ):
        raise ValueError("panel input_binding must be a non-empty object")
    return manifest


def load_formal_input_panel_inputs(
    package_dir: str | Path,
) -> dict[str, dict[str, Any]]:
    """Load all depths on CPU, reading each payload once."""
    package = Path(package_dir)
    manifest = load_formal_input_panel_manifest(package)
    roles = tuple(manifest["available_depth_roles"])
    weights = (
        _load_payload(
            package,
            manifest["payloads"]["weights"],
            kind="weights",
            depth_roles=roles,
        )
        if manifest["payloads"]["weights"] is not None
        else None
    )
    activations = _load_payload(
        package,
        manifest["payloads"]["activations"],
        kind="activations",
        depth_roles=roles,
    )
    states = (
        _load_payload(
            package, manifest["payloads"]["states"], kind="states", depth_roles=roles
        )
        if manifest["payloads"]["states"] is not None
        else None
    )
    inputs = {}
    for depth_role in roles:
        selected_roles = {"activations": activations[depth_role]}
        if weights is not None:
            selected_roles["weights"] = weights[depth_role]
        if states is not None:
            selected_roles["states"] = states[depth_role]
        validate_phase_precision_context(
            manifest["depths"][depth_role]["precision_context"],
            selected_roles,
        )
        selected_scalars = dict(manifest["semantic_scalars"])
        if manifest.get("depth_semantic_scalars") is not None:
            selected_scalars.update(manifest["depth_semantic_scalars"][depth_role])
        available: dict[str, Any] = {
            **(
                {
                    f"weights.{name}": value
                    for name, value in weights[depth_role].items()
                }
                if weights is not None
                else {}
            ),
            **{
                f"activations.{name}": value
                for name, value in activations[depth_role].items()
            },
            **(
                {f"states.{name}": value for name, value in states[depth_role].items()}
                if states is not None
                else {}
            ),
            **{
                f"semantic_scalars.{name}": value
                for name, value in selected_scalars.items()
            },
        }
        binding = manifest["input_binding"]
        if not all(
            isinstance(name, str)
            and name
            and isinstance(source, str)
            and source.count(".") == 1
            for name, source in binding.items()
        ):
            raise ValueError("panel input_binding contains an invalid entry")
        if len(set(binding.values())) != len(binding):
            raise ValueError("panel input_binding aliases one payload value")
        if set(binding.values()) != set(available):
            raise ValueError(
                "panel input_binding must cover every payload/scalar exactly once"
            )
        inputs[depth_role] = {
            name: available[source] for name, source in binding.items()
        }
    return inputs


def load_formal_input_panel_depth(
    package_dir: str | Path,
    *,
    depth_role: str,
    device: str,
) -> dict[str, Any]:
    """Load one explicitly selected depth on the requested device."""
    inputs = load_formal_input_panel_inputs(package_dir)
    if depth_role not in inputs:
        raise ValueError(
            f"depth role {depth_role!r} is not declared by the panel package"
        )
    return {
        name: value.to(device=device) if isinstance(value, torch.Tensor) else value
        for name, value in inputs[depth_role].items()
    }


def panel_payload_entry(
    path: Path, depths: Mapping[str, Mapping[str, torch.Tensor]]
) -> dict[str, Any]:
    roles = _validate_depth_roles(list(depths))
    return {
        "file": path.name,
        "file_sha256": file_sha256(path),
        "depth_specs": {
            role: {
                name: tensor_spec(tensor)
                for name, tensor in sorted(depths[role].items())
            }
            for role in roles
        },
    }


def write_panel_payload(
    path: str | Path,
    *,
    kind: str,
    depths: Mapping[str, Mapping[str, torch.Tensor]],
) -> dict[str, Any]:
    path = Path(path)
    if kind not in _PAYLOAD_KINDS:
        raise ValueError(f"unsupported panel payload kind {kind!r}")
    roles = _validate_depth_roles(list(depths))
    copied: dict[str, dict[str, torch.Tensor]] = {}
    for role in roles:
        values = depths[role]
        if (
            not isinstance(values, Mapping)
            or not values
            or not all(
                isinstance(name, str) and name and isinstance(tensor, torch.Tensor)
                for name, tensor in values.items()
            )
        ):
            raise ValueError(f"panel writer received invalid {kind}.{role} tensors")
        copied[role] = {
            name: tensor.detach().to("cpu").contiguous()
            for name, tensor in values.items()
        }
        for name, tensor in copied[role].items():
            if tensor.is_complex():
                raise ValueError(
                    f"panel writer does not support complex tensor {kind}.{role}.{name}"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": PANEL_TENSOR_SCHEMA, "kind": kind, "depths": copied}, path)
    return panel_payload_entry(path, copied)


__all__ = [
    "DEPTH_ROLES",
    "PANEL_MANIFEST_SCHEMA",
    "PANEL_TENSOR_SCHEMA",
    "load_formal_input_panel_depth",
    "load_formal_input_panel_inputs",
    "load_formal_input_panel_manifest",
    "panel_payload_entry",
    "phase_precision_context",
    "source_meta_for_precision",
    "write_panel_payload",
]
