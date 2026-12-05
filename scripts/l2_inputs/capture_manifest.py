# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Write one L2 formal-input panel package (payloads plus manifest).

The manifest carries only what the loader, grader and workspace builder read:
package identity, depth roles, scalars, the input binding, payload entries and
each depth's runtime precision context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from kacobench.inputs.l2.formal_input_panel import (
    PANEL_MANIFEST_SCHEMA,
    _read_json,
    write_panel_payload,
)
from kacobench.inputs.l2.materialized_l2 import materialization_panel_purpose
from scripts.l2_inputs.capture_utils import write_json

TensorsByDepth = Mapping[str, Mapping[str, torch.Tensor]]


def _runtime_precision_context(context: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the precision fields the runtime reads, with unchanged values."""
    kept = {key: context[key] for key in ("schema", "autocast", "tensor_dtypes")}
    directions = context.get("activation_directions") or {}
    boundary = directions.get("boundary_inputs") or {}
    if "tensor_dtypes" in boundary:
        kept["activation_directions"] = {
            "boundary_inputs": {"tensor_dtypes": boundary["tensor_dtypes"]}
        }
    return kept


def _derived_input_binding(
    roles: list[str],
    *,
    weights: TensorsByDepth | None,
    activations: TensorsByDepth,
    states: TensorsByDepth | None,
    semantic_scalars: Mapping[str, Any],
    depth_semantic_scalars: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, str]:
    binding: dict[str, str] = {}
    sources = [
        ("weights", weights),
        ("activations", activations),
        ("states", states),
        # The loader merges global and per-depth scalars under one prefix.
        ("semantic_scalars", {roles[0]: semantic_scalars}),
        ("semantic_scalars", depth_semantic_scalars),
    ]
    for kind, values in sources:
        for name in values[roles[0]] if values is not None else ():
            if name in binding:
                raise ValueError(f"package input name is ambiguous: {name}")
            binding[name] = f"{kind}.{name}"
    return binding


def write_package(
    package: Path,
    *,
    package_id: str,
    source_id: str,
    family: str,
    case_id: str,
    input_id: str,
    operation: str,
    semantic_scalars: Mapping[str, Any],
    activations: TensorsByDepth,
    precision_contexts: Mapping[str, Mapping[str, Any]],
    weights: TensorsByDepth | None = None,
    states: TensorsByDepth | None = None,
    depth_semantic_scalars: Mapping[str, Mapping[str, Any]] | None = None,
    input_binding: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write ``weights.pt``/``activations.pt``/``states.pt`` and ``manifest.json``.

    Depth roles follow the insertion order of ``activations``.  Without an
    explicit ``input_binding`` every tensor and scalar binds under its own name.
    """
    roles = list(activations)
    package.mkdir(parents=True)
    payloads = {
        kind: None
        if values is None
        else write_panel_payload(package / f"{kind}.pt", kind=kind, depths=values)
        for kind, values in (
            ("weights", weights),
            ("activations", activations),
            ("states", states),
        )
    }
    if input_binding is None:
        input_binding = _derived_input_binding(
            roles,
            weights=weights,
            activations=activations,
            states=states,
            semantic_scalars=semantic_scalars,
            depth_semantic_scalars=depth_semantic_scalars,
        )
    manifest: dict[str, Any] = {
        "schema": PANEL_MANIFEST_SCHEMA,
        "panel_purpose": materialization_panel_purpose(),
        "package_id": package_id,
        "source_id": source_id,
        "family": family,
        "case_id": case_id,
        "input_id": input_id,
        "operation": operation,
        "available_depth_roles": roles,
        "semantic_scalars": dict(semantic_scalars),
        "input_binding": dict(input_binding),
        "payloads": payloads,
        "depths": {
            role: {
                "precision_context": _runtime_precision_context(
                    precision_contexts[role]
                )
            }
            for role in roles
        },
    }
    if depth_semantic_scalars is not None:
        manifest["depth_semantic_scalars"] = {
            role: dict(depth_semantic_scalars[role]) for role in roles
        }
    write_json(package / "manifest.json", manifest)
    return manifest


def load_capture_template(repo_root: str | Path, package_id: str) -> dict[str, Any]:
    """Read one package's frozen identity (and precision context, if any)."""
    path = Path(repo_root) / "scripts/l2_inputs/capture_templates.json"
    matches = [
        row for row in _read_json(path)["records"] if row["package_id"] == package_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"capture template has {len(matches)} records for {package_id}"
        )
    return matches[0]
