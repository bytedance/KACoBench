# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed shared support for materialized L2 input panels.

Covers panel-purpose and depth selection, tensor hashing, asset-root
resolution, the frozen INT8 quality baselines and phase-precision contexts.
Formal runtime reads only immutable packages. Checkpoints, source data,
profiles, random generators and seeds are absent from this path. Tensor
geometry and dtype are owned by the package manifests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


PRECISION_CONTEXT_SCHEMA = "kaco_l2_phase_precision_context_v1"
PANEL_PURPOSE_ENV = "KACO_L2_PANEL_PURPOSE"
GRADER_PANEL_PURPOSE = "grader"
SELF_CHECK_PANEL_PURPOSE = "self_check"
INT8_BASELINE_SCHEMA = "kaco_l2_int8_quality_baselines_v1"
INT8_BASELINE_MANIFEST = Path("kacobench/evaluation/l2/int8_baselines/manifest.json")


_GENERIC_TENSOR_ROLES = frozenset(
    {
        "weights",
        "activations",
        "states",
        "masks",
        "routing",
        "topology",
    }
)

# Formal packages preserve the floating dtype of the frozen L3 forward.
# This allowlist is intentionally narrow: it covers the source-native execution
# dtypes currently present in the frozen 30-model roster without permitting
# arbitrary or silently promoted floating formats.
_GENERIC_CAPTURE_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
_GENERIC_TENSOR_DTYPES: dict[str, torch.dtype] = {
    **_GENERIC_CAPTURE_DTYPES,
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
}


def materialization_panel_purpose() -> str:
    """Return the closed-world purpose selected by the unified CLI."""
    purpose = os.environ.get(PANEL_PURPOSE_ENV, GRADER_PANEL_PURPOSE)
    if purpose not in {GRADER_PANEL_PURPOSE, SELF_CHECK_PANEL_PURPOSE}:
        raise ValueError(f"unsupported L2 panel purpose: {purpose!r}")
    return purpose


def selected_eligible_ranks(eligible_count: int) -> list[int]:
    """Return the frozen ranks for the active materialization purpose."""
    if (
        not isinstance(eligible_count, int)
        or isinstance(eligible_count, bool)
        or eligible_count <= 0
    ):
        raise ValueError("eligible module count must be a positive integer")
    if materialization_panel_purpose() == SELF_CHECK_PANEL_PURPOSE:
        return [min(1, eligible_count - 1)]
    return sorted({0, eligible_count // 2, eligible_count - 1})


def selected_depth_roles(eligible_count: int) -> tuple[str, ...]:
    """Name the scoring inputs selected for the active panel purpose."""
    if (
        not isinstance(eligible_count, int)
        or isinstance(eligible_count, bool)
        or eligible_count <= 0
    ):
        raise ValueError("eligible module count must be a positive integer")
    if materialization_panel_purpose() == SELF_CHECK_PANEL_PURPOSE:
        return ("self_check",)
    if eligible_count == 1:
        return ("shallow",)
    if eligible_count == 2:
        return ("shallow", "deep")
    return ("shallow", "middle", "deep")


def depth_selection_policy() -> str:
    if materialization_panel_purpose() == SELF_CHECK_PANEL_PURPOSE:
        return "ONE_FORWARD_ORDERED_ELIGIBLE_LIST_SECOND_MODULE_SINGLE_INPUT"
    return "ONE_FORWARD_ORDERED_ELIGIBLE_LIST_FIRST_MIDDLE_LAST_NO_DUPLICATION"


def materialization_row_offset() -> int:
    """Offset from a source's frozen grader-row policy.

    Source adapters apply this after their normal legality/geometry filtering,
    so self-check remains on the same real workload while selecting the next
    valid row.  It is intentionally not a random seed.
    """
    return 1 if materialization_panel_purpose() == SELF_CHECK_PANEL_PURPOSE else 0


def select_materialization_item(
    items: Sequence[Any], *, grader_index: int = 0
) -> tuple[int, Any]:
    if not items:
        raise ValueError("materialization row candidate list is empty")
    if not 0 <= grader_index < len(items):
        raise ValueError("grader row index is outside the materialization candidates")
    if materialization_panel_purpose() == GRADER_PANEL_PURPOSE:
        return grader_index, items[grader_index]
    if len(items) < 2:
        return grader_index, items[grader_index]
    index = (grader_index + 1) % len(items)
    return index, items[index]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().to("cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(b"\0")
    digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tensor_spec(value: torch.Tensor) -> dict[str, Any]:
    tensor = value.detach().to("cpu").contiguous()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "sha256": tensor_sha256(tensor),
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"required materialized-input metadata is missing: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(f"materialized-input metadata must be an object: {path}")
    return value


def grader_panel_root(case_root: Path) -> Path:
    """``assets/materialized_l2`` in the nearest ancestor of ``case_root`` that has ``assets/``."""
    for parent in (case_root, *case_root.parents):
        if (parent / "assets").is_dir():
            return parent / "assets" / "materialized_l2"
    raise FileNotFoundError(
        "cannot locate assets/ for materialized L2 inputs; run make assets"
    )


def self_check_asset_root(case_root: Path) -> Path:
    """Resolve the self-check panel beside the configured/resolved grader panel."""
    return grader_panel_root(case_root).resolve().parent / "materialized_l2_self_check"


def l2_int8_baseline(case_root: Path) -> tuple[dict[str, Any], Path]:
    """Return the frozen public record and trusted INT8 implementation for one L2 case.

    The record is keyed by the case's own identity (``cases/l2/<family>/<problem>/<case>`` from its
    ``meta.json``), and the manifest is read from the installed ``kacobench`` package. Both are
    independent of where the case folder lives, so a case projected into a scoring directory or
    graded from a separate runtime resolves to the same baseline.
    """
    from kacobench.evaluation.scoring import INT8_RELATIVE_L2_CAP

    meta = _read_json(case_root / "meta.json")
    try:
        case_key = "/".join(
            [
                "cases",
                "l2",
                *(str(meta[k]) for k in ("family", "problem_id", "case_id")),
            ]
        )
    except KeyError as exc:
        raise ValueError(f"L2 case meta lacks {exc.args[0]!r}: {case_root}") from exc
    # The directory that contains the kacobench package (a checkout or site-packages).
    package_parent = Path(__file__).resolve().parents[3]
    manifest_path = package_parent / INT8_BASELINE_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"frozen L2 INT8 baseline manifest is missing: {manifest_path}"
        )
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != INT8_BASELINE_SCHEMA:
        raise ValueError(f"unsupported L2 INT8 baseline manifest: {manifest_path}")
    cap = manifest.get("relative_l2_cap")
    if not isinstance(cap, dict) or not math.isclose(
        float(cap.get("value", float("nan"))),
        INT8_RELATIVE_L2_CAP,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError(
            "L2 INT8 baseline manifest cap differs from the scoring policy"
        )
    cases = manifest.get("cases")
    record = cases.get(case_key) if isinstance(cases, dict) else None
    if not isinstance(record, dict):
        raise FileNotFoundError(f"frozen L2 INT8 baseline is missing for {case_key}")
    relative_solution = record.get("solution")
    if not isinstance(relative_solution, str) or not relative_solution:
        raise ValueError(f"frozen L2 INT8 solution path is missing for {case_key}")
    solution_path = (package_parent / relative_solution).resolve()
    try:
        solution_path.relative_to(
            (
                package_parent / "kacobench" / "evaluation" / "l2" / "int8_baselines"
            ).resolve()
        )
    except ValueError as exc:
        raise ValueError(
            f"frozen L2 INT8 solution escapes its baseline root: {case_key}"
        ) from exc
    if not solution_path.is_file():
        raise FileNotFoundError(f"frozen L2 INT8 solution is missing: {solution_path}")
    return dict(record), solution_path


def _declared_dtype(
    value: Any, *, where: str, floating_only: bool = False
) -> torch.dtype:
    allowed = _GENERIC_CAPTURE_DTYPES if floating_only else _GENERIC_TENSOR_DTYPES
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{where} must name one of {sorted(allowed)}")
    return allowed[value]


def _validate_precision_context_shape(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != PRECISION_CONTEXT_SCHEMA:
        raise ValueError("formal generic package lacks phase precision context v1")
    autocast = value.get("autocast")
    if not isinstance(autocast, dict) or not {
        "enabled",
        "device_type",
        "dtype",
    }.issubset(autocast):
        raise ValueError(
            "precision context autocast must declare enabled/device_type/dtype"
        )
    if not isinstance(autocast["enabled"], bool):
        raise ValueError("precision context autocast.enabled must be boolean")
    if autocast["device_type"] not in {"cpu", "cuda"}:
        raise ValueError("precision context autocast.device_type must be cpu or cuda")
    if autocast["enabled"]:
        _declared_dtype(autocast["dtype"], where="autocast.dtype", floating_only=True)
    tensor_dtypes = value.get("tensor_dtypes")
    if not isinstance(tensor_dtypes, dict) or not tensor_dtypes:
        raise ValueError("precision context requires tensor_dtypes by role and name")
    for role, entries in tensor_dtypes.items():
        if (
            role not in _GENERIC_TENSOR_ROLES
            or not isinstance(entries, dict)
            or not entries
        ):
            raise ValueError(
                "precision context contains an invalid or empty tensor role"
            )
        for name, dtype_name in entries.items():
            if not isinstance(name, str) or not name:
                raise ValueError("precision-context tensor names must be non-empty")
            _declared_dtype(dtype_name, where=f"tensor_dtypes.{role}.{name}")
    return value


def _validate_precision_context_tensors(
    context: Mapping[str, Any],
    roles: Mapping[str, Mapping[str, torch.Tensor]],
) -> None:
    declared = context["tensor_dtypes"]
    actual_names = {role: set(values) for role, values in roles.items()}
    declared_names = {role: set(values) for role, values in declared.items()}
    if actual_names != declared_names:
        raise ValueError(
            f"precision-context tensor coverage mismatch: actual={actual_names}, declared={declared_names}"
        )
    for role, values in roles.items():
        for name, tensor in values.items():
            expected = _declared_dtype(
                declared[role][name], where=f"tensor_dtypes.{role}.{name}"
            )
            if tensor.is_complex():
                raise ValueError(f"formal complex tensor {role}.{name} is unsupported")
            if tensor.dtype != expected:
                raise ValueError(
                    f"formal tensor {role}.{name} dtype mismatch: {tensor.dtype} != {expected}"
                )


def validate_phase_precision_context(
    context: Any,
    roles: Mapping[str, Mapping[str, torch.Tensor]],
) -> Mapping[str, Any]:
    """Validate the runtime precision settings against tensors."""
    validated = _validate_precision_context_shape(context)
    _validate_precision_context_tensors(validated, roles)
    return validated


def build_phase_precision_context(
    *role_maps: Mapping[str, Mapping[str, torch.Tensor]],
    slot: str,
    checkpoint: str,
    revision: str,
    workload: str,
    phase: str = "inference_forward",
    autocast_enabled: bool = False,
    autocast_device_type: str = "cuda",
    autocast_dtype: str | None = None,
    explicit_casts: Sequence[Mapping[str, str]] = (),
) -> dict[str, Any]:
    """Describe the actual frozen-L3 phase precision for one materialized package.

    A materializer passes the exact role tensors it is about to serialize.  The
    resulting declaration is later checked tensor-by-tensor by the formal
    loader, so neither a package-wide dtype nor checkpoint storage dtype can
    silently stand in for the execution context.
    """
    roles: dict[str, Mapping[str, torch.Tensor]] = {}
    for mapping in role_maps:
        overlap = set(roles) & set(mapping)
        if overlap:
            raise ValueError(f"precision role maps overlap: {sorted(overlap)}")
        roles.update(mapping)
    context = {
        "schema": PRECISION_CONTEXT_SCHEMA,
        "primary_l3_provenance": {
            "slot": slot,
            "checkpoint": checkpoint,
            "revision": revision,
            "workload": workload,
            "phase": phase,
        },
        "tensor_dtypes": {
            role: {
                name: str(tensor.dtype).removeprefix("torch.")
                for name, tensor in sorted(values.items())
            }
            for role, values in sorted(roles.items())
        },
        "autocast": {
            "enabled": autocast_enabled,
            "device_type": autocast_device_type,
            "dtype": autocast_dtype if autocast_enabled else None,
        },
        "explicit_casts": [dict(item) for item in explicit_casts],
    }
    _validate_precision_context_shape(context)
    _validate_precision_context_tensors(context, roles)
    return context


__all__ = [
    "file_sha256",
    "build_phase_precision_context",
    "validate_phase_precision_context",
    "GRADER_PANEL_PURPOSE",
    "PANEL_PURPOSE_ENV",
    "PRECISION_CONTEXT_SCHEMA",
    "SELF_CHECK_PANEL_PURPOSE",
    "depth_selection_policy",
    "materialization_panel_purpose",
    "materialization_row_offset",
    "select_materialization_item",
    "grader_panel_root",
    "self_check_asset_root",
    "INT8_BASELINE_MANIFEST",
    "INT8_BASELINE_SCHEMA",
    "l2_int8_baseline",
    "selected_depth_roles",
    "selected_eligible_ranks",
    "tensor_sha256",
    "tensor_spec",
]
