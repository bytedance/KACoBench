# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared readers for frozen L3 assets: JSONL leaves, local checkpoint snapshots, recipes.

Each task module keeps its own error type and message; these helpers hold only the
common parsing and path layout. Importing this module does not load Torch.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from kacobench import asset_paths


# --------------------------------------------------------------------------- #
# JSONL leaves                                                                 #
# --------------------------------------------------------------------------- #
def parse_jsonl(raw: bytes) -> list[Any]:
    """Decode every line of ``raw`` as one JSON value (decode errors propagate unchanged)."""
    return [json.loads(line) for line in raw.splitlines()]


def require_object_rows(
    rows: list[Any], expected_rows: int, error: BaseException
) -> list[dict[str, Any]]:
    """Return ``rows`` when there are exactly ``expected_rows`` JSON objects, else raise ``error``."""
    if len(rows) != expected_rows or any(type(row) is not dict for row in rows):
        raise error
    return rows


# --------------------------------------------------------------------------- #
# local checkpoint snapshots                                                   #
# --------------------------------------------------------------------------- #
def hf_snapshot_dir(root: Path, model: str, revision: str) -> Path:
    """``<root>/models--<org>--<name>/snapshots/<revision>`` (the Hub cache layout that
    :func:`kacobench.asset_paths.pin_hf_snapshot` pins)."""
    return root / f"models--{model.replace('/', '--')}" / "snapshots" / revision


def required_hf_snapshot(model: str, revision: str, unset_error: BaseException) -> Path:
    """The Hub-layout snapshot path under the required checkpoint root.

    Raises ``unset_error`` (with its context suppressed) when the root is not configured; the
    path itself is not checked.
    """
    try:
        cache = asset_paths.checkpoint_cache(required=True)
    except asset_paths.AssetRootUnset:
        raise unset_error from None
    return hf_snapshot_dir(cache, model, revision)


def find_local_snapshot(
    model: str,
    revision: str,
    *,
    missing: str,
    required: Iterable[str] = (),
    any_of: Iterable[str] = (),
    validate_config: Callable[[Mapping[str, Any]], None] | None = None,
) -> Path:
    """First complete local snapshot of ``model@revision`` under the checkpoint root.

    Tries ``<root>/<org>--<name>/<revision>`` and then the Hub layout. A candidate is complete
    when it is a directory holding every ``required`` file and, if ``any_of`` is given, at least
    one of those files. ``validate_config`` receives the parsed ``config.json`` of the first
    complete candidate and raises on an architecture mismatch. Raises ``RuntimeError(missing)``
    when no candidate is complete.
    """
    root = asset_paths.checkpoint_cache()
    required = tuple(required)
    any_of = tuple(any_of)
    for path in (
        root / model.replace("/", "--") / revision,
        hf_snapshot_dir(root, model, revision),
    ):
        if not path.is_dir() or not all((path / name).is_file() for name in required):
            continue
        if any_of and not any((path / name).is_file() for name in any_of):
            continue
        if validate_config is not None:
            validate_config(
                json.loads((path / "config.json").read_text(encoding="utf-8"))
            )
        return path
    raise RuntimeError(missing)


# --------------------------------------------------------------------------- #
# model recipes                                                                #
# --------------------------------------------------------------------------- #
def as_model_recipe(value: Any) -> Any:
    """Return ``value`` if it is a ``ModelRecipe``, else build one from the mapping."""
    from kacobench.evaluation.checkpoint import ModelRecipe

    return (
        value
        if isinstance(value, ModelRecipe)
        else ModelRecipe.from_mapping(dict(value))
    )


__all__ = [
    "as_model_recipe",
    "find_local_snapshot",
    "hf_snapshot_dir",
    "parse_jsonl",
    "require_object_rows",
    "required_hf_snapshot",
]
