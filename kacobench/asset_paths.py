# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""The one resolver for the three L3 asset roots (checkpoints, datasets, sources).

Each root is ``env KACO_<NAME>_CACHE`` (an empty value counts as unset) > the checkout's
``assets/<name>`` directory, which ``prepare_assets`` links to the prepared asset root. Model,
dataset and source locations below a root follow the prepared layout; there are no per-model
overrides.

This module is stdlib-only and lives at the package root, so it is also present in the
answer-free solver workspace (where the checkout root is the workspace).
"""

from __future__ import annotations

import os
from pathlib import Path

# parents[1] = checkout root (this file is kacobench/asset_paths.py).
REPO_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_ENV = "KACO_CHECKPOINT_CACHE"
DATASET_ENV = "KACO_DATASET_CACHE"
SOURCE_ENV = "KACO_SOURCE_CACHE"


class AssetRootUnset(ValueError):
    """Raised when a caller requires an explicitly configured asset root."""


def _configured(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _root(
    names: tuple[str, ...], default: str, required: bool, repo_root: str | Path | None
) -> Path:
    value = _configured(*names)
    if value:
        return Path(value)
    if required:
        raise AssetRootUnset(f"{names[0]} must name the prepared asset root")
    return Path(repo_root if repo_root is not None else REPO_ROOT) / "assets" / default


def checkpoint_cache(
    *, required: bool = False, repo_root: str | Path | None = None
) -> Path:
    """The checkpoint root. ``required`` refuses the checkout default; ``repo_root`` replaces
    this package's checkout as the default location."""
    return _root((CHECKPOINT_ENV,), "checkpoints", required, repo_root)


def dataset_cache(
    *, required: bool = False, repo_root: str | Path | None = None
) -> Path:
    """The dataset root (holds one directory per dataset key, including labels)."""
    return _root((DATASET_ENV,), "datasets", required, repo_root)


def source_cache(
    *, required: bool = False, repo_root: str | Path | None = None
) -> Path:
    """The pinned upstream source root."""
    return _root((SOURCE_ENV,), "sources", required, repo_root)


def configure_repo_asset_paths(repo_root: str | Path) -> None:
    """Use the checkout's prepared asset links unless the caller chose other paths.

    ``make assets`` binds machine-local caches under ``assets``. Grading entry points call this
    once, inside their own process, so users need no shell exports and no persistent system
    configuration changes."""
    inputs = Path(repo_root).resolve() / "assets"
    os.environ.setdefault(CHECKPOINT_ENV, str(inputs / "checkpoints"))
    os.environ.setdefault(DATASET_ENV, str(inputs / "datasets"))
    os.environ.setdefault(SOURCE_ENV, str(inputs / "sources"))


def pin_checkpoint_cache(path: str | Path, relative: str | Path) -> Path:
    """Select the checkpoint root that holds ``path`` at the prepared ``relative`` location.

    Capture scripts receive exact checkpoint paths. The L3 loaders resolve checkpoints through
    the prepared layout, so the root is derived from the path and verified to name the same
    location."""
    return _pin(CHECKPOINT_ENV, checkpoint_cache(), path, relative)


def pin_hf_snapshot(path: str | Path, model: str, revision: str) -> Path:
    """``pin_checkpoint_cache`` for a Hugging Face snapshot directory of ``model@revision``."""
    leaf = model.replace("/", "--")
    return pin_checkpoint_cache(path, Path(f"models--{leaf}", "snapshots", revision))


def pin_source_cache(path: str | Path, relative: str | Path) -> Path:
    """Select the source root that holds ``path`` at the prepared ``relative`` location."""
    return _pin(SOURCE_ENV, source_cache(), path, relative)


def _pin(name: str, current: Path, path: str | Path, relative: str | Path) -> Path:
    path, relative = Path(path), Path(relative)
    parts = relative.parts
    if parts and len(path.parts) > len(parts) and path.parts[-len(parts) :] == parts:
        root = Path(*path.parts[: -len(parts)])
    elif (current / relative).resolve() == path.resolve():
        # e.g. a resolved Hub snapshot file (a blob) that the current root already names
        root = current
    else:
        raise ValueError(
            f"{path} is not in the prepared asset layout (expected <root>/{relative})"
        )
    os.environ[name] = str(root)
    return root


__all__ = [
    "AssetRootUnset",
    "CHECKPOINT_ENV",
    "DATASET_ENV",
    "REPO_ROOT",
    "SOURCE_ENV",
    "checkpoint_cache",
    "configure_repo_asset_paths",
    "dataset_cache",
    "pin_checkpoint_cache",
    "pin_hf_snapshot",
    "pin_source_cache",
    "source_cache",
]
