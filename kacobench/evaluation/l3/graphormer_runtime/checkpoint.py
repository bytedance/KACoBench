# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exact, offline-only checkpoint binding for the Microsoft Graphormer model."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class CheckpointObservation:
    path: Path
    size: int


SOURCE_REVISION = "b8ef0317f45714ab41d6089b5f8d7fc48ed45242"
OFFICIAL_URL = (
    "https://ml2md.blob.core.windows.net/graphormer-ckpts/checkpoint_best_pcqm4mv2.pt"
)
MIRROR_CONTENT_URL = (
    "https://zenodo.org/api/records/8399738/files/checkpoint_best_pcqm4mv2.pt/content"
)
CHECKPOINT_FILENAME = "checkpoint_best_pcqm4mv2.pt"

CHECKPOINT_RELATIVE_PATH = (
    f"microsoft--Graphormer/snapshots/{SOURCE_REVISION}/{CHECKPOINT_FILENAME}"
)


def _require_plain_file(path: Path) -> os.stat_result:
    if path.name != CHECKPOINT_FILENAME:
        raise ValueError(f"checkpoint filename must be {CHECKPOINT_FILENAME!r}")
    try:
        result = path.stat()
    except FileNotFoundError as exc:
        raise ValueError(f"checkpoint is absent: {path}") from exc
    if not path.is_file():
        raise ValueError(f"checkpoint is not a regular file: {path}")
    return result


def validate_checkpoint(path: str | Path) -> CheckpointObservation:
    """Check the version-pinned checkpoint is a nonempty regular file."""

    checkpoint_path = Path(path)
    result = _require_plain_file(checkpoint_path)
    if result.st_size == 0:
        raise ValueError(f"checkpoint is empty: {checkpoint_path}")
    return CheckpointObservation(path=checkpoint_path, size=result.st_size)
