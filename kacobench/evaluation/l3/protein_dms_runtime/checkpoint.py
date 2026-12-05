# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Pinned version and file layout for the selected official ESM-1v checkpoint."""

from __future__ import annotations

from pathlib import Path

MODEL_ID = "esm1v_t33_650M_UR90S_1"

CHECKPOINT_MEMBER = f"{MODEL_ID}.pt"
CHECKPOINT_S3_VERSION_ID = "W_8uUvmiCxJ2ZvmaHOZ9ISsi9n2rt0L8"
CHECKPOINT_SOURCE_URL = (
    "https://dl.fbaipublicfiles.com/fair-esm/models/esm1v_t33_650M_UR90S_1.pt"
    f"?versionId={CHECKPOINT_S3_VERSION_ID}"
)

CHECKPOINT_RELATIVE_PATH = f"{MODEL_ID}/{CHECKPOINT_S3_VERSION_ID}/{CHECKPOINT_MEMBER}"


def validate_checkpoint(path: str | Path) -> Path:
    """Check the selected model file is present and nonempty; preparation pins its version."""
    target = Path(path)
    if target.name != CHECKPOINT_MEMBER:
        raise ValueError(
            f"checkpoint member must be named exactly {CHECKPOINT_MEMBER!r}"
        )
    if not target.is_file() or target.stat().st_size == 0:
        raise ValueError("checkpoint is missing or empty")
    return target
