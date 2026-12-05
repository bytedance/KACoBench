# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic selection helpers for dataset preparation."""

from __future__ import annotations

import hashlib
from typing import Iterable

from .manifest import AssetError


FIXED_SEED = 20260820


def stable_hash_order(values: Iterable[str], *, namespace: str) -> tuple[str, ...]:
    """Return exact strings ordered by a seed-keyed, content-stable digest."""

    materialized = tuple(values)
    if len(set(materialized)) != len(materialized):
        raise AssetError("stable-hash identities must be unique")
    return tuple(
        sorted(
            materialized,
            key=lambda value: (
                hashlib.sha256(
                    f"{FIXED_SEED}|{namespace}|{value}".encode("utf-8")
                ).digest(),
                value,
            ),
        )
    )


def inclusive_equidistant_indices(
    candidate_count: int, selected_count: int
) -> tuple[int, ...]:
    """Select inclusive endpoints using exact integer nearest-point spacing."""

    denominator = selected_count - 1
    last = candidate_count - 1
    indices = tuple(
        (index * last + denominator // 2) // denominator
        for index in range(selected_count)
    )
    if indices[0] != 0 or indices[-1] != last or len(set(indices)) != selected_count:
        raise AssetError("equidistant index geometry is invalid")
    return indices
