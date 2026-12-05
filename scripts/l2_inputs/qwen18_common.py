# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic prompt-length buckets shared by Qwen-1.8B materializers."""

from __future__ import annotations

from typing import Any

GEOMETRY_CLASSES = ("short", "medium", "long")


def bucket_geometry_distribution(
    rows: list[dict[str, Any]],
    *,
    observations_per_bucket: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Rank the exact workload by token length and select fixed within-bucket ranks.

    Sorting uses ``(token_count, row_index)``.  The first remainder buckets get
    one additional row, so 512 rows split 171/171/170.  Each bucket selects the
    integer 25/50/75%-style ranks ``j*(n-1)/(k+1)`` for j=1..k.  No random seed,
    hand-written length threshold or same-length sample search is involved.
    Returns the selected rows per geometry class in within-bucket rank order.
    """
    if observations_per_bucket <= 0:
        raise ValueError("observations_per_bucket must be positive")
    if not rows or len({int(row["row_index"]) for row in rows}) != len(rows):
        raise ValueError("Qwen geometry distribution requires distinct workload rows")
    ordered = sorted(
        rows, key=lambda row: (int(row["token_count"]), int(row["row_index"]))
    )
    if any(int(row["token_count"]) <= 0 for row in ordered):
        raise ValueError("Qwen geometry distribution contains an invalid token count")
    base, remainder = divmod(len(ordered), len(GEOMETRY_CLASSES))
    sizes = [base + (1 if index < remainder else 0) for index in range(3)]
    if min(sizes) < observations_per_bucket:
        raise ValueError("Qwen geometry buckets are too small for three observations")
    result: dict[str, list[dict[str, Any]]] = {}
    offset = 0
    for geometry_class, size in zip(GEOMETRY_CLASSES, sizes, strict=True):
        bucket = ordered[offset : offset + size]
        within_ranks = [
            ((index + 1) * (size - 1)) // (observations_per_bucket + 1)
            for index in range(observations_per_bucket)
        ]
        if len(set(within_ranks)) != observations_per_bucket:
            raise ValueError("Qwen geometry selection ranks are not distinct")
        result[geometry_class] = [bucket[index] for index in within_ranks]
        offset += size
    if offset != len(ordered):
        raise AssertionError("Qwen geometry buckets do not cover the workload")
    return result
