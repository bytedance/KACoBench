# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared evaluator-owned scoring-seed schedule.

Case metadata never stores sampling counts or seed values.  The harness derives
three deterministic Case seeds from one evaluator-owned grader seed and the
formal Case identity.
"""

from __future__ import annotations

import hashlib


SCORING_SEEDS_PER_CASE = 3
_GRADER_MASTER_SEED_DOMAIN = b"kaco-l1-fixed-grader-master-v1"


def default_grader_master_seed() -> int:
    """Return the fixed built-in L1 grader seed.

    The versioned domain makes the default scoring tensors identical across
    runs and checkouts.  Keep the value in the positive signed 63-bit range;
    its high bit also separates it from public handoff proxy seeds, which are
    deliberately bounded to positive signed 31-bit integers.
    """

    bits = int.from_bytes(
        hashlib.sha256(_GRADER_MASTER_SEED_DOMAIN).digest()[:8], "big"
    )
    return (bits & ((1 << 62) - 1)) | (1 << 62)


def derive_case_scoring_seeds(
    master_seed: int, *, level: str, case_id: str
) -> tuple[int, ...]:
    if type(master_seed) is not int:
        raise ValueError("master_seed must be an integer")
    if not str(level) or not str(case_id):
        raise ValueError("level and case_id are required")
    seeds = []
    for ordinal in range(SCORING_SEEDS_PER_CASE):
        payload = "\x1f".join(
            (
                "kaco-scoring-seed-v1",
                str(master_seed),
                str(level),
                str(case_id),
                str(ordinal),
            )
        ).encode("utf-8")
        private_bits = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        # Keep every actual grading seed outside the public proxy's 31-bit range.
        seeds.append((private_bits & ((1 << 62) - 1)) | (1 << 62))
    return tuple(seeds)


__all__ = [
    "SCORING_SEEDS_PER_CASE",
    "default_grader_master_seed",
    "derive_case_scoring_seeds",
]
