# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Private helpers shared by the KACo L1 input generators.

Every helper here is behavior-preserving for the generators that import it: the
seed derivation, the CPU fp32 draws and the manifest lookups are the exact code
each generator previously carried inline.  Per-generator differences (contract
error class, lookup message) are explicit parameters.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import torch


SEED_NAMESPACE = "kaco-l1"


def require(condition: bool, message: str, error: type[Exception] = ValueError) -> None:
    if not condition:
        raise error(message)


def hash_component_seed(*fields: str) -> int:
    """SHA-256 over the US-separated ``(namespace, *fields)`` truncated to 63 bits."""

    joined = "\x1f".join((SEED_NAMESPACE, *fields))
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def derive_component_seed(
    master_seed: int,
    input_id: str,
    shape_id: str,
    sample_index: int,
    component: str,
    *,
    error: type[Exception] = ValueError,
) -> int:
    """Derive one 63-bit component seed from evaluator-private material.

    The derivation matches the frozen L1 seed contract: SHA-256 over the
    US-separator join of ``(namespace, master_seed, input, shape, sample,
    component)`` truncated to 63 bits.  Every operand has a distinct component
    label, so adding, deleting, or reordering another draw cannot change it.
    """

    require(type(master_seed) is int, "master_seed must be an exact integer", error)
    require(
        type(sample_index) is int and sample_index >= 0,
        "sample_index must be nonnegative",
        error,
    )
    return hash_component_seed(
        str(master_seed), input_id, shape_id, str(sample_index), component
    )


def generator(seed: int) -> torch.Generator:
    value = torch.Generator(device="cpu")
    value.manual_seed(seed)
    return value


def randn(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Standard-normal fp32 draw on CPU with an explicit per-component seed."""

    return torch.randn(
        shape, dtype=torch.float32, generator=generator(seed), device="cpu"
    )


def rand(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Uniform ``[0,1)`` fp32 draw on CPU with an explicit per-component seed."""

    return torch.rand(
        shape, dtype=torch.float32, generator=generator(seed), device="cpu"
    )


def input_row(
    manifest: Mapping[str, Any],
    input_id: str,
    *,
    error: type[Exception],
    label: str,
) -> Mapping[str, Any]:
    """Return the manifest profile row for ``input_id``.

    ``label`` is the noun used in the lookup error (for example
    ``"dense_gemm input_id"``).
    """

    for row in manifest["inputs"]:
        if row["input_id"] == input_id:
            return row
    raise error(f"unknown {label}: {input_id}")


def shape_row(
    profile: Mapping[str, Any], shape_id: str, *, error: type[Exception]
) -> Mapping[str, Any]:
    for shape in profile["shapes"]:
        if shape["shape_id"] == shape_id:
            return shape
    raise error(f"{profile['input_id']}: unknown shape_id {shape_id}")
