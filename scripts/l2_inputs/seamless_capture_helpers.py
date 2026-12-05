# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen A3 identity, parity metrics and source validation for SeamlessM4T.

Shared by the speech-encoder and generation capture scripts.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F

from kacobench import asset_paths


SLOT = "A3"
CHECKPOINT_ID = "facebook/seamless-m4t-v2-large"
REVISION = "5f8cc790b19fc3f67a61c105133b20b34e3dcb76"
DATASET_KEY = "fleurs_de_en_alignment"
WORKLOAD = "frozen FLEURS German-to-English speech-to-speech generation"
PHASE = "speech_to_speech_generate"
PARITY_RELATIVE_L2 = 1e-4
PARITY_COSINE = 0.999999


def parity_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    if left.shape != right.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "pass": False,
        }
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    return {
        "shape_match": True,
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": float(delta.abs().max()),
        # Same FP32 equation; the tolerance covers roundoff from the frozen
        # fused-QKV linear and reciprocal-scale execution versus the official
        # separate projections and division.
        "pass": bool(relative_l2 <= PARITY_RELATIVE_L2 and cosine >= PARITY_COSINE),
    }


def validate_source(meta: Mapping[str, Any]) -> None:
    recipe = meta.get("model_recipe") or {}
    if (recipe.get("model"), recipe.get("revision"), recipe.get("dtype")) != (
        CHECKPOINT_ID,
        REVISION,
        "fp32",
    ):
        raise RuntimeError("A3 frozen checkpoint/revision/precision changed")
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != DATASET_KEY:
        raise RuntimeError("A3 frozen dataset changed")
    params = meta.get("parameters") or {}
    if params.get("phase") != PHASE:
        raise RuntimeError("A3 frozen phase changed")
    checkpoint = (
        asset_paths.checkpoint_cache()
        / f"models--{CHECKPOINT_ID.replace('/', '--')}"
        / "snapshots"
        / REVISION
    )
    if not checkpoint.is_dir() or not (checkpoint / "config.json").is_file():
        raise RuntimeError(
            f"the exact local snapshot is missing: {checkpoint} "
            "(pass --checkpoint-dir or prepare KACO_CHECKPOINT_CACHE)"
        )
    for name in (
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ):
        if not (checkpoint / name).is_file():
            raise RuntimeError(f"A3 checkpoint shard missing: {name}")
