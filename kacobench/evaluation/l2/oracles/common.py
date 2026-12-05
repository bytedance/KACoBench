# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.l2.oracles.common — dtype helper + activation primitive shared by the oracles."""

from __future__ import annotations

import torch


def reference_dtype(name: str):
    normalized = name.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"unsupported reference_dtype: {name}")


def _activation(tensor, activation: str):
    if activation == "gelu":
        return torch.nn.functional.gelu(tensor)
    if activation == "relu":
        return torch.relu(tensor)
    if activation == "silu":
        return torch.nn.functional.silu(tensor)
    raise ValueError(f"unsupported activation: {activation}")
