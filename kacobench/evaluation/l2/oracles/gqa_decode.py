# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Reference for prepared-QKV GQA decode with cache append."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _grouped_query_decode_output(
    case_input: dict[str, Any], *, dtype: torch.dtype
) -> torch.Tensor:
    """Prepared-QKV GQA decode core with same-trajectory cache append."""
    q = case_input["q"].to(dtype)
    current_k = case_input["current_k"].to(dtype)
    current_v = case_input["current_v"].to(dtype)
    prior_k = case_input["prior_k"].to(dtype)
    prior_v = case_input["prior_v"].to(dtype)
    if q.ndim != 4 or q.shape[2] != 1:
        raise ValueError(
            "GQA decode core requires q shaped [batch, heads, 1, head_dim]"
        )
    if current_k.shape != current_v.shape or current_k.shape[2] != 1:
        raise ValueError("current K/V must share [batch, kv_heads, 1, head_dim]")
    if prior_k.shape != prior_v.shape:
        raise ValueError("prior K/V cache shapes must match")
    if (
        prior_k.shape[:2] != current_k.shape[:2]
        or prior_k.shape[3] != current_k.shape[3]
    ):
        raise ValueError("prior and current K/V geometry differs")
    if q.shape[0] != current_k.shape[0] or q.shape[-1] != current_k.shape[-1]:
        raise ValueError("query and K/V geometry differs")
    if q.shape[1] % current_k.shape[1]:
        raise ValueError("query heads must be an integer multiple of K/V heads")
    updated_k = torch.cat((prior_k, current_k), dim=2)
    updated_v = torch.cat((prior_v, current_v), dim=2)
    repeat = q.shape[1] // updated_k.shape[1]
    keys = updated_k.repeat_interleave(repeat, dim=1)
    values = updated_v.repeat_interleave(repeat, dim=1)
    scores = torch.matmul(q, keys.transpose(-1, -2)) * float(
        case_input["attention_scale"]
    )
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    context = torch.matmul(probabilities, values)
    return torch.cat(
        (context.reshape(-1), updated_k.reshape(-1), updated_v.reshape(-1))
    ).to(dtype)
