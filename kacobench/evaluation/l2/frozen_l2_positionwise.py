# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Model-neutral L2 positionwise transforms anchored to active L3 sources."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def positionwise_output(
    meta: dict, ci: dict[str, Any], dtype: torch.dtype
) -> torch.Tensor:
    operation = str(ci.get("operation") or meta.get("operation"))
    if operation == "swiglu_feed_forward_separate_gate_up":
        gate = F.linear(ci["x"], ci["gate_weight"])
        up = F.linear(ci["x"], ci["up_weight"])
        return F.linear(F.silu(gate) * up, ci["out_weight"]).to(dtype)
    if operation == "swiglu_feed_forward_fused_biased":
        gate, up = F.linear(
            ci["x"],
            ci["fused_weight"],
            ci["fused_bias"],
        ).chunk(2, dim=-1)
        return F.linear(
            F.silu(gate) * up,
            ci["out_weight"],
            ci["out_bias"],
        ).to(dtype)
    hidden = F.linear(ci["x"], ci["in_weight"], ci["in_bias"])
    if operation == "gelu_feed_forward":
        variant = str(ci["activation_variant"])
        if variant not in {"exact", "gelu_new", "tanh"}:
            raise ValueError(f"unsupported GELU activation variant: {variant}")
        hidden = F.gelu(hidden, approximate="none" if variant == "exact" else "tanh")
    elif operation == "relu_feed_forward":
        hidden = F.relu(hidden)
    else:
        raise ValueError(f"unsupported positionwise operation: {operation}")
    return F.linear(hidden, ci["out_weight"], ci["out_bias"]).to(dtype)


__all__ = ["positionwise_output"]
