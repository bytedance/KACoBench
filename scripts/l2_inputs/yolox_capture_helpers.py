# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tensor-role extraction for YOLOX-X L2 preparation."""

from __future__ import annotations

from typing import Any

import torch


def _baseconv(weights: dict[str, torch.Tensor], prefix: str, module: Any) -> None:
    if module.conv.bias is not None:
        raise RuntimeError("YOLOX BaseConv unexpectedly has convolution bias")
    weights[f"{prefix}_weight"] = module.conv.weight
    weights[f"{prefix}_bn_weight"] = module.bn.weight
    weights[f"{prefix}_bn_bias"] = module.bn.bias
    weights[f"{prefix}_bn_mean"] = module.bn.running_mean
    weights[f"{prefix}_bn_var"] = module.bn.running_var


def _csp_weights(module: Any) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    _baseconv(weights, "main", module.conv1)
    _baseconv(weights, "bypass", module.conv2)
    _baseconv(weights, "merge", module.conv3)
    bottlenecks = list(module.m.children())
    for suffix, attr in (("in", "conv1"), ("out", "conv2")):
        blocks = [getattr(block, attr) for block in bottlenecks]
        weights[f"bottleneck_{suffix}"] = torch.stack(
            [block.conv.weight for block in blocks]
        )
        for name, field in (
            ("weight", "weight"),
            ("bias", "bias"),
            ("mean", "running_mean"),
            ("var", "running_var"),
        ):
            weights[f"bottleneck_{suffix}_bn_{name}"] = torch.stack(
                [getattr(block.bn, field) for block in blocks]
            )
    return weights


def csp_contract(module: torch.nn.Module) -> dict[str, Any]:
    bottlenecks = list(module.m.children())
    shortcuts = [bool(block.use_add) for block in bottlenecks]
    if not bottlenecks or len(set(shortcuts)) != 1:
        raise ValueError("YOLOX CSPLayer bottleneck contract differs")
    return {
        "bottleneck_count": len(bottlenecks),
        "bottleneck_shortcut": shortcuts[0],
        "bn_eps": float(module.conv1.bn.eps),
    }
