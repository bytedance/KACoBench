# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.l2.oracles.conv — strided channel-GLU convolution reference oracle."""

from __future__ import annotations

from typing import Any

import torch


def _convolution_output(case_input: dict[str, Any], *, dtype) -> torch.Tensor:
    tensors = case_input
    x = tensors["x"].to(torch.float32)
    weight = tensors["weight"].to(torch.float32)
    operation = str(tensors.get("operation", ""))
    if operation == "strided_glu_conv1d":
        if x.ndim != 3 or weight.ndim != 3 or int(weight.shape[0]) % 2:
            raise ValueError("strided_glu_conv1d requires x[B,C,T] and weight[2C,C,K]")
        projected = torch.nn.functional.conv1d(
            x.to(dtype),
            weight.to(dtype),
            tensors["bias"].to(dtype),
            stride=int(tensors["stride"]),
            padding=int(tensors["padding"]),
        )
        value, gate = projected.chunk(2, dim=1)
        return (value * torch.sigmoid(gate)).to(dtype)
    raise ValueError(f"unsupported convolution operation: {operation!r}")
