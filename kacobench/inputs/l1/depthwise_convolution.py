# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the frozen KACo L1 ``depthwise_convolution`` scoring inputs.

This module is write-time input materialization only.  It never imports a model
implementation or loads a checkpoint.  Reference, evaluation, and scoring policy
are outside this case-authoring module.  Pinned L3 artifacts and exact source operators provide the
convolution geometry and shape/dtype provenance in the manifest; the code
directly generates the public feature (``X``) and per-channel kernel (``W``)
operands.  Every random component uses an independently derived seed so generator
output is insensitive to unrelated draw order.

The public operation is a depthwise convolution: one independent kernel per
channel (``groups == channels``).  The normalization, GLU gate, activation, and
deformable sampling that surround the convolution in the source models occur only
inside the input-distribution generators or are excluded entirely.

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from kacobench.inputs.l1 import _common
from kacobench.inputs.l1._common import rand as _rand, randn as _randn


_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class DepthwiseConvContractError(ValueError):
    """The manifest or a materialized input violates the frozen contract."""


@dataclass(frozen=True)
class DepthwiseConvInstance:
    """One evaluator-owned numerical reroll at one public input's concrete shape.

    ``x`` is the runtime feature operand; ``weight`` and ``bias`` are the fixed
    per-channel kernel (and optional bias) exposed by the case boundary.
    """

    input_id: str
    shape_id: str
    sample_index: int
    x: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None
    spatial_rank: int
    conv_spec: Mapping[str, Any]

    @property
    def channels(self) -> int:
        return int(self.x.shape[1])


_require = partial(_common.require, error=DepthwiseConvContractError)


# CV-D02's dynamic Conformer encoder length T is bound by
# the frozen FLEURS deu->eng front-end frame-length statistic. The exact
# SeamlessM4T feature extractor (center=false, frame_length=400, hop=160) gives
# F = 1 + floor((N-400)/160), then its stride=2 adjacent-frame stacking gives
# effective T = floor(F/2). CV-D02 is traced independently through the
# length-preserving feature projection to the post-GLU Conformer branch.


_input_row = partial(
    _common.input_row, error=DepthwiseConvContractError, label="input_id"
)


_shape_row = partial(_common.shape_row, error=DepthwiseConvContractError)


# Public per-module name; raises this module's contract error.
derive_component_seed = partial(
    _common.derive_component_seed, error=DepthwiseConvContractError
)


def _per_channel_gains(
    channels: int, seed: int, *, low: float = 0.5, high: float = 2.0
) -> torch.Tensor:
    """Persistent per-channel scale variation; a depthwise property, not correlation."""

    return low + (high - low) * _rand((channels,), seed)


def _smooth_time(signal: torch.Tensor, correlation_time: float) -> torch.Tensor:
    """Impose mild temporal correlation with a fixed depthwise smoothing kernel.

    The kernel is a normalized triangular window; it is a distribution-shaping
    step inside the input generator, not the public convolution.
    """

    if correlation_time <= 1.0:
        return signal
    width = int(2 * math.ceil(correlation_time) + 1)
    ramp = torch.arange(width, dtype=torch.float32) - (width - 1) / 2.0
    window = torch.clamp(1.0 - ramp.abs() / (correlation_time + 1.0), min=0.0)
    window = (window / window.sum()).reshape(1, 1, width)
    channels = signal.shape[1]
    kernel = window.expand(channels, 1, width).contiguous()
    padded = F.pad(signal, ((width - 1) // 2, (width - 1) // 2), mode="replicate")
    return F.conv1d(padded, kernel, groups=channels)


def _smooth_space(signal: torch.Tensor, correlation: float) -> torch.Tensor:
    """Impose mild 2D spatial correlation with a fixed separable smoothing kernel."""

    if correlation <= 1.0:
        return signal
    width = int(2 * math.ceil(correlation) + 1)
    ramp = torch.arange(width, dtype=torch.float32) - (width - 1) / 2.0
    line = torch.clamp(1.0 - ramp.abs() / (correlation + 1.0), min=0.0)
    line = line / line.sum()
    window = torch.outer(line, line).reshape(1, 1, width, width)
    channels = signal.shape[1]
    kernel = window.expand(channels, 1, width, width).contiguous()
    pad = (width - 1) // 2
    padded = F.pad(signal, (pad, pad, pad, pad), mode="replicate")
    return F.conv2d(padded, kernel, groups=channels)


def _projected_signed_channels_1d(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    batch, channels, length = (
        int(shape["batch"]),
        int(shape["channels"]),
        int(shape["length"]),
    )
    innovations = _randn(
        (batch, channels, length),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "feature/innovations"
        ),
    )
    gains = _per_channel_gains(
        channels,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "feature/channel_gains"
        ),
    )
    # Signed projected input with persistent per-channel scale variation.  No
    # normalization is applied: the source boundary is a linear projection output.
    return innovations * gains.reshape(1, channels, 1)


def _glu_gated_temporal_1d(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["generator"]
    batch, channels, length = (
        int(shape["batch"]),
        int(shape["channels"]),
        int(shape["length"]),
    )
    correlation = float(params.get("correlation_time", 1.0))
    # Generate the pre-GLU 2C temporally correlated branch, then apply the exact
    # GLU boundary transform.  Upstream learned linears are never executed.
    pre_glu = _randn(
        (batch, 2 * channels, length),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "feature/pre_glu"
        ),
    )
    pre_glu = _smooth_time(
        pre_glu,
        correlation,
    )
    gains = _per_channel_gains(
        2 * channels,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "feature/channel_gains"
        ),
    )
    pre_glu = pre_glu * gains.reshape(1, 2 * channels, 1)
    return F.glu(pre_glu, dim=1)


def _normalized_correlated_visual_2d(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["generator"]
    batch, channels = int(shape["batch"]), int(shape["channels"])
    height, width = int(shape["height"]), int(shape["width"])
    innovations = _randn(
        (batch, channels, height, width),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "feature/innovations"
        ),
    )
    innovations = _smooth_space(
        innovations, float(params.get("spatial_correlation", 1.0))
    )
    feature = innovations
    # Exact LayerNorm over the channel axis (InternImage normalizes channels-last
    # before the DCNv3 depthwise convolution).
    eps = float(params.get("layernorm_eps", 1e-6))
    mean = feature.mean(dim=1, keepdim=True)
    var = feature.var(dim=1, unbiased=False, keepdim=True)
    return (feature - mean) * torch.rsqrt(var + eps)


def _generate_feature(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    kind = profile["generator"]["kind"]
    if kind == "projected_signed_channels_1d":
        return _projected_signed_channels_1d(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
    if kind == "glu_gated_temporal_1d":
        return _glu_gated_temporal_1d(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
    if kind == "normalized_correlated_visual_2d":
        return _normalized_correlated_visual_2d(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
    raise DepthwiseConvContractError(
        f"{profile['input_id']}: unsupported generator {kind}"
    )


def _kernel_fan_in(profile: Mapping[str, Any]) -> int:
    conv = profile["convolution"]
    if profile["spatial_rank"] == 1:
        return int(conv["kernel_size"])
    kh, kw = conv["kernel_size"]
    return int(kh) * int(kw)


def _ordinary_depthwise_weight(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_id, shape_id = profile["input_id"], shape["shape_id"]
    conv = profile["convolution"]
    channels = int(shape["channels"])
    fan_in = _kernel_fan_in(profile)
    half_range = math.sqrt(1.0 / fan_in)
    weight_seed = derive_component_seed(
        master_seed, input_id, shape_id, sample_index, "weight/kernel"
    )
    if profile["spatial_rank"] == 1:
        kernel_shape = (channels, 1, int(conv["kernel_size"]))
    else:
        kh, kw = conv["kernel_size"]
        kernel_shape = (channels, 1, int(kh), int(kw))
    weight = (2.0 * _rand(kernel_shape, weight_seed) - 1.0) * half_range
    bias = None
    if conv["bias"]:
        bias_seed = derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "weight/bias"
        )
        bias = (2.0 * _rand((channels,), bias_seed) - 1.0) * half_range
    return weight, bias


def _spec_for_shape(
    profile: Mapping[str, Any], shape: Mapping[str, Any]
) -> dict[str, Any]:
    """Concrete conv geometry (with resolved channel count) for one instance."""

    conv = dict(profile["convolution"])
    channels = int(shape["channels"])
    conv["in_channels"] = channels
    conv["out_channels"] = channels
    conv["groups"] = channels
    return conv


def depthwise_conv_apply(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv: Mapping[str, Any],
    spatial_rank: int,
) -> torch.Tensor:
    """Reference depthwise convolution used by the structure/invariant tests.

    This is the public operation defined by the manifest.  It is provided so the
    materialized operands can be exercised (shape/dtype/causality invariants); it
    is not an evaluation or scoring contract.
    """

    groups = int(conv["groups"])
    if spatial_rank == 1:
        left = int(conv["left_pad"])
        right = int(conv["right_pad"])
        padded = F.pad(x, (left, right))
        return F.conv1d(
            padded, weight, bias, stride=1, padding=0, dilation=1, groups=groups
        )
    pad_h, pad_w = conv["padding"]
    return F.conv2d(
        x,
        weight,
        bias,
        stride=(1, 1),
        padding=(int(pad_h), int(pad_w)),
        dilation=(1, 1),
        groups=groups,
    )


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    shape_override: tuple[int, ...] | None = None,
) -> DepthwiseConvInstance:
    """Generate the public X/W tensors for one READY instance.

    ``shape_override`` exists only for dimension-reduced contract/CPU tests: it is
    ``(channels, length)`` for 1D or ``(channels, height, width)`` for 2D.  A
    scoring runner must leave it as ``None``.  BLOCKED inputs cannot be
    materialized.
    """

    profile = _input_row(manifest, input_id)
    _require(
        profile["materialization_status"] == "READY",
        f"{input_id}: input is BLOCKED and cannot be materialized",
    )
    spatial_rank = int(profile["spatial_rank"])
    original_shape = _shape_row(profile, shape_id)
    _require(
        0 <= sample_index < original_shape["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )
    if shape_override is None:
        shape: Mapping[str, Any] = original_shape
    else:
        if spatial_rank == 1:
            _require(
                type(shape_override) is tuple
                and len(shape_override) == 2
                and all(type(v) is int and v > 0 for v in shape_override),
                "1D shape_override must be a positive (channels, length) tuple",
            )
            shape = dict(
                original_shape, channels=shape_override[0], length=shape_override[1]
            )
        else:
            _require(
                type(shape_override) is tuple
                and len(shape_override) == 3
                and all(type(v) is int and v > 0 for v in shape_override),
                "2D shape_override must be a positive (channels, height, width) tuple",
            )
            shape = dict(
                original_shape,
                channels=shape_override[0],
                height=shape_override[1],
                width=shape_override[2],
            )

    feature = _generate_feature(
        profile, shape, master_seed=master_seed, sample_index=sample_index
    )
    weight, bias = _ordinary_depthwise_weight(
        profile, shape, master_seed=master_seed, sample_index=sample_index
    )
    dtype = _DTYPES[profile["dtype"]]
    target = torch.device(device)
    x = feature.to(dtype=dtype).contiguous().to(device=target)
    w = weight.to(dtype=dtype).contiguous().to(device=target)
    b = (
        bias.to(dtype=dtype).contiguous().to(device=target)
        if bias is not None
        else None
    )
    conv_spec = _spec_for_shape(profile, shape)
    instance = DepthwiseConvInstance(
        input_id, shape_id, sample_index, x, w, b, spatial_rank, conv_spec
    )
    channels = int(shape["channels"])
    _require(
        int(x.shape[1]) == channels,
        f"{input_id}/{shape_id}: materialized channel mismatch",
    )
    _require(
        int(w.shape[0]) == channels and int(w.shape[1]) == 1,
        f"{input_id}/{shape_id}: kernel must be per-channel",
    )
    finite = torch.isfinite(x).all().item() and torch.isfinite(w).all().item()
    finite = finite and (b is None or torch.isfinite(b).all().item())
    _require(bool(finite), f"{input_id}/{shape_id}: nonfinite generated operand")
    return instance
