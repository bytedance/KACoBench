# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the frozen KACo L1 regular_convolution inputs.

This is case-authoring input generation only. It does not define references,
accuracy, candidates, timing, speedup, aggregation, a runner, or GPU execution.
Pinned L3 metadata and official source configs determine geometry; papers and
exact boundary transforms determine numerical and structural properties.

The public operands are the boundary-shaped activation X and effective regular
convolution kernel W (plus optional bias). CV-R03 is the same reroll's CV-R02
output; CV-R05 is the same reroll's first Octo ConvWS->GroupNorm->ReLU output;
CV-R08 retains two aligned branches; CV-R09 retains four native/projected/
resized pyramid branches. Every stochastic component has an independently
derived evaluator-private seed, so draw order cannot affect another component.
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


# CV-R01's encoder-frame length T is bound by the frozen FLEURS
# front-end frame-length statistic (see length_provenance).
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class RegularConvContractError(ValueError):
    """A manifest or materialized input violates the authoring contract."""


@dataclass(frozen=True)
class RegularConvInstance:
    """One evaluator-owned numerical reroll at one public concrete shape."""

    input_id: str
    shape_id: str
    sample_index: int
    x: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None
    spatial_rank: int
    conv_spec: Mapping[str, Any]
    components: Mapping[str, Any]

    @property
    def in_channels(self) -> int:
        return int(self.x.shape[1])


_require = partial(_common.require, error=RegularConvContractError)


# CV-R01's dynamic encoder-frame length T is bound by a
# frozen FLEURS deu->eng front-end frame-length statistic: the exact SeamlessM4T-v2
# feature extractor (center=false, frame_length=400, hop=160) frame count
# F = 1 + floor((N-400)/160). Its pinned stride=2 adjacent-frame stacking maps
# the effective mask to T = floor(F/2). CV-R01 is traced independently through
# the length-preserving feature projection and Conformer encoder to the adapter
# input; no other input supplies its boundary length.


_input_row = partial(
    _common.input_row, error=RegularConvContractError, label="input_id"
)


_shape_row = partial(_common.shape_row, error=RegularConvContractError)


# Public per-module name; raises this module's contract error.
derive_component_seed = partial(
    _common.derive_component_seed, error=RegularConvContractError
)


def _seed(
    master_seed: int,
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    sample_index: int,
    component: str,
) -> int:
    return derive_component_seed(
        master_seed, profile["input_id"], shape["shape_id"], sample_index, component
    )


def _smooth_space(x: torch.Tensor, correlation: float) -> torch.Tensor:
    if correlation <= 1.0:
        return x
    width = int(2 * math.ceil(correlation) + 1)
    axis = torch.arange(width, dtype=torch.float32) - (width - 1) / 2
    line = torch.clamp(1.0 - axis.abs() / (correlation + 1.0), min=0.0)
    line /= line.sum()
    kernel = (
        torch.outer(line, line)
        .reshape(1, 1, width, width)
        .expand(x.shape[1], 1, width, width)
    )
    pad = (width - 1) // 2
    return F.conv2d(
        F.pad(x, (pad, pad, pad, pad), mode="replicate"), kernel, groups=x.shape[1]
    )


def _smooth_time(x: torch.Tensor, correlation: float) -> torch.Tensor:
    """Impose mild temporal correlation on a [B,C,T] signal (fixed triangular window)."""
    if correlation <= 1.0:
        return x
    width = int(2 * math.ceil(correlation) + 1)
    axis = torch.arange(width, dtype=torch.float32) - (width - 1) / 2
    line = torch.clamp(1.0 - axis.abs() / (correlation + 1.0), min=0.0)
    line /= line.sum()
    kernel = line.reshape(1, 1, width).expand(x.shape[1], 1, width).contiguous()
    pad = (width - 1) // 2
    return F.conv1d(F.pad(x, (pad, pad), mode="replicate"), kernel, groups=x.shape[1])


def _layernorm_channels_1d(x: torch.Tensor, eps: float) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, unbiased=False, keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps)


def _r01_feature(profile, shape, sample_index, master_seed):
    """Seamless adapter post-LayerNorm speech sequence X[B,1024,T].

    Temporally-correlated innovations with persistent per-channel gains, then the
    exact channel-axis LayerNorm boundary the adapter consumes.  The correlation
    time and epsilon are benchmark choices; the LayerNorm boundary and temporal
    locality are source/architecture supported.
    """
    params = profile["generator"]
    dims = (int(shape["batch"]), int(shape["channels"]), int(shape["length"]))
    pre = _randn(
        dims, _seed(master_seed, profile, shape, sample_index, "feature/innovations")
    )
    pre = _smooth_time(pre, float(params["correlation_time"]))
    gains = 0.5 + 1.5 * _rand(
        (dims[1],),
        _seed(master_seed, profile, shape, sample_index, "feature/channel_gains"),
    )
    pre = pre * gains.reshape(1, dims[1], 1)
    return _layernorm_channels_1d(pre, float(params["layernorm_eps"])), {
        "pre_layernorm": pre
    }


def _correlated_visual(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    sample_index: int,
    master_seed: int,
    *,
    component: str,
    correlation: float,
    channel_gain: bool = True,
) -> torch.Tensor:
    dims = (
        int(shape["batch"]),
        int(shape["channels"]),
        int(shape["height"]),
        int(shape["width"]),
    )
    x = _randn(
        dims,
        _seed(master_seed, profile, shape, sample_index, f"{component}/innovations"),
    )
    x = _smooth_space(x, correlation)
    if channel_gain:
        gains = 0.5 + 1.5 * _rand(
            (dims[1],),
            _seed(
                master_seed, profile, shape, sample_index, f"{component}/channel_gains"
            ),
        )
        x = x * gains.reshape(1, dims[1], 1, 1)
    return x


def _layernorm_channels(x: torch.Tensor, eps: float) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, unbiased=False, keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps)


def _groupnorm(x: torch.Tensor, requested_groups: int, eps: float) -> torch.Tensor:
    groups = math.gcd(int(x.shape[1]), requested_groups)
    return F.group_norm(x, max(1, groups), weight=None, bias=None, eps=eps)


def _fan_in(profile: Mapping[str, Any], cin: int) -> int:
    conv = profile["convolution"]
    if profile["spatial_rank"] == 1:
        return cin * int(conv["kernel_size"])
    return cin * int(conv["kernel_size"][0]) * int(conv["kernel_size"][1])


def _materialize_weight(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    sample_index: int,
    master_seed: int,
    *,
    cin: int | None = None,
    cout: int | None = None,
    component: str = "weight",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    conv = profile["convolution"]
    cin = int(shape["channels"] if cin is None else cin)
    cout = int(conv["out_channels"] if cout is None else cout)
    half_range = math.sqrt(1.0 / _fan_in(profile, cin))
    if profile["spatial_rank"] == 1:
        kernel_shape = (cout, cin, int(conv["kernel_size"]))
    else:
        kernel_shape = (
            cout,
            cin,
            int(conv["kernel_size"][0]),
            int(conv["kernel_size"][1]),
        )
    weight = (
        2
        * _rand(
            kernel_shape,
            _seed(master_seed, profile, shape, sample_index, f"{component}/kernel"),
        )
        - 1
    ) * half_range
    if profile["weight"]["kind"] == "weight_standardized_dense":
        flat = weight.reshape(cout, -1)
        eps = float(profile["weight"]["weight_standardization_eps"])
        flat = (flat - flat.mean(dim=1, keepdim=True)) / (
            flat.std(dim=1, unbiased=False, keepdim=True) + eps
        )
        # Octo's pinned StdConv returns the standardized kernel directly.  It
        # does not apply a second fan-in rescale after standardization.
        weight = flat.reshape(kernel_shape)
    bias = None
    if conv["bias"]:
        bias = (
            2
            * _rand(
                (cout,),
                _seed(master_seed, profile, shape, sample_index, f"{component}/bias"),
            )
            - 1
        ) * half_range
    return weight, bias


def regular_conv_apply(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv: Mapping[str, Any],
    spatial_rank: int,
) -> torch.Tensor:
    """Apply the public convolution inside boundary generators/tests."""
    if spatial_rank == 1:
        return F.conv1d(
            x,
            weight,
            bias,
            stride=int(conv["stride"]),
            padding=int(conv["padding"]),
            dilation=int(conv["dilation"]),
            groups=1,
        )
    return F.conv2d(
        x,
        weight,
        bias,
        stride=tuple(conv["stride"]),
        padding=tuple(conv["padding"]),
        dilation=tuple(conv["dilation"]),
        groups=1,
    )


def _bounded_image(profile, shape, sample_index, master_seed):
    params = profile["generator"]
    base = _correlated_visual(
        profile,
        shape,
        sample_index,
        master_seed,
        component="image",
        correlation=float(params["spatial_correlation"]),
    )
    contrast = _smooth_space(
        _randn(
            tuple(base.shape),
            _seed(master_seed, profile, shape, sample_index, "image/local_contrast"),
        ),
        float(params["spatial_correlation"]),
    )
    x = torch.tanh(base * (1 + float(params["local_contrast"]) * torch.tanh(contrast)))
    return x, {"unbounded_image_field": base, "local_contrast_field": contrast}


def _r02_feature(profile, shape, sample_index, master_seed):
    params = profile["generator"]
    pre = _correlated_visual(
        profile,
        shape,
        sample_index,
        master_seed,
        component="feature",
        correlation=float(params["spatial_correlation"]),
    )
    return _layernorm_channels(pre, float(params["layernorm_eps"])), {
        "pre_layernorm2d": pre
    }


def _r03_feature(manifest, profile, shape, sample_index, master_seed):
    upstream = _input_row(manifest, "CV-R02")
    target_channels = int(shape["channels"])
    full = target_channels == int(profile["convolution"]["in_channels"])
    upstream_channels = (
        int(upstream["convolution"]["in_channels"])
        if full
        else max(4, target_channels // 2)
    )
    upstream_shape = {
        "shape_id": shape["shape_id"],
        "batch": int(shape["batch"]),
        "channels": upstream_channels,
        "height": int(shape["height"]) * 2,
        "width": int(shape["width"]) * 2,
    }
    upstream_x, upstream_components = _r02_feature(
        upstream, upstream_shape, sample_index, master_seed
    )
    upstream_w, upstream_b = _materialize_weight(
        upstream,
        upstream_shape,
        sample_index,
        master_seed,
        cin=upstream_channels,
        cout=target_channels,
        component="upstream_cv_r02_weight",
    )
    upstream_conv = dict(
        upstream["convolution"],
        in_channels=upstream_channels,
        out_channels=target_channels,
    )
    x = regular_conv_apply(upstream_x, upstream_w, upstream_b, upstream_conv, 2)
    return x, {
        "upstream_x": upstream_x,
        "upstream_weight": upstream_w,
        "upstream_components": upstream_components,
        "direct_cv_r02_output": x,
    }


def _r05_feature(manifest, profile, shape, sample_index, master_seed):
    upstream = _input_row(manifest, "CV-R04")
    target_channels = int(shape["channels"])
    upstream_shape = {
        "shape_id": shape["shape_id"],
        "batch": int(shape["batch"]),
        "channels": 3,
        "height": int(shape["height"]) * 2,
        "width": int(shape["width"]) * 2,
    }
    raw, raw_components = _bounded_image(
        upstream, upstream_shape, sample_index, master_seed
    )
    w, b = _materialize_weight(
        upstream,
        upstream_shape,
        sample_index,
        master_seed,
        cin=3,
        cout=target_channels,
        component="upstream_cv_r04_effective_weight",
    )
    conv_out = regular_conv_apply(
        raw, w, b, dict(upstream["convolution"], out_channels=target_channels), 2
    )
    normalized = _groupnorm(
        conv_out,
        int(profile["generator"]["groupnorm_groups"]),
        float(profile["generator"]["groupnorm_eps"]),
    )
    x = F.relu(normalized)
    return x, {
        "raw_image": raw,
        "raw_components": raw_components,
        "first_effective_weight": w,
        "first_conv_output": conv_out,
        "post_groupnorm": normalized,
        "post_relu": x,
    }


def _r06_feature(profile, shape, sample_index, master_seed):
    params = profile["generator"]
    pre = _correlated_visual(
        profile,
        shape,
        sample_index,
        master_seed,
        component="feature",
        correlation=float(params["spatial_correlation"]),
    )
    channels = int(shape["channels"])
    scale = 0.5 + _rand(
        (channels,),
        _seed(master_seed, profile, shape, sample_index, "feature/bn_scale"),
    )
    shift = (
        2
        * _rand(
            (channels,),
            _seed(master_seed, profile, shape, sample_index, "feature/bn_shift"),
        )
        - 1
    )
    post_bn = pre * scale.reshape(1, channels, 1, 1) + shift.reshape(1, channels, 1, 1)
    return F.silu(post_bn), {
        "pre_inference_bn": pre,
        "bn_scale": scale,
        "bn_shift": shift,
        "post_bn": post_bn,
    }


def _r07_feature(profile, shape, sample_index, master_seed):
    params = profile["generator"]
    base = _correlated_visual(
        profile,
        shape,
        sample_index,
        master_seed,
        component="diffusion",
        correlation=float(params["spatial_correlation"]),
    )
    channels = int(shape["channels"])
    regime = 1 + float(params["timestep_regime_scale"]) * torch.tanh(
        _randn(
            (channels,),
            _seed(
                master_seed, profile, shape, sample_index, "diffusion/timestep_regime"
            ),
        )
    )
    conditioned = base * regime.reshape(1, channels, 1, 1)
    normalized = _groupnorm(
        conditioned, int(params["num_groups"]), float(params["groupnorm_eps"])
    )
    return F.silu(normalized), {
        "pre_norm_timestep_conditioned": conditioned,
        "timestep_regime": regime,
        "post_groupnorm": normalized,
    }


def _r08_feature(profile, shape, sample_index, master_seed):
    params = profile["generator"]
    total = int(shape["channels"])
    _require(total % 2 == 0, "CV-R08 override channels must be even")
    deep_channels = total // 2
    dims = (
        int(shape["batch"]),
        deep_channels,
        int(shape["height"]),
        int(shape["width"]),
    )
    deep = _smooth_space(
        _randn(
            dims,
            _seed(master_seed, profile, shape, sample_index, "feature/deep_branch"),
        ),
        float(params["spatial_correlation"]),
    ) * float(params["deep_shallow_scale_ratio"])
    shallow = _smooth_space(
        _randn(
            dims,
            _seed(master_seed, profile, shape, sample_index, "feature/shallow_branch"),
        ),
        float(params["spatial_correlation"]),
    )
    concatenated = torch.cat([deep, shallow], dim=1)
    normalized = _groupnorm(
        concatenated, int(params["num_groups"]), float(params["groupnorm_eps"])
    )
    return F.silu(normalized), {
        "deep_branch": deep,
        "shallow_branch": shallow,
        "concat_pre_norm": concatenated,
        "post_groupnorm": normalized,
    }


def _r09_feature(profile, shape, sample_index, master_seed):
    params = profile["generator"]
    total = int(shape["channels"])
    _require(total % 4 == 0, "CV-R09 override channels must be divisible by four")
    projected_channels = total // 4
    target_h, target_w = int(shape["height"]), int(shape["width"])
    full = total == int(profile["convolution"]["in_channels"])
    native_channels = (
        list(params["native_channels"])
        if full
        else [
            max(1, projected_channels // 8),
            max(1, projected_channels // 4),
            max(1, projected_channels // 2),
            projected_channels,
        ]
    )
    native_grids = (
        list(shape["native_grids"])
        if full
        else [
            [target_h, target_w],
            [max(1, target_h // 2), max(1, target_w // 2)],
            [max(1, target_h // 4), max(1, target_w // 4)],
            [max(1, target_h // 8), max(1, target_w // 8)],
        ]
    )
    native, projections, projection_weights, resized = [], [], [], []
    for level, (cin, grid, ratio) in enumerate(
        zip(native_channels, native_grids, params["level_scale_ratios"])
    ):
        h, w = int(grid[0]), int(grid[1])
        branch = _smooth_space(
            _randn(
                (int(shape["batch"]), cin, h, w),
                _seed(
                    master_seed,
                    profile,
                    shape,
                    sample_index,
                    f"feature/native_level_{level}",
                ),
            ),
            float(params["spatial_correlation"]),
        )
        half_range = math.sqrt(1.0 / cin)
        projection_weight = (
            2
            * _rand(
                (projected_channels, cin, 1, 1),
                _seed(
                    master_seed,
                    profile,
                    shape,
                    sample_index,
                    f"feature/projection_weight_{level}",
                ),
            )
            - 1
        ) * half_range
        projected = F.conv2d(branch, projection_weight) * float(ratio)
        aligned = F.interpolate(
            projected, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        native.append(branch)
        projection_weights.append(projection_weight)
        projections.append(projected)
        resized.append(aligned)
    return torch.cat(resized, dim=1), {
        "native_branches": tuple(native),
        "projection_weights": tuple(projection_weights),
        "projected_branches": tuple(projections),
        "resized_branches": tuple(resized),
    }


def _generate_feature(manifest, profile, shape, sample_index, master_seed):
    kind = profile["generator"]["kind"]
    if kind == "layernorm_temporal_speech_1d":
        return _r01_feature(profile, shape, sample_index, master_seed)
    if kind == "layernorm2d_correlated_visual":
        return _r02_feature(profile, shape, sample_index, master_seed)
    if kind == "chained_from_cv_r02":
        return _r03_feature(manifest, profile, shape, sample_index, master_seed)
    if kind == "bounded_natural_image_2d":
        return _bounded_image(profile, shape, sample_index, master_seed)
    if kind == "chained_post_relu_from_cv_r04":
        return _r05_feature(manifest, profile, shape, sample_index, master_seed)
    if kind == "post_bn_silu_multiscale_2d":
        return _r06_feature(profile, shape, sample_index, master_seed)
    if kind == "groupnorm_silu_diffusion_2d":
        return _r07_feature(profile, shape, sample_index, master_seed)
    if kind == "skip_concat_groupnorm_silu_2d":
        return _r08_feature(profile, shape, sample_index, master_seed)
    if kind == "upernet_four_level_project_resize_concat_2d":
        return _r09_feature(profile, shape, sample_index, master_seed)
    raise RegularConvContractError(f"{profile['input_id']}: unknown generator {kind}")


def _resolve_shape(profile, shape, shape_override):
    result = dict(shape)
    if shape_override is None:
        return result
    if int(profile["spatial_rank"]) == 1:
        _require(
            type(shape_override) is tuple
            and len(shape_override) == 2
            and all(type(v) is int and v > 0 for v in shape_override),
            "1D shape_override must be positive (channels,length)",
        )
        result.update(channels=shape_override[0], length=shape_override[1])
        return result
    _require(
        type(shape_override) is tuple
        and len(shape_override) == 3
        and all(type(v) is int and v > 0 for v in shape_override),
        "shape_override must be positive (channels,height,width)",
    )
    result.update(
        channels=shape_override[0], height=shape_override[1], width=shape_override[2]
    )
    return result


def _conv_spec(profile, shape):
    result = dict(profile["convolution"])
    result["in_channels"] = int(shape["channels"])
    groups = result.get("weight_column_groups")
    if groups is not None and sum(groups) != int(shape["channels"]):
        _require(
            int(shape["channels"]) % len(groups) == 0,
            "override cannot preserve weight groups",
        )
        result["weight_column_groups"] = [int(shape["channels"]) // len(groups)] * len(
            groups
        )
    return result


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    shape_override: tuple[int, ...] | None = None,
) -> RegularConvInstance:
    """Directly generate one public X/W input; reduced overrides are tests only.

    ``shape_override`` is ``(channels, length)`` for a rank-1 input and
    ``(channels, height, width)`` for a rank-2 input.
    """
    profile = _input_row(manifest, input_id)
    _require(profile["materialization_status"] == "READY", f"{input_id}: BLOCKED input")
    rank = int(profile["spatial_rank"])
    original = _shape_row(profile, shape_id)
    _require(
        type(sample_index) is int and 0 <= sample_index < original["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )
    shape = _resolve_shape(profile, original, shape_override)
    if input_id == "CV-R08":
        _require(int(shape["channels"]) % 2 == 0, "CV-R08 channels must be even")
    if input_id == "CV-R09":
        _require(
            int(shape["channels"]) % 4 == 0, "CV-R09 channels must divide into four"
        )
    feature, components = _generate_feature(
        manifest, profile, shape, sample_index, master_seed
    )
    weight, bias = _materialize_weight(profile, shape, sample_index, master_seed)
    dtype = _DTYPES[profile["dtype"]]
    target = torch.device(device)
    x = feature.to(dtype=dtype).contiguous().to(target)
    w = weight.to(dtype=dtype).contiguous().to(target)
    b = bias.to(dtype=dtype).contiguous().to(target) if bias is not None else None
    if rank == 1:
        expected = (int(shape["channels"]), int(shape["length"]))
    else:
        expected = (int(shape["channels"]), int(shape["height"]), int(shape["width"]))
    _require(tuple(x.shape[1:]) == expected, f"{input_id}: activation shape drift")
    _require(int(w.shape[1]) == int(shape["channels"]), f"{input_id}: weight Cin drift")
    finite = bool(torch.isfinite(x).all() and torch.isfinite(w).all())
    finite = finite and (b is None or bool(torch.isfinite(b).all()))
    _require(finite, f"{input_id}: nonfinite operand")
    return RegularConvInstance(
        input_id,
        shape_id,
        sample_index,
        x,
        w,
        b,
        rank,
        _conv_spec(profile, shape),
        components,
    )
