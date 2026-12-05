# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# DCNv3 computation adapted from OpenGVLab/InternImage,
# revision 31c962dc6c1ceb23e580772f7daaa6944694fbe6:
# segmentation/ops_dcnv3/{modules/dcnv3.py,functions/dcnv3_func.py}.
# Copyright (c) 2022 OpenGVLab.
# Modified for KACoBench: functional inputs and per-tensor INT8 quantization.
# MIT for the adapted portions: see THIRD_PARTY_LICENSES/InternImage.txt
# and THIRD_PARTY_NOTICES.md.

"""Projected Deformable Sampling Module (DCNv3) — per-tensor symmetric INT8 reference.

Quantizes every floating-point input tensor once at the public boundary using one
scale per tensor, round-ties-to-even, clamp to [-127, 127], then dequantizes to fp32
and runs the native mathematical operation in fp32.  Scalar constants (norm_eps,
offset_scale) and integer control metadata are not quantized.
"""

import torch
import torch.nn.functional as F


def _round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest integer with ties rounded to even.

    torch.round already implements round-half-to-even (bankers rounding), so
    we use it directly.
    """
    return torch.round(x)


def quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantization followed by dequantization.

    For a nonzero tensor: scale = amax / 127, where amax = max(abs(t)).
    For an all-zero tensor: scale = 1.0.
    Quantized values: q = clamp(round(value/scale), -127, 127) cast to int8.
    The -128 code point is unused.
    Dequantized: q.float() * scale.
    """
    if not torch.isfinite(t).all():
        raise ValueError("quantize_dequantize requires finite inputs")
    t = t.float().contiguous()
    amax = t.abs().max()
    if amax == 0.0:
        # All-zero tensor: return zero (scale=1.0 gives all-zero q after round).
        return torch.zeros_like(t)
    scale = amax / 127.0
    q = _round_ties_to_even(t / scale)
    q = q.clamp(-127.0, 127.0)
    # Cast through int8 to simulate the storage format, then back to fp32.
    q = q.to(torch.int8).to(torch.float32)
    return q * scale


class _Solution:
    solution_id = "int8_per_tensor_projected_deformable_sampling"

    def __init__(self, case_context):
        # No persistent setup needed; weights are per-call inputs in L2.
        return None

    def forward(self, case_input):
        # --- Pull out scalar / integer control (not quantized) ---
        kernel = int(case_input["kernel_size"])
        stride = int(case_input.get("stride", 1))
        padding = int(case_input.get("padding", kernel // 2))
        dilation = int(case_input.get("dilation", 1))
        points = int(case_input["points"])
        offset_scale = float(case_input.get("offset_scale", 1.0))
        norm_eps = float(case_input["norm_eps"])

        # --- Quantize all floating-point tensor operands once at the boundary ---
        raw = quantize_dequantize(case_input["x"])
        dw_w = quantize_dequantize(case_input["depthwise_weight"])
        dw_b = quantize_dequantize(case_input["depthwise_bias"])
        ln_w = quantize_dequantize(case_input["branch_norm_weight"])
        ln_b = quantize_dequantize(case_input["branch_norm_bias"])
        off_w = quantize_dequantize(case_input["offset_weight"])
        off_b = quantize_dequantize(case_input["offset_bias"])
        msk_w = quantize_dequantize(case_input["mask_weight"])
        msk_b = quantize_dequantize(case_input["mask_bias"])
        val_w = quantize_dequantize(case_input["value_weight"])
        val_b = quantize_dequantize(case_input["value_bias"])
        out_w = quantize_dequantize(case_input["out_weight"])
        out_b = quantize_dequantize(case_input["out_bias"])

        # --- Reference DCNv3 forward, fp32 on dequantized operands ---
        if raw.ndim != 4:
            raise ValueError("projected DCNv3 input must be NHWC rank four")
        mask_channels = int(msk_w.shape[0])
        groups = mask_channels // points
        channels = raw.shape[-1]

        # Value projection (linear on last dim of NHWC).
        value = F.linear(raw, val_w, val_b)

        # Offset/mask branch: depthwise conv (3x3, padding=same, groups=C) on NCHW.
        branch = F.conv2d(
            raw.permute(0, 3, 1, 2),
            dw_w,
            dw_b,
            padding=(dw_w.shape[-1] - 1) // 2,
            groups=channels,
        ).permute(0, 2, 3, 1)
        branch = F.layer_norm(branch, (channels,), ln_w, ln_b, norm_eps)
        branch = F.gelu(branch, approximate="none")

        offsets = F.linear(branch, off_w, off_b)
        modulation = F.linear(branch, msk_w, msk_b)
        modulation = modulation.reshape(
            raw.shape[0], raw.shape[1], raw.shape[2], groups, points
        )
        modulation = modulation.softmax(dim=-1)
        modulation = modulation.reshape(
            raw.shape[0], raw.shape[1], raw.shape[2], groups * points
        )

        # Spatial padding on (NHWC) value: pad H and W dims.
        padded = F.pad(value, [0, 0, padding, padding, padding, padding])
        batch, height_in, width_in, _ = padded.shape
        height_out, width_out = offsets.shape[1], offsets.shape[2]

        # Reference positions (centers of output grid cells), normalized in [0,1]
        # with align_corners=False convention.
        center_y = (dilation * (kernel - 1)) // 2 + 0.5
        dev = raw.device
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(
                center_y,
                center_y + (height_out - 1) * stride,
                height_out,
                dtype=torch.float32,
                device=dev,
            ),
            torch.linspace(
                center_y,
                center_y + (width_out - 1) * stride,
                width_out,
                dtype=torch.float32,
                device=dev,
            ),
            indexing="ij",
        )
        reference = torch.stack(
            (ref_x.reshape(-1) / width_in, ref_y.reshape(-1) / height_in),
            -1,
        ).reshape(1, height_out, width_out, 1, 2)

        # Dilation grid: per-kernel-point (dx, dy) offsets in input-pixel units,
        # then normalized.
        span = -((dilation * (kernel - 1)) // 2)
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(
                span,
                span + (kernel - 1) * dilation,
                kernel,
                dtype=torch.float32,
                device=dev,
            ),
            torch.linspace(
                span,
                span + (kernel - 1) * dilation,
                kernel,
                dtype=torch.float32,
                device=dev,
            ),
            indexing="ij",
        )
        dilation_grid = (
            torch.stack(
                (grid_x / width_in, grid_y / height_in),
                -1,
            )
            .reshape(-1, 1, 2)
            .repeat(1, groups, 1)
            .permute(1, 0, 2)
        )
        dilation_grid = dilation_grid.reshape(1, 1, 1, groups * points, 2)

        spatial_norm = (
            torch.tensor(
                [width_in, height_in],
                dtype=torch.float32,
                device=dev,
            )
            .reshape(1, 1, 1, 2)
            .repeat(1, 1, 1, groups * points)
        )

        # sampling_locations ∈ [0,1]^(B, Ho, Wo, G*K, 2) with (x, y) ordering.
        sampling_locations = (reference + dilation_grid * offset_scale).repeat(
            batch, 1, 1, 1, 1
        ).flatten(3, 4) + offsets * offset_scale / spatial_norm

        # Build grid_sample grid: align_corners=False expects coordinates in [-1,1].
        # grid_sample input is NCHW, grid is (N, H_out, W_out, 2) in (x,y).
        # We group by channel-group so grid becomes (B*G, Ho*Wo, K, 2).
        sampling_grid = (
            (2.0 * sampling_locations - 1.0)
            .view(
                batch,
                height_out * width_out,
                groups,
                points,
                2,
            )
            .transpose(1, 2)
            .flatten(0, 1)
        )

        group_channels = channels // groups
        grouped_value = (
            padded.view(
                batch,
                height_in * width_in,
                groups * group_channels,
            )
            .transpose(1, 2)
            .reshape(
                batch * groups,
                group_channels,
                height_in,
                width_in,
            )
        )

        sampled = F.grid_sample(
            grouped_value,
            sampling_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        mask = (
            modulation.view(
                batch,
                height_out * width_out,
                groups,
                points,
            )
            .transpose(1, 2)
            .reshape(
                batch * groups,
                1,
                height_out * width_out,
                points,
            )
        )

        mixed = (
            (sampled * mask)
            .sum(-1)
            .view(
                batch,
                groups * group_channels,
                height_out * width_out,
            )
            .transpose(1, 2)
            .reshape(
                batch,
                height_out,
                width_out,
                channels,
            )
            .contiguous()
        )

        out = F.linear(mixed, out_w, out_b)
        return out


SOLUTION = _Solution
