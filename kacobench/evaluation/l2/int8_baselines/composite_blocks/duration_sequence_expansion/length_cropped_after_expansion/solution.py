# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for duration_sequence_expansion / length_cropped_after_expansion.

Per-tensor symmetric INT8 quantization of every floating-point operand at the public
operation boundary, followed by the native math on dequantized values. Indices, masks,
repeat counts, and other discrete control are derived from the quantized numerical path
to stay self-consistent; shapes and dtypes match the card contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    # torch.round implements round-half-to-even ("banker's rounding"), which is
    # exactly round-to-nearest ties-to-even.
    return torch.round(x)


def quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize -> dequantize.

    scale = amax / 127    (scale = 1.0 for an all-zero tensor)
    q     = clamp(round_ties_to_even(t / scale), -127, 127)  -> int8
    out   = q.float() * scale
    The -128 bucket is intentionally unused.
    """
    assert t.dtype == torch.float32
    if not torch.isfinite(t).all():
        raise ValueError("non-finite value encountered in tensor to quantize")
    amax = t.detach().abs().max()
    if float(amax) == 0.0:
        scale = 1.0
    else:
        scale = float(amax) / 127.0
    q = torch.clamp(_round_ties_to_even(t / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class DurationSequenceExpansionInt8:
    solution_id = "duration_sequence_expansion_int8"

    def __init__(self, case_context):
        # Pre-quantize the fixed weights/biases/state once.
        ci = case_context["case_input"]
        self._fixed = {
            "duration_conv1_weight": quantize_dequantize(
                ci["duration_conv1_weight"].float().contiguous()
            ),
            "duration_conv1_bias": quantize_dequantize(
                ci["duration_conv1_bias"].float().contiguous()
            ),
            "duration_norm1_weight": quantize_dequantize(
                ci["duration_norm1_weight"].float().contiguous()
            ),
            "duration_norm1_bias": quantize_dequantize(
                ci["duration_norm1_bias"].float().contiguous()
            ),
            "duration_conv2_weight": quantize_dequantize(
                ci["duration_conv2_weight"].float().contiguous()
            ),
            "duration_conv2_bias": quantize_dequantize(
                ci["duration_conv2_bias"].float().contiguous()
            ),
            "duration_norm2_weight": quantize_dequantize(
                ci["duration_norm2_weight"].float().contiguous()
            ),
            "duration_norm2_bias": quantize_dequantize(
                ci["duration_norm2_bias"].float().contiguous()
            ),
            "duration_weight": quantize_dequantize(
                ci["duration_weight"].float().contiguous()
            ),
            "duration_bias": quantize_dequantize(
                ci["duration_bias"].float().contiguous()
            ),
            "duration_kernel_size": int(ci["duration_kernel_size"]),
            "norm_eps": float(ci["norm_eps"]),
            "predictor_uses_padding_mask": bool(ci["predictor_uses_padding_mask"]),
            "padding_policy": str(ci["padding_policy"]),
        }

    def forward(self, case_input):
        f = self._fixed
        device = case_input["x"].device
        dtype_fp = torch.float32

        # Quantize per-input floating-point operands at the boundary.
        x = quantize_dequantize(case_input["x"].to(dtype_fp).contiguous())
        padding_mask = case_input["padding_mask"].bool()

        use_mask = f["predictor_uses_padding_mask"]
        kernel = f["duration_kernel_size"]
        pad = kernel // 2
        eps = f["norm_eps"]

        # Build predictor input (masked zeros are exact zero; zero quantizes to zero exactly).
        predictor_x = x.masked_fill(~padding_mask.unsqueeze(-1), 0.0) if use_mask else x

        # Stage 1: Conv1d -> ReLU -> LayerNorm
        h = F.conv1d(
            predictor_x.transpose(1, 2),
            f["duration_conv1_weight"],
            f["duration_conv1_bias"],
            padding=pad,
        ).transpose(1, 2)
        h = F.layer_norm(
            F.relu(h),
            (h.shape[-1],),
            f["duration_norm1_weight"],
            f["duration_norm1_bias"],
            eps,
        )
        if use_mask:
            h = h.masked_fill(~padding_mask.unsqueeze(-1), 0.0)

        # Stage 2: Conv1d -> ReLU -> LayerNorm
        h = F.conv1d(
            h.transpose(1, 2),
            f["duration_conv2_weight"],
            f["duration_conv2_bias"],
            padding=pad,
        ).transpose(1, 2)
        h = F.layer_norm(
            F.relu(h),
            (h.shape[-1],),
            f["duration_norm2_weight"],
            f["duration_norm2_bias"],
            eps,
        )

        # Scalar projection -> log durations -> integer durations
        log_durations = F.linear(h, f["duration_weight"], f["duration_bias"]).squeeze(
            -1
        )
        raw_durations = torch.expm1(log_durations).round().clamp(min=1).long()
        valid_durations = raw_durations * padding_mask.long()
        output_lengths = valid_durations.sum(dim=-1)

        # Expansion. For length_cropped_after_expansion, expand with raw_durations then
        # crop to output_lengths (sum of valid durations).
        policy = f["padding_policy"]
        if policy == "masked_zero_duration":
            rows = [
                torch.repeat_interleave(x[i], valid_durations[i], dim=0)
                for i in range(x.shape[0])
            ]
            duration_rows = [
                torch.repeat_interleave(
                    valid_durations[i].float(), valid_durations[i], dim=0
                )
                for i in range(x.shape[0])
            ]
        elif policy == "length_cropped_after_expansion":
            rows = []
            duration_rows = []
            for i in range(x.shape[0]):
                expanded = torch.repeat_interleave(x[i], raw_durations[i], dim=0)
                expanded_dur = torch.repeat_interleave(
                    raw_durations[i].float(), raw_durations[i], dim=0
                )
                length = int(output_lengths[i])
                rows.append(expanded[:length])
                duration_rows.append(expanded_dur[:length])
        else:
            raise ValueError(f"unsupported padding_policy: {policy}")

        maximum = max(row.shape[0] for row in rows)
        padded = [F.pad(row, (0, 0, 0, maximum - row.shape[0])) for row in rows]
        padded_durations = [
            F.pad(row, (0, maximum - row.shape[0])) for row in duration_rows
        ]
        output_mask = torch.arange(maximum, device=device).unsqueeze(
            0
        ) < output_lengths.unsqueeze(1)

        out = torch.cat(
            [
                torch.stack(padded),
                torch.stack(padded_durations).unsqueeze(-1),
                output_mask.to(dtype_fp).unsqueeze(-1),
            ],
            dim=-1,
        )
        return out


SOLUTION = DurationSequenceExpansionInt8
