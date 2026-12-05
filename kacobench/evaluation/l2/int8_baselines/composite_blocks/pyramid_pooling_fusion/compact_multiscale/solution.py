# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for pyramid_pooling_fusion / compact_multiscale.

Quantizes every floating-point tensor operand once at the public boundary with one per-tensor
scale (symmetric, round-to-nearest ties-to-even, clamped to [-127, 127]), dequantizes back to
float32, then runs the native adaptive-pool -> branch 1x1 Conv-BN-ReLU -> bilinear upsample ->
concat (with the original input) -> 3x3 Conv-BN-ReLU pyramid-pooling fusion in float32.
Integer indices (`levels`) and string / scalar control data are not quantized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize-dequantize in float32.

    - amax = max(abs(t)); scale = amax / 127 if amax > 0 else 1.0
    - q = clamp(round_ties_to_even(t / scale), -127, 127) cast to int8
    - dequantized = q.float() * scale
    The -128 code point is intentionally unused.
    """
    assert t.dtype == torch.float32, f"expected fp32 tensor, got {t.dtype}"
    assert torch.isfinite(t).all(), "non-finite values in tensor to quantize"
    amax = t.detach().abs().max().item()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    # Torch's torch.round rounds half to even (bankers' rounding) on CPU/CUDA for float32.
    q = torch.round(t / scale)
    q = q.clamp(-127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_pyramid_pooling_fusion_compact_multiscale"

    def __init__(self, case_context) -> None:
        # No build-time prep: we quantize weight tensors once per run boundary on the device.
        # (build() is not timed; we simply remember that inputs arrive ready-to-use.)
        return None

    def forward(self, case_input) -> torch.Tensor:
        # ---- Unpack discrete / control inputs (never quantized) ----
        levels_t = case_input["levels"]  # int64 (4,)
        bn_eps = float(case_input["bn_eps"])  # scalar float epsilon
        # operation string is ignored; the only op here is pyramid_pooling_fusion.

        # ---- Unpack floating-point tensor operands ----
        x = case_input["x"]
        pool_weights = case_input["pool_weights"]  # (4, 512, 512, 1, 1)
        pool_bn_weight = case_input["pool_bn_weight"]  # (4, 512)
        pool_bn_bias = case_input["pool_bn_bias"]  # (4, 512)
        pool_bn_mean = case_input["pool_bn_mean"]  # (4, 512)
        pool_bn_var = case_input["pool_bn_var"]  # (4, 512)
        fusion_weight = case_input["fusion_weight"]  # (512, 2560, 3, 3)
        fusion_bn_weight = case_input["fusion_bn_weight"]  # (512,)
        fusion_bn_bias = case_input["fusion_bn_bias"]  # (512,)
        fusion_bn_mean = case_input["fusion_bn_mean"]  # (512,)
        fusion_bn_var = case_input["fusion_bn_var"]  # (512,)

        # ---- Quantize each float tensor operand ONCE at the boundary ----
        # (Activations, weights, and BN parameters each get one per-tensor scale.)
        x_q = _quantize_dequantize(x)
        pool_weights_q = _quantize_dequantize(pool_weights)
        pool_bn_weight_q = _quantize_dequantize(pool_bn_weight)
        pool_bn_bias_q = _quantize_dequantize(pool_bn_bias)
        pool_bn_mean_q = _quantize_dequantize(pool_bn_mean)
        pool_bn_var_q = _quantize_dequantize(pool_bn_var)
        fusion_weight_q = _quantize_dequantize(fusion_weight)
        fusion_bn_weight_q = _quantize_dequantize(fusion_bn_weight)
        fusion_bn_bias_q = _quantize_dequantize(fusion_bn_bias)
        fusion_bn_mean_q = _quantize_dequantize(fusion_bn_mean)
        fusion_bn_var_q = _quantize_dequantize(fusion_bn_var)

        # ---- Native pyramid-pooling fusion on dequantized (float32) values ----
        levels = [int(v) for v in levels_t.tolist()]
        b, c_in, h, w = x_q.shape
        # Preserve the original (quantized) input in the channel stack (PSPNet-style).
        branch_ups = [x_q]

        for i, out_size in enumerate(levels):
            # 1. Adaptive average pool to (out_size, out_size).
            pooled = F.adaptive_avg_pool2d(x_q, output_size=(out_size, out_size))

            # 2. Branch 1x1 conv.
            w_i = pool_weights_q[i]  # (512, 512, 1, 1)
            # conv2d on (B, C_in, oH, oW) with weight (C_out, C_in, kH, kW), no bias (BN has bias).
            conv_out = F.conv2d(pooled, w_i, bias=None)

            # 3. Batch norm (per-branch running stats/scale/bias).
            #    bn: (x - mean) / sqrt(var + eps) * weight + bias
            bn_w = pool_bn_weight_q[i].view(1, -1, 1, 1)
            bn_b = pool_bn_bias_q[i].view(1, -1, 1, 1)
            bn_m = pool_bn_mean_q[i].view(1, -1, 1, 1)
            bn_v = pool_bn_var_q[i].view(1, -1, 1, 1)
            bn_out = (conv_out - bn_m) * bn_w / torch.sqrt(bn_v + bn_eps) + bn_b

            # 4. ReLU.
            relu_out = F.relu(bn_out, inplace=False)

            # 5. Bilinear upsample back to original spatial size.
            up = F.interpolate(
                relu_out, size=(h, w), mode="bilinear", align_corners=False
            )
            branch_ups.append(up)

        # Channel-concat [x_orig_q, up_1, up_2, up_3, up_6] -> (B, 5*512, H, W) = (B, 2560, H, W).
        fused = torch.cat(branch_ups, dim=1)

        # 6. Fusion 3x3 conv (padding 1 to keep spatial size).
        conv_f = F.conv2d(fused, fusion_weight_q, bias=None, padding=1)

        # 7. Fusion BN + ReLU.
        fb_w = fusion_bn_weight_q.view(1, -1, 1, 1)
        fb_b = fusion_bn_bias_q.view(1, -1, 1, 1)
        fb_m = fusion_bn_mean_q.view(1, -1, 1, 1)
        fb_v = fusion_bn_var_q.view(1, -1, 1, 1)
        out = (conv_f - fb_m) * fb_w / torch.sqrt(fb_v + bn_eps) + fb_b
        out = F.relu(out, inplace=False)

        return out


SOLUTION = _Solution
