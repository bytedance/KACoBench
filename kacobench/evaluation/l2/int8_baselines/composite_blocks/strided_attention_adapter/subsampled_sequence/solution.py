# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for strided_attention_adapter / subsampled_sequence.

Per-tensor symmetric INT8 quantization (round-ties-to-even, scale = amax / 127, clamp to [-127, 127]).
All arithmetic runs in float32 on dequantized values; weights are pre-quantized in build();
activations (x) are quantized once per run() at the public operation boundary.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization helpers
# ---------------------------------------------------------------------------


def _quantize_tensor(t: torch.Tensor):
    """Quantize a float32 tensor to int8 with one per-tensor symmetric scale.

    Returns (q_int8, scale) where:
        amax = max(abs(t))
        scale = amax / 127   (or 1.0 if amax == 0, i.e. all-zero tensor)
        q = clamp(round_ties_to_even(t / scale), -127, 127).to(torch.int8)

    Dequantization: q.float() * scale
    """
    t_f = t.detach().to(torch.float32)
    if not torch.all(torch.isfinite(t_f)):
        raise ValueError("quantize_tensor received non-finite values")
    amax = t_f.abs().max()
    if amax.item() == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=t.device)
        q = torch.zeros_like(t_f, dtype=torch.int8)
    else:
        scale = (amax / 127.0).to(torch.float32)
        q = torch.clamp(torch.round(t_f / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize_tensor(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


class StridedAttentionAdapterInt8:
    solution_id = "strided_attention_adapter_int8"

    def __init__(self, case_context):
        self._weight_q = {}  # name -> (int8 tensor, scale)

        ci = case_context["case_input"]
        weight_names = [
            "residual_conv",
            "residual_conv_bias",
            "attention_conv",
            "attention_conv_bias",
            "qkv_weight",
            "qkv_bias",
            "attn_out",
            "attn_out_bias",
            "ff_in",
            "ff_in_bias",
            "ff_out",
            "ff_out_bias",
            "norm_weights",
            "norm_biases",
        ]
        for name in weight_names:
            if name in ci:
                self._weight_q[name] = _quantize_tensor(ci[name])

    def _w(self, name):
        """Return dequantized float32 weight."""
        q, scale = self._weight_q[name]
        return _dequantize_tensor(q, scale)

    def forward(self, case_input):
        # ---- Quantize the activation input at the public boundary ----------
        x_q, x_scale = _quantize_tensor(case_input["x"])
        x = _dequantize_tensor(x_q, x_scale)

        # ---- Retrieve pre-quantized weights as float32 --------------------
        residual_conv_w = self._w("residual_conv")
        residual_conv_b = self._w("residual_conv_bias")
        attention_conv_w = self._w("attention_conv")
        attention_conv_b = self._w("attention_conv_bias")
        qkv_weight = self._w("qkv_weight")
        qkv_bias = self._w("qkv_bias")
        attn_out_w = self._w("attn_out")
        attn_out_b = self._w("attn_out_bias")
        ff_in_w = self._w("ff_in")
        ff_in_b = self._w("ff_in_bias")
        ff_out_w = self._w("ff_out")
        ff_out_b = self._w("ff_out_bias")
        norm_w = self._w("norm_weights")
        norm_b = self._w("norm_biases")

        # ---- Discrete control / metadata (NOT quantized) ------------------
        padding_mask = case_input["padding_mask"].bool()
        stride = int(case_input["stride"])
        kernel = int(case_input["kernel_size"])
        heads = int(case_input["heads"])
        eps = float(case_input["norm_eps"])

        # ---- Forward pass (float32 on dequantized values) -----------------
        input_mask = padding_mask
        x = x.masked_fill(~input_mask.unsqueeze(-1), 0.0)

        # Residual branch: LN -> conv1d(kernel=8, stride=8, pad=4) -> GLU
        residual = F.layer_norm(x, (x.shape[-1],), norm_w[0], norm_b[0], eps).transpose(
            1, 2
        )
        pad = stride // 2
        residual = F.glu(
            F.conv1d(
                residual,
                residual_conv_w,
                residual_conv_b,
                stride=stride,
                padding=pad,
            ),
            dim=1,
        ).transpose(1, 2)

        # Attention branch: LN -> conv1d -> GLU
        hidden = F.layer_norm(x, (x.shape[-1],), norm_w[1], norm_b[1], eps).transpose(
            1, 2
        )
        hidden = F.glu(
            F.conv1d(
                hidden,
                attention_conv_w,
                attention_conv_b,
                stride=stride,
                padding=pad,
            ),
            dim=1,
        ).transpose(1, 2)

        # Output length / mask (discrete, derived from valid input counts)
        valid_lengths = input_mask.sum(dim=-1)
        output_lengths = (
            torch.div(
                valid_lengths + 2 * pad - (kernel - 1) - 1,
                stride,
                rounding_mode="floor",
            )
            + 1
        )
        output_mask = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(
            0
        ) < output_lengths.unsqueeze(1)

        # Multi-head bidirectional self-attention
        dim = hidden.shape[-1] // heads
        qkv = F.linear(hidden, qkv_weight, qkv_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(q.shape[0], q.shape[1], heads, dim).transpose(1, 2)
        k = k.view(k.shape[0], k.shape[1], heads, dim).transpose(1, 2)
        v = v.view(v.shape[0], v.shape[1], heads, dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * (dim**-0.5)
        scores = scores.masked_fill(~output_mask[:, None, None, :], float("-inf"))
        attn = torch.matmul(torch.softmax(scores, dim=-1), v)
        attn = attn.transpose(1, 2).reshape_as(hidden)

        hidden = residual + F.linear(attn, attn_out_w, attn_out_b)

        # ReLU FFN with pre-norm and residual
        ff = F.layer_norm(hidden, (hidden.shape[-1],), norm_w[2], norm_b[2], eps)
        hidden = hidden + F.linear(
            F.relu(F.linear(ff, ff_in_w, ff_in_b)),
            ff_out_w,
            ff_out_b,
        )

        hidden = hidden.masked_fill(~output_mask.unsqueeze(-1), 0.0)

        # Append updated mask as one extra channel; return in the contract dtype (fp32).
        out = torch.cat([hidden, output_mask.unsqueeze(-1).to(hidden.dtype)], dim=-1)
        return out


SOLUTION = StridedAttentionAdapterInt8
