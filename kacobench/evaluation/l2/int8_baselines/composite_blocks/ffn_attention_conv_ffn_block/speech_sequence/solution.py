# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for ffn_attention_conv_ffn_block (speech_sequence).

Quantizes floating-point operands at the public operation boundary, runs the block's native
mathematical ops on the dequantized float32 values, and returns the output in the input dtype.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(value: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize/dequantize: amax/127 scale, round-to-nearest ties-to-even,
    clamp to [-127, 127]. Returns dequantized float32 tensor with the same shape."""
    work = value.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(work).all().item()):
        raise ValueError("INT8 quantize input must be finite")
    amax = work.abs().amax()
    if amax > 0:
        scale = amax / 127.0
    else:
        scale = torch.ones_like(amax)
    # torch.round implements round-half-to-even (ties-to-even)
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # No persistent state: we quantize fresh at every run boundary.
        return None

    def forward(self, case_input):
        # --- Operand fetch ---------------------------------------------------
        x = case_input["x"]
        out_dtype = x.dtype
        device = x.device

        norm_weights = case_input["norm_weights"]
        norm_biases = case_input["norm_biases"]
        ff1_in = case_input["ff1_in"]
        ff1_in_bias = case_input["ff1_in_bias"]
        ff1_out = case_input["ff1_out"]
        ff1_out_bias = case_input["ff1_out_bias"]
        qkv_weight = case_input["qkv_weight"]
        qkv_bias = case_input["qkv_bias"]
        attn_out_w = case_input["attn_out"]
        attn_out_b = case_input["attn_out_bias"]
        conv_in = case_input["conv_in"]
        depthwise_weight = case_input["depthwise_weight"]
        conv_out = case_input["conv_out"]
        conv_norm_weight = case_input["conv_norm_weight"]
        conv_norm_bias = case_input["conv_norm_bias"]
        ff2_in = case_input["ff2_in"]
        ff2_in_bias = case_input["ff2_in_bias"]
        ff2_out = case_input["ff2_out"]
        ff2_out_bias = case_input["ff2_out_bias"]
        relative_key = case_input["relative_key"]
        padding_mask = case_input["padding_mask"]
        relative_left = int(case_input["relative_left"])
        relative_right = int(case_input["relative_right"])
        heads = int(case_input["heads"])
        eps = float(case_input["norm_eps"])

        # --- One-time INT8 quantize/dequantize of every float operand --------
        # Discrete-control inputs (padding_mask bool, ints, floats used for shapes only) stay as-is.
        x_q = _quantize_dequantize(x)
        nw_q = _quantize_dequantize(norm_weights)
        nb_q = _quantize_dequantize(norm_biases)
        ff1_in_q = _quantize_dequantize(ff1_in)
        ff1_in_bias_q = _quantize_dequantize(ff1_in_bias)
        ff1_out_q = _quantize_dequantize(ff1_out)
        ff1_out_bias_q = _quantize_dequantize(ff1_out_bias)
        qkv_w_q = _quantize_dequantize(qkv_weight)
        qkv_b_q = _quantize_dequantize(qkv_bias)
        attn_out_w_q = _quantize_dequantize(attn_out_w)
        attn_out_b_q = _quantize_dequantize(attn_out_b)
        conv_in_q = _quantize_dequantize(conv_in)
        dw_q = _quantize_dequantize(depthwise_weight)
        conv_out_q = _quantize_dequantize(conv_out)
        conv_nw_q = _quantize_dequantize(conv_norm_weight)
        conv_nb_q = _quantize_dequantize(conv_norm_bias)
        ff2_in_q = _quantize_dequantize(ff2_in)
        ff2_in_bias_q = _quantize_dequantize(ff2_in_bias)
        ff2_out_q = _quantize_dequantize(ff2_out)
        ff2_out_bias_q = _quantize_dequantize(ff2_out_bias)
        rel_key_q = _quantize_dequantize(relative_key)

        # --- Forward pass (float32 arithmetic on dequantized values) ---------
        # Norm 0 + Macaron FFN #1 with 0.5 residual scaling
        h = F.layer_norm(x_q, (x_q.shape[-1],), nw_q[0], nb_q[0], eps)
        x_q = x_q + 0.5 * F.linear(
            F.silu(F.linear(h, ff1_in_q, ff1_in_bias_q)), ff1_out_q, ff1_out_bias_q
        )

        # Norm 1 + Multi-head self-attention with relative position bias, bidirectional mask
        h = F.layer_norm(x_q, (x_q.shape[-1],), nw_q[1], nb_q[1], eps)
        B, T, H = h.shape
        dim = H // heads
        qkv = F.linear(h, qkv_w_q, qkv_b_q)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, heads, dim).transpose(1, 2)
        k = k.view(B, T, heads, dim).transpose(1, 2)
        v = v.view(B, T, heads, dim).transpose(1, 2)
        scale = dim**-0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale

        # Relative positional bias (SeamlessM4T v2 style; index tensor is integer, not quantized)
        q_pos = torch.arange(T, device=device)[:, None]
        k_pos = torch.arange(T, device=device)[None, :]
        rel_idx = (k_pos - q_pos).clamp(-relative_left, relative_right) + relative_left
        rel_bias_key = rel_key_q[rel_idx]  # [T, T, dim]
        scores = scores + torch.einsum("bhqd,qkd->bhqk", q, rel_bias_key) * scale

        # Bidirectional: mask padding positions only
        pm = padding_mask  # bool [B, T] (or broadcast)
        scores = scores.masked_fill(~pm[:, None, None, :], float("-inf"))
        attn = torch.matmul(torch.softmax(scores, dim=-1), v)
        attn = attn.transpose(1, 2).contiguous().view(B, T, H)
        x_q = x_q + F.linear(attn, attn_out_w_q, attn_out_b_q)

        # Norm 2 + SeamlessM4T v2 left-causal gated depthwise conv + post-conv LayerNorm
        h = F.layer_norm(x_q, (x_q.shape[-1],), nw_q[2], nb_q[2], eps)
        h = h.masked_fill(~pm.unsqueeze(-1), 0.0)
        projected = F.linear(
            h, conv_in_q
        )  # no bias for conv_in projection (per reference)
        value, gate = projected.chunk(2, dim=-1)
        conv = (value * torch.sigmoid(gate)).transpose(1, 2)  # [B, C, T]
        pad = dw_q.shape[-1] - 1
        conv = F.pad(conv, (pad, 0))  # left-causal: pad only on the left
        conv = F.conv1d(conv, dw_q, bias=None, padding=0, groups=conv.shape[1])
        conv = F.layer_norm(
            conv.transpose(1, 2), (conv.shape[1],), conv_nw_q, conv_nb_q, eps
        )
        conv = conv.masked_fill(~pm.unsqueeze(-1), 0.0)
        x_q = x_q + F.linear(F.silu(conv), conv_out_q)

        # Norm 3 + Macaron FFN #2 with 0.5 residual scaling
        h = F.layer_norm(x_q, (x_q.shape[-1],), nw_q[3], nb_q[3], eps)
        x_q = x_q + 0.5 * F.linear(
            F.silu(F.linear(h, ff2_in_q, ff2_in_bias_q)), ff2_out_q, ff2_out_bias_q
        )

        # Final Norm 4
        out = F.layer_norm(x_q, (x_q.shape[-1],), nw_q[4], nb_q[4], eps)
        return out.to(dtype=out_dtype)


SOLUTION = _Solution
