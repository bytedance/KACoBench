# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality reference for cross_attention_fixed_kv_reuse.

Quantizes every floating-point operand once at the public boundary with a single
per-tensor scale, dequantizes to float32, runs the reference math in float32,
and returns the output in the input dtype.
"""

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize -> dequantize to float32.

    scale = amax / 127, with amax = max(abs(t)) (0 -> scale = 1.0).
    Rounding: round-to-nearest, ties-to-even.  The -128 bin is unused (clamp to -127).
    """
    t_f32 = t.detach().to(torch.float32)
    if not torch.all(torch.isfinite(t_f32)):
        raise ValueError("non-finite values in quantized operand")
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = float(amax) / 127.0
    # scale the tensor, round ties to even (torch.round is ties-to-even), clamp, dequant
    q = torch.round(t_f32 / scale)
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # Nothing to pre-process: weights/biases/enc-kv are part of case_input on
        # every call in the L2 pairwise contract; quantizing inside run() keeps
        # the boundary quantization clearly per-call.
        pass

    def forward(self, case_input):
        # --- Fetch inputs (leave integer / scalar controls untouched) ---
        decoder_hidden = case_input["decoder_hidden"]
        norm_w = case_input["norm_weight"]
        norm_b = case_input["norm_bias"]
        q_w = case_input["q_weight"]
        q_b = case_input["q_bias"]
        o_w = case_input["o_weight"]
        o_b = case_input["o_bias"]
        enc_k = case_input["encoder_k"]
        enc_v = case_input["encoder_v"]
        heads = int(case_input["heads"])
        attn_scale = float(case_input["attention_scale"])
        eps = float(case_input["norm_eps"])
        out_dtype = decoder_hidden.dtype

        # --- 1. Quantize (and dequant) each floating-point operand once at the boundary ---
        x = _quantize_dequantize(decoder_hidden)
        nw = _quantize_dequantize(norm_w)
        nb = _quantize_dequantize(norm_b)
        qw = _quantize_dequantize(q_w)
        qb = _quantize_dequantize(q_b)
        ow = _quantize_dequantize(o_w)
        ob = _quantize_dequantize(o_b)
        ek = _quantize_dequantize(enc_k)
        ev = _quantize_dequantize(enc_v)

        # --- 2. Reference math, all in float32 ---
        # biased decoder pre-norm (LayerNorm)
        normed = F.layer_norm(x, (x.shape[-1],), weight=nw, bias=nb, eps=eps)

        # biased query projection -> reshape to (B, H, S, D)
        head_dim = x.shape[-1] // heads
        q = F.linear(normed, qw, qb)
        q = q.view(x.shape[0], x.shape[1], heads, head_dim).transpose(1, 2)

        # explicit source query scaling
        q = q * attn_scale

        # scores = q @ K^T, then softmax, then context = softmax(scores) @ V
        scores = torch.matmul(q, ek.transpose(-1, -2))
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, ev)

        # merge heads
        merged = context.transpose(1, 2).reshape_as(x)

        # biased output projection
        out = F.linear(merged, ow, ob)

        return out.to(out_dtype)


SOLUTION = Solution
