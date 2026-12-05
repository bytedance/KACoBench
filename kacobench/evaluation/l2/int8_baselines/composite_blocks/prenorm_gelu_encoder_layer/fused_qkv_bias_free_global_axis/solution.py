# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for prenorm_gelu_encoder_layer_fused_qkv_bias_free.

Quantizes finite floating-point operands once at the operation boundary with a single scale
per tensor, then runs the full forward pass in float32 on the dequantized values. Attention
mask ``-inf`` sentinels are preserved exactly. No re-quantization of intermediates; no custom
kernels.
"""

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Per-tensor symmetric INT8 quantization helpers (audit-simple)               #
# --------------------------------------------------------------------------- #
_QMIN = -127
_QMAX = 127


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize-then-dequantize.

    * finite-only inputs required
    * scale = amax / 127   (scale = 1.0 if all-zero)
    * round-to-nearest, ties-to-even (torch.round is ties-to-even)
    * the -128 code point is unused (we clamp to [-127, 127])
    """
    assert torch.isfinite(t).all(), "quantize requires finite input"
    t_f32 = t.to(torch.float32).contiguous()
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / _QMAX  # 127
    q = torch.round(t_f32 / scale)
    q = q.clamp(_QMIN, _QMAX).to(torch.int8)
    return q.to(torch.float32) * scale


def _quantize_dequantize_additive_bias(t: torch.Tensor) -> torch.Tensor:
    """Quantize finite bias entries while preserving attention-mask ``-inf``."""
    assert not torch.isnan(t).any(), "additive bias contains NaN"
    assert not torch.isposinf(t).any(), "additive bias contains +inf"
    finite = torch.isfinite(t)
    result = t.to(torch.float32).clone()
    if finite.any():
        result[finite] = _quantize_dequantize(t[finite])
    return result


# --------------------------------------------------------------------------- #
# The Kaco solution                                                           #
# --------------------------------------------------------------------------- #
class _Solution:
    solution_id = "int8_per_tensor_prenorm_gelu_encoder"

    def __init__(self, case_context):
        # Nothing to do here: the reference quantizes all operands (including weights)
        # at each run() call at the public operation boundary.
        pass

    def forward(self, case_input):
        # ---- Unpack inputs -------------------------------------------------
        x = case_input["x"]
        qkv_w = case_input["qkv_weight"]
        attn_out_w = case_input["attn_out"]
        ff_in_w = case_input["ff_in"]
        ff_in_b = case_input["ff_in_bias"]
        ff_out_w = case_input["ff_out"]
        ff_out_b = case_input["ff_out_bias"]
        additive_bias = case_input["additive_bias"]
        heads = int(case_input["heads"])
        norm_eps = float(case_input["norm_eps"])
        nw = case_input["norm_weights"]
        nb = case_input["norm_biases"]

        device = x.device
        orig_dtype = x.dtype  # expected fp32 per spec

        # ---- Quantize-dequantize all FP operands at the boundary -----------
        # (one scale per tensor; no re-quantization of intermediates)
        x_q = _quantize_dequantize(x)
        qkv_w_q = _quantize_dequantize(qkv_w)
        attn_out_w_q = _quantize_dequantize(attn_out_w)
        ff_in_w_q = _quantize_dequantize(ff_in_w)
        ff_in_b_q = _quantize_dequantize(ff_in_b)
        ff_out_w_q = _quantize_dequantize(ff_out_w)
        ff_out_b_q = _quantize_dequantize(ff_out_b)
        additive_bias_q = _quantize_dequantize_additive_bias(additive_bias)
        nw_q = _quantize_dequantize(nw)
        nb_q = _quantize_dequantize(nb)
        # norm_eps is a scalar numerical constant, not a tensor operand -> not quantized.
        # heads is integer control metadata -> not quantized.

        # ---- Geometry ------------------------------------------------------
        B, S, D = x_q.shape
        head_dim = D // heads
        assert D == heads * head_dim

        # ---- Attention pre-norm (LayerNorm) --------------------------------
        # index 0 of norm_weights/norm_biases is the attention-norm
        nw0 = nw_q[0]
        nb0 = nb_q[0]
        # float32 reduction
        xn_mean = x_q.mean(dim=-1, keepdim=True)
        xn_var = x_q.var(dim=-1, keepdim=True, unbiased=False)
        xn = (x_q - xn_mean) * torch.rsqrt(xn_var + norm_eps)
        xn = xn * nw0 + nb0

        # ---- Fused bias-free QKV projection --------------------------------
        # qkv_w_q: (3*D, D); linear without bias -> xn @ W.T
        qkv = F.linear(xn, qkv_w_q, None)  # (B, S, 3*D)
        q, k, v = qkv.split(D, dim=-1)  # each (B, S, D)

        # reshape to (B, heads, S, head_dim)
        q = q.view(B, S, heads, head_dim).transpose(1, 2).contiguous()
        k = k.view(B, S, heads, head_dim).transpose(1, 2).contiguous()
        v = v.view(B, S, heads, head_dim).transpose(1, 2).contiguous()

        # ---- Bidirectional scaled dot-product attention --------------------
        scale = 1.0 / (head_dim**0.5)
        # scores: (B, heads, S, S)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        # additive_bias shape: (1, 1, S, S) broadcast over B and heads
        scores = scores + additive_bias_q
        attn = torch.softmax(scores.to(torch.float32), dim=-1).to(scores.dtype)
        ctx = torch.matmul(attn, v)  # (B, heads, S, head_dim)

        # merge heads -> (B, S, D)
        ctx = ctx.transpose(1, 2).contiguous().view(B, S, D)

        # ---- Bias-free attention output projection -------------------------
        attn_proj = F.linear(ctx, attn_out_w_q, None)  # (B, S, D)

        # ---- Residual 1 ----------------------------------------------------
        res1 = x_q + attn_proj

        # ---- FFN pre-norm (LayerNorm) --------------------------------------
        nw1 = nw_q[1]
        nb1 = nb_q[1]
        r_mean = res1.mean(dim=-1, keepdim=True)
        r_var = res1.var(dim=-1, keepdim=True, unbiased=False)
        rn = (res1 - r_mean) * torch.rsqrt(r_var + norm_eps)
        rn = rn * nw1 + nb1

        # ---- Biased GELU FFN -----------------------------------------------
        # ff_in_w_q: (4*D, D), ff_in_b_q: (4*D,) ; ff_out_w_q: (D, 4*D), ff_out_b_q: (D,)
        h = F.linear(rn, ff_in_w_q, ff_in_b_q)
        # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        h = 0.5 * h * (1.0 + torch.erf(h * (0.5**0.5)))
        ff = F.linear(h, ff_out_w_q, ff_out_b_q)

        # ---- Residual 2 ----------------------------------------------------
        out = res1 + ff

        # ---- Return in the required dtype (fp32, same device, same shape) --
        return out.to(orig_dtype)


SOLUTION = _Solution
