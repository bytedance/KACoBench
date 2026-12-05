# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric reference for post-norm GELU encoder layer
with separate biased Q/K/V, additive attention bias, biased FFN, two residuals.

Per-tensor symmetric INT8 (amax/127, round-ties-to-even, clamp [-127,127], -128 unused).
Quantize each floating-point operand once at the operation boundary, dequantize
to float32, and run the native matmul/softmax/gelu/layernorm math in float32.
"""

import math
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-tensor symmetric INT8 quantization helpers
# ---------------------------------------------------------------------------


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize -> dequantize.

    scale = amax/127 (or 1.0 if all-zero). Round ties to even. Clamp to [-127,127].
    Returns a float32 tensor of the same shape/dtype/device with INT8 rounding error applied.
    """
    assert torch.isfinite(t).all(), "quantized tensor must contain only finite values"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        # All-zero tensor: no error to introduce; scale=1.0 keeps zeros at zero.
        return t_f32.to(t.dtype)
    scale = amax / 127.0
    # scale could be tiny but is finite because amax>0.
    q = torch.round(t_f32 / scale)  # round-to-nearest ties-to-even (PyTorch default)
    q = q.clamp(-127, 127).to(torch.int8)
    return (q.to(torch.float32) * scale).to(t.dtype)


def _qd(t: torch.Tensor) -> torch.Tensor:
    """Shorthand used below."""
    return _quantize_dequantize(t)


# ---------------------------------------------------------------------------
# Encoder layer math (all float32, operating on already-dequantized tensors)
# ---------------------------------------------------------------------------


def _gelu_exact(x: torch.Tensor) -> torch.Tensor:
    # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    return 0.5 * x * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))


def _layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    # x: (B, S, D); weight, bias: (D,)  — last-dim LayerNorm
    return F.layer_norm(x, (x.size(-1),), weight=weight, bias=bias, eps=eps)


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # weight is (out, in); y = x @ weight^T + bias
    return x @ weight.t() + bias


def _postnorm_encoder_layer(
    x: torch.Tensor,
    q_weight,
    q_bias,
    k_weight,
    k_bias,
    v_weight,
    v_bias,
    attn_out_w,
    attn_out_b,
    additive_bias: torch.Tensor,
    ff_in_w,
    ff_in_b,
    ff_out_w,
    ff_out_b,
    ln_weight_0,
    ln_bias_0,
    ln_weight_1,
    ln_bias_1,
    heads: int,
    norm_eps: float,
) -> torch.Tensor:
    B, S, D = x.shape
    head_dim = D // heads

    # ---- Self-attention sub-block ----
    Q = _linear(x, q_weight, q_bias)  # (B,S,D)
    K = _linear(x, k_weight, k_bias)
    V = _linear(x, v_weight, v_bias)

    # Reshape into (B, heads, S, head_dim)
    Q = Q.view(B, S, heads, head_dim).transpose(1, 2)
    K = K.view(B, S, heads, head_dim).transpose(1, 2)
    V = V.view(B, S, heads, head_dim).transpose(1, 2)

    # Scaled dot-product attention with additive bias (applied pre-softmax).
    scale = 1.0 / math.sqrt(float(head_dim))
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # (B,heads,S,S)
    scores = scores + additive_bias
    probs = torch.softmax(scores, dim=-1)
    attn = torch.matmul(probs, V)  # (B,heads,S,head_dim)

    # Concat heads
    attn = attn.transpose(1, 2).contiguous().view(B, S, D)

    # Output projection
    attn = _linear(attn, attn_out_w, attn_out_b)

    # Post-norm residual
    x = _layer_norm(x + attn, ln_weight_0, ln_bias_0, norm_eps)

    # ---- FFN sub-block ----
    h = _linear(x, ff_in_w, ff_in_b)
    h = _gelu_exact(h)
    h = _linear(h, ff_out_w, ff_out_b)

    # Post-norm residual
    x = _layer_norm(x + h, ln_weight_1, ln_bias_1, norm_eps)

    return x


# ---------------------------------------------------------------------------
# KacoSolution contract
# ---------------------------------------------------------------------------


class Solution:
    solution_id = "int8_per_tensor_postnorm_gelu_encoder_layer"

    def __init__(self, case_context):
        # Weights/biases that persist across `build()` and `run()` calls can be
        # quantized once in build(). Activations (x) and run-specific inputs
        # (additive_bias) are quantized per-run in run().
        self._weight_q = {}
        self._built = False

        # `case_context` provides meta and the first case_input. We pre-quantize
        # every fixed-weight FP tensor here, once.
        ci = case_context["case_input"]
        # Persistent weight/bias tensors across calls
        keys_persistent = [
            "q_weight",
            "q_bias",
            "k_weight",
            "k_bias",
            "v_weight",
            "v_bias",
            "attn_out",
            "attn_out_bias",
            "ff_in",
            "ff_in_bias",
            "ff_out",
            "ff_out_bias",
            "norm_weights",
            "norm_biases",
        ]
        self._weight_q = {k: _qd(ci[k]).contiguous() for k in keys_persistent}
        self._heads = int(ci["heads"])
        self._norm_eps = float(ci["norm_eps"])
        self._built = True

    def forward(self, case_input):
        if not self._built:
            # Defensive: if build wasn't called (e.g. direct run), quantize from case_input.
            self.build({"case_input": case_input})

        w = self._weight_q
        heads = self._heads
        norm_eps = self._norm_eps

        # Per-run activations / inputs — quantize once at the boundary.
        x_q = _qd(case_input["x"])
        add_bias_q = _qd(case_input["additive_bias"])

        out = _postnorm_encoder_layer(
            x_q,
            w["q_weight"],
            w["q_bias"],
            w["k_weight"],
            w["k_bias"],
            w["v_weight"],
            w["v_bias"],
            w["attn_out"],
            w["attn_out_bias"],
            add_bias_q,
            w["ff_in"],
            w["ff_in_bias"],
            w["ff_out"],
            w["ff_out_bias"],
            w["norm_weights"][0],
            w["norm_biases"][0],
            w["norm_weights"][1],
            w["norm_biases"][1],
            heads,
            norm_eps,
        )
        # Output is in float32 (the spec says return exactly the output tree,
        # shapes, and dtypes required — FP32 output).
        return out


SOLUTION = Solution
