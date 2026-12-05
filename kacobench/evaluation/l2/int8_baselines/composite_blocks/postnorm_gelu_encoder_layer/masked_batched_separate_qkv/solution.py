# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric simulated-quantization reference for the
postnorm_gelu_encoder_layer_separate_qkv_all_bias operation.

Quantization policy (per task spec):
  * Every floating-point operand used for numerical computation is quantized
    exactly once at the public operation boundary with one per-tensor
    symmetric scale.
  * amax = max(abs(tensor)); scale = amax / 127 for nonzero tensors, else 1.0.
  * q = clamp(round_ties_to_even(value / scale), -127, 127).to(int8).
  * Dequantized value = q.float() * scale (int8 -128 is unused).
  * All subsequent computation (matmuls, softmax, GELU, LayerNorm statistics,
    residuals) runs in float32 on the dequantized values.
  * Integer indices and scalar control (heads, norm_eps, operation string)
    are not quantized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 quantize → dequantize, round-ties-to-even."""
    t_f = t.float()
    if not torch.isfinite(t_f).all():
        raise ValueError("non-finite value in quantized tensor")
    amax = t_f.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = float(amax) / 127.0
    # torch.round implements round-half-to-even (ties to even) by default.
    q = torch.clamp(torch.round(t_f / scale), -127.0, 127.0)
    return (q.to(torch.int8).to(torch.float32)) * scale


def _qd(t: torch.Tensor) -> torch.Tensor:
    """Shorthand used inside run()."""
    return _quantize_dequantize(t)


class _Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        # No persistent state: every tensor supplied to run() is quantized
        # once per call at the public boundary.
        return None

    def forward(self, case_input):
        # Pull discrete / scalar control out without quantizing.
        heads = int(case_input["heads"])
        eps = float(case_input["norm_eps"])
        op = str(case_input["operation"])
        postnorm = op.startswith("postnorm")
        if not postnorm and not op.startswith("prenorm"):
            # The card only specifies postnorm for this case; guard defensively.
            raise ValueError(f"unexpected encoder op: {op!r}")

        # Quantize every floating-point operand at the operation boundary.
        x = _qd(case_input["x"])
        q_w = _qd(case_input["q_weight"])
        k_w = _qd(case_input["k_weight"])
        v_w = _qd(case_input["v_weight"])
        q_b = _qd(case_input["q_bias"])
        k_b = _qd(case_input["k_bias"])
        v_b = _qd(case_input["v_bias"])
        attn_out_w = _qd(case_input["attn_out"])
        attn_out_b = _qd(case_input["attn_out_bias"])
        ff_in_w = _qd(case_input["ff_in"])
        ff_in_b = _qd(case_input["ff_in_bias"])
        ff_out_w = _qd(case_input["ff_out"])
        ff_out_b = _qd(case_input["ff_out_bias"])
        norm_w = _qd(case_input["norm_weights"])
        norm_b = _qd(case_input["norm_biases"])
        add_bias = _qd(case_input["additive_bias"])

        # Helpers use float32 math on the dequantized operands.
        B, S, H = x.shape
        D = H // heads

        # Input / first residual.
        residual = x
        h = x if postnorm else F.layer_norm(x, (H,), norm_w[0], norm_b[0], eps)

        # Separate biased Q / K / V projections.
        q = F.linear(h, q_w, q_b)
        k = F.linear(h, k_w, k_b)
        v = F.linear(h, v_w, v_b)

        # (B, S, H) -> (B, heads, S, D)
        q = q.view(B, S, heads, D).transpose(1, 2)
        k = k.view(B, S, heads, D).transpose(1, 2)
        v = v.view(B, S, heads, D).transpose(1, 2)

        # Scaled dot-product attention with explicit additive bias.
        scores = torch.matmul(q, k.transpose(-1, -2)) * (D**-0.5)
        scores = scores + add_bias
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)

        merged = context.transpose(1, 2).contiguous().view(B, S, H)
        attention_out = F.linear(merged, attn_out_w, attn_out_b)

        # First residual add (+ optional post-LN for postnorm variant).
        x = residual + attention_out
        if postnorm:
            x = F.layer_norm(x, (H,), norm_w[0], norm_b[0], eps)
            h = x
        else:
            h = F.layer_norm(x, (H,), norm_w[1], norm_b[1], eps)

        # Biased FFN with exact GELU.
        ff_hidden = F.gelu(F.linear(h, ff_in_w, ff_in_b), approximate="none")
        ff_out = F.linear(ff_hidden, ff_out_w, ff_out_b)

        # Second residual add (+ post-LN for postnorm variant).
        x = x + ff_out
        if postnorm:
            x = F.layer_norm(x, (H,), norm_w[1], norm_b[1], eps)

        # Match the input dtype (FP32 per card, but be safe).
        out_dtype = case_input["x"].dtype
        return x.to(out_dtype)


SOLUTION = _Solution
