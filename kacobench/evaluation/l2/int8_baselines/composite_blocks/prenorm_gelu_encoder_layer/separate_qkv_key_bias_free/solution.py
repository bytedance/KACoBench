# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality reference for
``prenorm_gelu_encoder_layer_separate_qkv_key_bias_free``.

Quantization policy (auditable, per the solver instructions):

* Every floating-point operand that participates in numerical computation is
  quantized ONCE at the public operation boundary (``run``), each with its own
  scalar scale. Integer indices / control metadata (``heads``, ``norm_eps``,
  ``operation``, ``compute_dtype_policy``, ``fp16_safety_clamp``) are not
  quantized; shape-determining / routing math stays in float where quantizing
  it would change the output shape or discrete control.
* ``amax = max(abs(tensor))``; if ``amax > 0`` then ``scale = amax / 127``,
  else ``scale = 1.0`` (all-zero tensor).
* ``q = clamp(round_ties_to_even(value / scale), -127, 127).to(int8)``; the
  ``-128`` encoding is unused. Dequantize: ``dq = q.float() * scale``.
* The encoder-layer math runs on the dequantized float32 operands.
  Matmuls / softmax / layernorm reductions / accumulations stay in float32.
  Final output is cast back to the input dtype (fp16) and, when requested,
  clamped to the fp16-safe range before casting.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Per-tensor symmetric INT8 quantization (one scale per tensor)                #
# --------------------------------------------------------------------------- #
def _round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    """IEEE 754 roundTiesToEven. torch.round implements this on all supported
    PyTorch versions; we wrap it for clarity / auditability."""
    return torch.round(x)


def quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Quantize a finite fp tensor to symmetric int8 (one scale per tensor),
    then immediately dequantize back to float32. The -128 bucket is unused.
    """
    assert torch.isfinite(t).all(), "INT8 quantizer requires finite inputs"
    tf = t.float()
    amax = float(tf.abs().max().item())
    if amax == 0.0:
        # All-zero tensor: use scale=1 (no rescaling), output is exactly zeros.
        return torch.zeros_like(tf)
    scale = amax / 127.0
    q = _round_ties_to_even(tf * (1.0 / scale))  # tf / scale
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


# --------------------------------------------------------------------------- #
# Solution                                                                     #
# --------------------------------------------------------------------------- #
class Int8SymmetricPrenormEncoderSolution:
    solution_id = "int8_prenorm_gelu_encoder_layer_separate_qkv_key_bias_free"

    def __init__(self, case_context):
        # No persistent state: every operand is quantized at run() entry
        # (one-shot at the public operation boundary). build() exists only to
        # satisfy the optional contract and does nothing.
        return None

    def forward(self, case_input):
        # --- Discrete / control inputs (NOT quantized) ---------------------
        heads = int(case_input["heads"])
        eps = float(case_input["norm_eps"])
        fp16_safety_clamp = bool(case_input.get("fp16_safety_clamp", False))
        out_dtype = case_input["x"].dtype
        device = case_input["x"].device

        # --- 1) Quantize + dequantize every floating-point operand once -----
        # Activation
        x = quantize_dequantize(case_input["x"].to(device))

        # LayerNorm parameters (two rows: [0] pre-attn, [1] pre-ffn)
        nw = quantize_dequantize(case_input["norm_weights"].to(device))
        nb = quantize_dequantize(case_input["norm_biases"].to(device))

        # Attention Q/V-biased, K-bias-free projections
        q_w = quantize_dequantize(case_input["q_weight"].to(device))
        q_b = quantize_dequantize(case_input["q_bias"].to(device))
        k_w = quantize_dequantize(case_input["k_weight"].to(device))
        # k_bias is intentionally absent (key_bias_free variant)
        v_w = quantize_dequantize(case_input["v_weight"].to(device))
        v_b = quantize_dequantize(case_input["v_bias"].to(device))

        # Attention output projection (biased)
        attn_out_w = quantize_dequantize(case_input["attn_out"].to(device))
        attn_out_b = quantize_dequantize(case_input["attn_out_bias"].to(device))

        # FFN: biased Linear -> GELU -> biased Linear
        ff_in_w = quantize_dequantize(case_input["ff_in"].to(device))
        ff_in_b = quantize_dequantize(case_input["ff_in_bias"].to(device))
        ff_out_w = quantize_dequantize(case_input["ff_out"].to(device))
        ff_out_b = quantize_dequantize(case_input["ff_out_bias"].to(device))

        # Explicit additive attention bias (shape 1,1,1,1)
        additive_bias = quantize_dequantize(case_input["additive_bias"].to(device))

        # --- 2) Prenorm encoder layer (float32 math throughout) -------------
        # Pre-attn LayerNorm
        h = F.layer_norm(x, (x.shape[-1],), weight=nw[0], bias=nb[0], eps=eps)

        # Q/K/V projections (K is bias-free)
        q = F.linear(h, q_w, q_b)
        k = F.linear(h, k_w, None)
        v = F.linear(h, v_w, v_b)

        B, S, H = q.shape
        D = H // heads
        q = q.view(B, S, heads, D).transpose(1, 2)
        k = k.view(B, S, heads, D).transpose(1, 2)
        v = v.view(B, S, heads, D).transpose(1, 2)

        # Bidirectional (non-causal) scaled dot-product attention
        scale = D**-0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        scores = scores + additive_bias
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, v)
        merged = context.transpose(1, 2).contiguous().view(B, S, H)
        attention = F.linear(merged, attn_out_w, attn_out_b)

        # Residual 1
        x = x + attention

        # Pre-FFN LayerNorm + biased GELU FFN
        h = F.layer_norm(x, (x.shape[-1],), weight=nw[1], bias=nb[1], eps=eps)
        hidden = F.gelu(F.linear(h, ff_in_w, ff_in_b))
        feed_forward = F.linear(hidden, ff_out_w, ff_out_b)

        # Residual 2
        x = x + feed_forward

        # Optional fp16 safety clamp (part of the output contract)
        if fp16_safety_clamp:
            if out_dtype != torch.float16:
                raise ValueError(
                    "FP16 encoder safety clamp requires float16 output dtype"
                )
            clamp_value = torch.finfo(torch.float16).max - 1000
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)

        return x.to(out_dtype)


SOLUTION = Int8SymmetricPrenormEncoderSolution
