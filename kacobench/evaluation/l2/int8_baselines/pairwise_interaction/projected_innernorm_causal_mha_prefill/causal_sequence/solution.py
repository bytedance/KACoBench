# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality reference for projected_innernorm_causal_mha_prefill.

This follows the frozen-INT8-reference contract exactly:

  1. Quantize every floating-point input operand once at the public operation
     boundary with one per-tensor symmetric INT8 scale, using round-to-nearest
     ties-to-even, clamping to [-127, 127] (-128 unused).
  2. Run the entire native mathematical operation on the dequantized float32
     operands. All dot products, reductions (softmax, LayerNorm), accumulation,
     and intermediate arithmetic stay in float32.
  3. Return the pre-residual update in the same shape / dtype as the reference.

Discrete control values (the int `heads`, float `norm_eps`, string `operation`,
and the boolean causal mask constructed from tensor shapes) are not tensors
and are not quantized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _qdq(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize -> dequantize a float tensor.

    Requires finite inputs.  For a nonzero tensor: scale = amax/127.
    For an all-zero tensor: scale = 1.0 (q stays exactly 0).
    Round-to-nearest ties-to-even (torch.round), clamp to [-127, 127],
    cast to int8, then dequantize back to float32 via q*scale.
    """
    f = t.float()
    if f.numel() == 0:
        return f  # empty tensor (e.g. zero-length KV cache): nothing to quantize
    if not torch.all(torch.isfinite(f)):
        raise ValueError("non-finite value passed to INT8 quantize")
    amax = f.abs().max()
    if amax.item() == 0.0:
        return f  # scale 1.0 -> q=0 for all entries
    scale = amax / 127.0
    q = torch.round(f / scale).clamp(-127, 127)
    return q.to(torch.float32) * scale


def _quantize_inputs(ci: dict) -> dict:
    """Return a copy of the case_input dict with every floating-point tensor
    quantize-dequantized once (one scale per tensor). Non-tensor fields
    (ints, floats, strings) pass through unchanged."""
    out = {}
    for k, v in ci.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out[k] = _qdq(v)
        else:
            out[k] = v
    return out


class Solution:
    solution_id = "int8_per_tensor_projected_innernorm_causal_mha_prefill"

    def __init__(self, case_context):
        # Stateless: the public operation boundary is run() and per-tensor
        # scales are computed from each run()'s inputs.
        pass

    def forward(self, case_input):
        # Quantize every input operand once at the public boundary.
        qi = _quantize_inputs(case_input)

        heads = int(qi["heads"])
        eps = float(qi["norm_eps"])

        hidden = qi["hidden"].float()
        q_w, q_b = qi["q_weight"].float(), qi["q_bias"].float()
        k_w, k_b = qi["k_weight"].float(), qi["k_bias"].float()
        v_w, v_b = qi["v_weight"].float(), qi["v_bias"].float()
        o_w, o_b = qi["out_weight"].float(), qi["out_bias"].float()
        ln_w = qi["inner_norm_weight"].float()
        ln_b = qi["inner_norm_bias"].float()
        prior_k = qi["prior_k"].float()
        prior_v = qi["prior_v"].float()

        B, S, H = hidden.shape
        dim = H // heads

        # Q/K/V linear projections (float32 matmul + bias).
        q = F.linear(hidden, q_w, q_b)
        k = F.linear(hidden, k_w, k_b)
        v = F.linear(hidden, v_w, v_b)
        q = q.view(B, S, heads, dim).transpose(1, 2)
        k = k.view(B, S, heads, dim).transpose(1, 2)
        v = v.view(B, S, heads, dim).transpose(1, 2)

        # Concatenate cached KV (prior_k/prior_v may have 0 sequence length
        # at the start of a fresh prefill; cat handles empty dims fine).
        keys = torch.cat([prior_k, k], dim=2)
        vals = torch.cat([prior_v, v], dim=2)

        # Scaled dot-product attention scores (float32).
        scores = torch.matmul(q, keys.transpose(-1, -2)) * (dim**-0.5)

        # Causal mask (discrete control; built from shapes, not quantized).
        if S > 1:
            Tk = keys.shape[2]
            causal = torch.tril(
                torch.ones(S, Tk, device=hidden.device, dtype=torch.bool),
                diagonal=Tk - S,
            )
            scores = scores.masked_fill(~causal.view(1, 1, S, Tk), float("-inf"))

        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, vals)
        context = context.transpose(1, 2).reshape(B, S, H)

        # Inner LayerNorm (float32 mean/var reductions + affine).
        context = F.layer_norm(context, (H,), weight=ln_w, bias=ln_b, eps=eps)

        # Output projection (float32 matmul + bias).
        branch = F.linear(context, o_w, o_b)

        # Reference output dtype is fp32; cast back to the input tensor's dtype
        # to honor the output contract.
        return branch.to(case_input["hidden"].dtype)


SOLUTION = Solution
