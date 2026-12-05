# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-tensor symmetric INT8 quality reference for projected_mha_prefill / causal_sequence.

Quantize each floating-point operand once at the public boundary with per-tensor
symmetric INT8 (amax/127 scale, round-to-nearest ties-to-even, clamp to [-127,127]),
then run the native LayerNorm + biased-QKV causal MHA + biased-O projection math in
float32 on the dequantized values. Discrete control (head counts, eps, scale, shape)
is preserved verbatim so the output tree/dtype/shape exactly matches the contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize-then-dequantize to float32.

    - requires finite inputs
    - scale = amax/127 (scale = 1.0 when amax == 0)
    - round-to-nearest ties-to-even (torch.round is ties-to-even)
    - clamp to [-127, 127]; the -128 bin is intentionally unused
    - returned tensor is float32 on the same device
    """
    work = t.detach().to(dtype=torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("INT8 quantize input is non-finite")
    amax = work.abs().amax()
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_projected_mha_prefill"

    def __init__(self, case_context):
        # No persistent state; everything is recomputed per run() so the INT8
        # quantization happens on the actual runtime operands at the public
        # boundary (per the task spec).
        pass

    def forward(self, case_input):
        # ---- Pull out discrete / non-tensor control ----
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        attention_scale = float(case_input["attention_scale"])
        norm_eps = float(case_input["norm_eps"])
        op = case_input["operation"]
        assert op == "projected_mha_prefill", f"unsupported operation: {op}"

        hidden = case_input["hidden"]
        orig_dtype = hidden.dtype
        orig_device = hidden.device

        # ---- Quantize every floating-point operand at the public boundary ----
        # (one independent per-tensor scale per tensor; integer indices/control untouched)
        hidden_q = _quantize_dequantize(hidden)
        norm_weight_q = _quantize_dequantize(case_input["norm_weight"])
        norm_bias_q = _quantize_dequantize(case_input["norm_bias"])
        q_weight_q = _quantize_dequantize(case_input["q_weight"])
        q_bias_q = _quantize_dequantize(case_input["q_bias"])
        k_weight_q = _quantize_dequantize(case_input["k_weight"])
        k_bias_q = _quantize_dequantize(case_input["k_bias"])
        v_weight_q = _quantize_dequantize(case_input["v_weight"])
        v_bias_q = _quantize_dequantize(case_input["v_bias"])
        o_weight_q = _quantize_dequantize(case_input["o_weight"])
        o_bias_q = _quantize_dequantize(case_input["o_bias"])

        # ---- Native operation in float32 on dequantized operands ----
        B, S, H = hidden_q.shape
        # LayerNorm over the last dimension (hidden features) with explicit weight+bias.
        x = F.layer_norm(
            hidden_q,
            (H,),
            weight=norm_weight_q,
            bias=norm_bias_q,
            eps=norm_eps,
        )

        q_head_dim = q_weight_q.shape[0] // heads
        kv_head_dim = k_weight_q.shape[0] // kv_heads
        # For this case all projection widths equal the hidden dim and per-head dims match.
        assert q_head_dim == kv_head_dim == (H // heads), "head dim mismatch"
        D = q_head_dim

        # Biased linear projections -> Q [B,S,Hq], K [B,S,Hkv], V [B,S,Hkv]
        Q = F.linear(x, q_weight_q, q_bias_q)
        K = F.linear(x, k_weight_q, k_bias_q)
        V = F.linear(x, v_weight_q, v_bias_q)

        # Reshape to [B, heads, S, D]
        Q = Q.view(B, S, heads, D).transpose(1, 2)
        K = K.view(B, S, kv_heads, D).transpose(1, 2)
        V = V.view(B, S, kv_heads, D).transpose(1, 2)

        # GQA-style broadcast of K/V heads to query heads (contiguous mapping).
        if heads != kv_heads:
            assert heads % kv_heads == 0, "query heads must be divisible by KV heads"
            repeat = heads // kv_heads
            K = K.repeat_interleave(repeat, dim=1)
            V = V.repeat_interleave(repeat, dim=1)

        # Causal scaled dot-product attention, scores/softmax in float32.
        scores = torch.matmul(Q, K.transpose(-1, -2)) * attention_scale
        if S > 1:
            causal_mask = torch.tril(
                torch.ones(S, S, device=orig_device, dtype=torch.bool)
            )
            scores = scores.masked_fill(~causal_mask.view(1, 1, S, S), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, V)

        # Merge heads back to [B, S, H]
        merged = context.transpose(1, 2).contiguous().view(B, S, H)

        # Output projection with bias.
        out = F.linear(merged, o_weight_q, o_bias_q)

        # Return in the input dtype, on the input device.
        return out.to(dtype=orig_dtype)


SOLUTION = _Solution
