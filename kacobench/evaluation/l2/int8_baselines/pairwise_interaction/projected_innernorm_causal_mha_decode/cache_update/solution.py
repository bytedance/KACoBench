# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for projected_innernorm_causal_mha_decode (cache_update).

Per-tensor symmetric INT8 quantization at the public operation boundary;
all arithmetic after dequantization is float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize + dequantize.

    * amax = max(abs(t)); requires finite inputs.
    * scale = amax / 127   (scale = 1.0 if amax == 0).
    * q = clamp(round_ties_to_even(t / scale), -127, 127) as int8; -128 unused.
    * return q.float() * scale
    """
    assert torch.isfinite(t).all(), "non-finite value in quantized tensor"
    t32 = t.float()
    amax = t32.abs().max()
    if amax.item() == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    # round-to-nearest, ties-to-even is torch.round
    q = torch.clamp(torch.round(t32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_ref_projected_innernorm_causal_mha_decode"

    def __init__(self, case_context):
        # No preprocessing: we quantize once at the run() boundary for auditability.
        return None

    def forward(self, case_input):
        heads = int(case_input["heads"])
        norm_eps = float(case_input["norm_eps"])
        operation = case_input["operation"]
        assert operation == "projected_innernorm_causal_mha_decode"

        # --- Quantize all floating-point operands once at the boundary -----------
        hidden = _quantize_dequantize(case_input["hidden"])
        q_w = _quantize_dequantize(case_input["q_weight"])
        q_b = _quantize_dequantize(case_input["q_bias"])
        k_w = _quantize_dequantize(case_input["k_weight"])
        k_b = _quantize_dequantize(case_input["k_bias"])
        v_w = _quantize_dequantize(case_input["v_weight"])
        v_b = _quantize_dequantize(case_input["v_bias"])
        in_w = _quantize_dequantize(case_input["inner_norm_weight"])
        in_b = _quantize_dequantize(case_input["inner_norm_bias"])
        o_w = _quantize_dequantize(case_input["out_weight"])
        o_b = _quantize_dequantize(case_input["out_bias"])
        prior_k = _quantize_dequantize(case_input["prior_k"])
        prior_v = _quantize_dequantize(case_input["prior_v"])

        # --- Native math in float32, no re-quantization of intermediates --------
        dim = hidden.shape[-1] // heads  # 2048 // 32 = 64

        q = F.linear(hidden, q_w, q_b)
        k = F.linear(hidden, k_w, k_b)
        v = F.linear(hidden, v_w, v_b)
        # (B=1, T=1, H) -> (B, heads, T, dim)
        q = q.view(q.shape[0], q.shape[1], heads, dim).transpose(1, 2)
        k = k.view(k.shape[0], k.shape[1], heads, dim).transpose(1, 2)
        v = v.view(v.shape[0], v.shape[1], heads, dim).transpose(1, 2)

        keys = torch.cat([prior_k, k], dim=2)  # (1, heads, 72, 64)
        values = torch.cat([prior_v, v], dim=2)  # (1, heads, 72, 64)

        scale = dim**-0.5
        scores = torch.matmul(q, keys.transpose(-1, -2)) * scale
        # T == 1 for decode; no causal mask needed (matches reference).
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, values)
        context = context.transpose(1, 2).reshape_as(hidden)  # (1, 1, 2048)

        context = F.layer_norm(
            context, (context.shape[-1],), weight=in_w, bias=in_b, eps=norm_eps
        )
        branch = F.linear(context, o_w, o_b)

        out = torch.cat([branch.reshape(-1), keys.reshape(-1), values.reshape(-1)])
        # Output dtype matches reference (fp32).
        return out.to(case_input["hidden"].dtype)


SOLUTION = _Solution
