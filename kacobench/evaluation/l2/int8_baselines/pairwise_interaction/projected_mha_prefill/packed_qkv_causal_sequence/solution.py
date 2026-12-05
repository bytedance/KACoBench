# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F


def quantize_tensor(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantization: quantize then dequantize to FP32.

    - amax = max(abs(t)) over the entire tensor
    - nonzero tensor: scale = amax / 127; zero tensor: scale = 1.0
    - round-to-nearest, ties-to-even; clamp to [-127, 127] (-128 unused)
    - returns dequantized FP32 tensor
    """
    assert torch.isfinite(t).all(), "quantize_tensor requires finite inputs"
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    q = torch.clamp(torch.round(t_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        self._weight_cache = None

        ci = case_context["case_input"]
        self._weight_cache = {
            "norm_weight": quantize_tensor(ci["norm_weight"]),
            "norm_bias": quantize_tensor(ci["norm_bias"]),
            "packed_qkv_weight": quantize_tensor(ci["packed_qkv_weight"]),
            "packed_qkv_bias": quantize_tensor(ci["packed_qkv_bias"]),
            "out_weight": quantize_tensor(ci["out_weight"]),
            "out_bias": quantize_tensor(ci["out_bias"]),
        }

    def forward(self, case_input):
        # Retrieve (or compute) quantized weights/biases
        if self._weight_cache is not None:
            w = self._weight_cache
            norm_w = w["norm_weight"]
            norm_b = w["norm_bias"]
            qkv_w = w["packed_qkv_weight"]
            qkv_b = w["packed_qkv_bias"]
            out_w = w["out_weight"]
            out_b = w["out_bias"]
        else:
            norm_w = quantize_tensor(case_input["norm_weight"])
            norm_b = quantize_tensor(case_input["norm_bias"])
            qkv_w = quantize_tensor(case_input["packed_qkv_weight"])
            qkv_b = quantize_tensor(case_input["packed_qkv_bias"])
            out_w = quantize_tensor(case_input["out_weight"])
            out_b = quantize_tensor(case_input["out_bias"])

        # Quantize activation input at the public boundary
        hidden = quantize_tensor(case_input["hidden"])
        attention_scale = case_input["attention_scale"]
        heads = case_input["heads"]
        norm_eps = case_input["norm_eps"]

        # --- All subsequent computation runs in float32 on dequantized values ---

        # 1. LayerNorm (last dim), weight/bias in GPT-Conv1D style
        # LayerNorm formula: y = (x - mean) / sqrt(var + eps) * weight + bias
        ln_out = F.layer_norm(
            hidden,
            (hidden.size(-1),),
            weight=norm_w,
            bias=norm_b,
            eps=norm_eps,
        )

        # 2. Packed QKV projection: GPT Conv1D [in,out] layout -> matmul with weight
        #    ln_out: (1, S, D), qkv_w: (D, 3D) -> qkv: (1, S, 3D)
        qkv = ln_out @ qkv_w + qkv_b

        S = qkv.size(1)
        D = hidden.size(-1)
        head_dim = D // heads

        # 3. Split Q, K, V and reshape for MHA
        q, k, v = qkv.chunk(3, dim=-1)  # each (1, S, D)
        q = q.view(1, S, heads, head_dim).transpose(1, 2)  # (1, heads, S, head_dim)
        k = k.view(1, S, heads, head_dim).transpose(1, 2)
        v = v.view(1, S, heads, head_dim).transpose(1, 2)

        # 4. Causal scaled dot-product attention (explicit, matching the reference:
        #    manual causal mask + softmax + matmul, all in float32).
        scores = (
            torch.matmul(q, k.transpose(-1, -2)) * attention_scale
        )  # (1, heads, S, S)
        causal = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.view(1, 1, S, S), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v)  # (1, heads, S, head_dim)

        # 5. Reshape back: (1, heads, S, head_dim) -> (1, S, D)
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, S, D)

        # 6. Output projection: GPT Conv1D [in,out] layout
        out = attn_out @ out_w + out_b  # (1, S, D)

        return out


SOLUTION = Solution
