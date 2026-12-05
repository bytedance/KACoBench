# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F


def quantize_tensor(t):
    """Per-tensor symmetric INT8 quantization: returns dequantized fp32 tensor."""
    t_f32 = t.to(torch.float32)
    amax = t_f32.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    q = torch.clamp(torch.round(t_f32 / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_prenorm_bidirectional_mha_separate_qkv_key_bias_free"

    def __init__(self, case_context):
        pass

    def forward(self, case_input):
        hidden = case_input["hidden"]
        heads = case_input["heads"]
        q_weight = case_input["q_weight"]
        k_weight = case_input["k_weight"]
        v_weight = case_input["v_weight"]
        out_weight = case_input["out_weight"]
        q_bias = case_input["q_bias"]
        v_bias = case_input["v_bias"]
        out_bias = case_input["out_bias"]
        norm_weight = case_input["norm_weight"]
        norm_bias = case_input["norm_bias"]
        norm_eps = case_input["norm_eps"]
        additive_bias = case_input["additive_bias"]

        # Quantize each floating-point operand once at the public operation boundary
        hidden_q = quantize_tensor(hidden)
        q_weight_q = quantize_tensor(q_weight)
        k_weight_q = quantize_tensor(k_weight)
        v_weight_q = quantize_tensor(v_weight)
        out_weight_q = quantize_tensor(out_weight)
        q_bias_q = quantize_tensor(q_bias)
        v_bias_q = quantize_tensor(v_bias)
        out_bias_q = quantize_tensor(out_bias)
        norm_weight_q = quantize_tensor(norm_weight)
        norm_bias_q = quantize_tensor(norm_bias)
        additive_bias_q = quantize_tensor(additive_bias)

        B, T, H = hidden_q.shape
        head_dim = H // heads

        # Pre-LayerNorm (in fp32)
        x = F.layer_norm(
            hidden_q,
            (H,),
            weight=norm_weight_q,
            bias=norm_bias_q,
            eps=norm_eps,
        )

        # Q, K, V projections (K is bias-free)
        Q = F.linear(x, q_weight_q, q_bias_q)
        K = F.linear(x, k_weight_q, None)
        V = F.linear(x, v_weight_q, v_bias_q)

        # (B, heads, T, head_dim)
        Q = Q.view(B, T, heads, head_dim).transpose(1, 2)
        K = K.view(B, T, heads, head_dim).transpose(1, 2)
        V = V.view(B, T, heads, head_dim).transpose(1, 2)

        # Scaled dot-product attention (bidirectional, no causal mask)
        scale = head_dim**-0.5
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        scores = scores + additive_bias_q
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, V)

        # (B, T, H)
        context = context.transpose(1, 2).contiguous().view(B, T, H)

        # Output projection
        branch = F.linear(context, out_weight_q, out_bias_q)

        # Return in the original dtype (fp16). Reference does NOT add residual
        # ("before residual add" is the branch output itself).
        return branch.to(hidden.dtype)


SOLUTION = Solution
