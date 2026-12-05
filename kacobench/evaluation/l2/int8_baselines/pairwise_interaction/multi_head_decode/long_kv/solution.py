# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for multi_head_decode / long_kv (decode_attention).

Per-tensor symmetric INT8 quantization of Q, K, V; float32 attention math
on dequantized values; return shape (1, H, 1, D) in the input dtype.
"""

import torch


def _quantize_dequantize(t: torch.Tensor):
    """Per-tensor symmetric INT8 quantize -> dequantize. Returns (x_float32,).

    scale = amax / 127  (scale=1 for all-zero tensor)
    q = clamp(round_ties_to_even(x/scale), -127, 127).int8()
    dq = q.float() * scale
    """
    assert torch.isfinite(t).all(), "non-finite values in quantized tensor"
    x = t.detach().to(torch.float32)
    amax = x.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = (amax / 127.0).item()
    # round-to-nearest ties-to-even: torch.round is already ties-to-even.
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0).to(torch.int8)
    dq = q.to(torch.float32) * scale
    return dq


class Solution:
    solution_id = "int8_decode_attention"

    def __init__(self, case_context):
        pass

    def forward(self, case_input):
        q = case_input["q"]
        k = case_input["k"]
        v = case_input["v"]
        orig_dtype = q.dtype
        device = q.device

        # Heads info: decode case with shape (B=1, H, Sq=1, D) for q and (B, H, Skv, D) for k/v.
        # card says kv_heads can differ from heads (GQA); broadcast K/V heads to Q heads.
        heads = case_input.get("heads", q.shape[1])
        kv_heads = case_input.get("kv_heads", k.shape[1])
        B = q.shape[0]
        Hq = q.shape[1]
        Sq = q.shape[2]
        D = q.shape[3]
        Skv = k.shape[2]
        assert Sq == 1, "decode attention: q_len must be 1"
        assert k.shape == (B, kv_heads, Skv, D)
        assert v.shape == (B, kv_heads, Skv, D)

        # Quantize each operand at the operation boundary (per-tensor symmetric INT8).
        q_dq = _quantize_dequantize(q)  # (B, Hq, 1, D) float32
        k_dq = _quantize_dequantize(k)  # (B, Hkv, Skv, D) float32
        v_dq = _quantize_dequantize(v)  # (B, Hkv, Skv, D) float32

        # Broadcast K/V heads to Q heads for GQA.
        if kv_heads != Hq:
            assert Hq % kv_heads == 0, "Q heads must be divisible by KV heads"
            reps = Hq // kv_heads
            k_dq = k_dq.repeat_interleave(reps, dim=1)
            v_dq = v_dq.repeat_interleave(reps, dim=1)

        # Attention in float32.
        scale = D**-0.5
        # scores: (B, Hq, 1, Skv) = q @ k^T
        scores = torch.matmul(q_dq, k_dq.transpose(-1, -2)) * scale
        # decode: no mask (attends to whole KV cache).
        attn = torch.softmax(scores, dim=-1)
        # out: (B, Hq, 1, D) = attn @ v
        out = torch.matmul(attn, v_dq)

        # Cast back to the input dtype and return on the same device.
        return out.to(orig_dtype).to(device)


SOLUTION = Solution
