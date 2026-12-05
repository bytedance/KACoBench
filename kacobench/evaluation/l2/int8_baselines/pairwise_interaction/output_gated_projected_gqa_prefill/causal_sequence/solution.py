# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference implementation for output_gated_projected_gqa_prefill.

Per-tensor symmetric INT8 quantization applied once per floating-point operand
at the public boundary; all subsequent math runs on dequantized float32
values.  The output is cast back to bf16 to match the contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_dequantize(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize then dequantize to float32.

    - Requires finite inputs.
    - scale = amax / 127 (or 1.0 for all-zero tensors).
    - Round-to-nearest, ties-to-even (torch.round is banker's rounding).
    - Clamps to [-127, 127] (the -128 bin is unused).
    """
    assert t.is_floating_point(), f"expected floating tensor, got {t.dtype}"
    work = t.detach().to(dtype=torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("INT8 quantization encountered non-finite values")
    amax = work.abs().amax()
    if amax > 0:
        scale = amax / 127.0
    else:
        scale = torch.tensor(1.0, dtype=torch.float32, device=work.device)
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS normalization over the last dimension, in float32."""
    xf = x.to(torch.float32)
    var = xf.square().mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    return normed * weight.to(torch.float32)


def _apply_rope(
    x_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply standard RoPE to the last (rotary_dim) slice (float32 in/out)."""
    half = x_rot.shape[-1] // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x_rot * cos + rotated * sin


def _partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to the leading rotary_dim subspace (matches reference)."""
    rotary_dim = cos.shape[-1]
    x_rot = _apply_rope(
        x[..., :rotary_dim].to(torch.float32),
        cos.to(torch.float32),
        sin.to(torch.float32),
    )
    return torch.cat([x_rot.to(x.dtype), x[..., rotary_dim:]], dim=-1)


class OutputGatedProjectedGQAPrefillSolution:
    solution_id = "int8_qref_output_gated_projected_gqa_prefill"

    def __init__(self, case_context):
        # No persistent state: all quantization is done on each run() boundary
        # so that we observe the same semantics whether weights are provided
        # via build() or via run().  For this L2 case all inputs arrive in
        # run(case_input) (see proxy payload), so build is a no-op.
        pass

    def forward(self, case_input):
        operation = case_input["operation"]
        assert operation == "output_gated_projected_gqa_prefill", (
            f"unsupported operation: {operation!r}"
        )

        # --- Fetch operands and cast to float32 via INT8 quantize/dequantize ---
        attention_scale = float(case_input["attention_scale"])
        heads = int(case_input["heads"])
        kv_heads = int(case_input["kv_heads"])
        eps = float(case_input["norm_eps"])

        # Per-tensor symmetric INT8 on every floating-point operand used for
        # numerical computation.  Indices / ints / scalars / strings are left
        # alone; rope_cos/rope_sin are quantized like any other floating data.
        hidden_q = _quantize_dequantize(case_input["hidden"])  # (1, S, H)
        norm_w_q = _quantize_dequantize(case_input["norm_weight"])  # (H,)
        q_w_q = _quantize_dequantize(case_input["q_weight"])  # (heads*D, H)
        k_w_q = _quantize_dequantize(case_input["k_weight"])  # (kv*D, H)
        v_w_q = _quantize_dequantize(case_input["v_weight"])  # (kv*D, H)
        q_norm_w_q = _quantize_dequantize(case_input["q_norm_weight"])  # (D,)
        k_norm_w_q = _quantize_dequantize(case_input["k_norm_weight"])  # (D,)
        o_w_q = _quantize_dequantize(case_input["o_weight"])  # (H, heads*D)
        out_gate_w_q = _quantize_dequantize(
            case_input["output_gate_weight"]
        )  # (heads*D, H)
        rope_cos_q = _quantize_dequantize(case_input["rope_cos"])  # (1, S, R)
        rope_sin_q = _quantize_dequantize(case_input["rope_sin"])  # (1, S, R)

        # --- Math (all in float32) ---
        B, S, H = hidden_q.shape
        D = q_norm_w_q.numel()  # head dim, 256
        R = rope_cos_q.shape[-1]  # rotary dim, 64

        # 1. Input RMS norm
        normed = _rms_norm(hidden_q, norm_w_q, eps)  # (B, S, H) fp32

        # 2. Q/K/V projections
        q = F.linear(normed, q_w_q)  # (B, S, heads*D)
        k = F.linear(normed, k_w_q)  # (B, S, kv*D)
        v = F.linear(normed, v_w_q)  # (B, S, kv*D)

        q = q.view(B, S, heads, D).transpose(1, 2)  # (B, heads, S, D)
        k = k.view(B, S, kv_heads, D).transpose(1, 2)  # (B, kv_heads, S, D)
        v = v.view(B, S, kv_heads, D).transpose(1, 2)  # (B, kv_heads, S, D)

        # 3. QK norm (RMS norm per head)
        q = _rms_norm(q, q_norm_w_q, eps)
        k = _rms_norm(k, k_norm_w_q, eps)

        # 4. Partial RoPE
        cos = rope_cos_q.view(1, 1, S, R)
        sin = rope_sin_q.view(1, 1, S, R)
        q = _partial_rope(q, cos, sin)
        k = _partial_rope(k, cos, sin)

        # 5. GQA: expand K/V to all query heads
        repeat = heads // kv_heads
        keys = k.repeat_interleave(repeat, dim=1)  # (B, heads, S, D)
        values = v.repeat_interleave(repeat, dim=1)  # (B, heads, S, D)

        # 6. Causal scaled dot-product attention (fp32 softmax per reference)
        scores = torch.matmul(q, keys.transpose(-1, -2)) * attention_scale
        if S > 1:
            causal = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
            scores = scores.masked_fill(~causal.view(1, 1, S, S), float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        context = torch.matmul(probs, values)  # (B, heads, S, D)

        # 7. Merge heads
        merged = context.transpose(1, 2).reshape(B, S, heads * D)  # (B, S, heads*D)

        # 8. Output gate: sigmoid(normed @ W_gate^T), applied elementwise
        gate = torch.sigmoid(F.linear(normed, out_gate_w_q))  # (B, S, heads*D)
        merged = merged * gate

        # 9. Output projection
        out = F.linear(merged, o_w_q)  # (B, S, H)

        # 10. Return in the contract dtype (bf16) on the input device
        target_dtype = case_input["hidden"].dtype
        return out.to(dtype=target_dtype)


SOLUTION = OutputGatedProjectedGQAPrefillSolution
