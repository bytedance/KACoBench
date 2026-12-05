# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 per-tensor symmetric quantization reference for cross_attention_decoder_layer/batched_decode.

Quantizes every floating-point operand at the public operation boundary to INT8 using one
per-tensor scale (amax / 127; scale=1 for all-zero tensors), round-ties-to-even, clamp to [-127,127].
Dequantizes to float32, then runs the native math in float32. Fixed weights are pre-quantized
in build(); the runtime tensor decoder_x is quantized per run().
"""

import torch
import torch.nn.functional as F


def _quantize_tensor(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Symmetric per-tensor INT8 quantize. Returns (int8 tensor, scale as Python float)."""
    assert torch.isfinite(t).all(), "quantize requires finite inputs"
    amax = t.abs().max().item()
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(t, dtype=torch.int8)
    else:
        scale = amax / 127.0
        q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.to(torch.float32) * scale


class _LN(torch.nn.Module):
    """Captures weight/bias as (int8, scale) and applies LN on dequantized values in float32."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, eps: float):
        super().__init__()
        self.q_w, self.s_w = _quantize_tensor(weight)
        self.q_b, self.s_b = _quantize_tensor(bias)
        self.eps = eps
        self.normalized_shape = (weight.shape[-1],)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _dequantize(self.q_w, self.s_w)
        b = _dequantize(self.q_b, self.s_b)
        return F.layer_norm(x, self.normalized_shape, weight=w, bias=b, eps=self.eps)


class _Linear(torch.nn.Module):
    """Linear layer with quantized weight and bias; forward on dequantized values in float32."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.q_w, self.s_w = _quantize_tensor(weight)
        if bias is not None:
            self.q_b, self.s_b = _quantize_tensor(bias)
        else:
            self.q_b = None
            self.s_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _dequantize(self.q_w, self.s_w)
        # F.linear: y = x @ w.T + b
        if self.q_b is not None:
            b = _dequantize(self.q_b, self.s_b)
            return F.linear(x, w, b)
        else:
            return F.linear(x, w)


class CrossAttentionDecoderSolution:
    solution_id = "int8_per_tensor_symmetric"

    def __init__(self, case_context):
        case_input = case_context["case_input"]
        device = case_input["decoder_x"].device
        dtype = torch.float32

        self.heads = case_input["heads"]
        self.d_kv = case_input["d_kv"]
        self.attention_scale = float(case_input["attention_scale"])
        self.norm_eps = float(case_input["norm_eps"])

        # Pre-quantize fixed weights/biases and wrap in helper modules.
        self.cross_norm = _LN(
            case_input["cross_norm_weight"].to(device=device, dtype=dtype),
            case_input["cross_norm_bias"].to(device=device, dtype=dtype),
            self.norm_eps,
        )
        self.q_proj = _Linear(
            case_input["q_weight"].to(device=device, dtype=dtype),
            case_input["q_bias"].to(device=device, dtype=dtype),
        )
        self.o_proj = _Linear(
            case_input["o_weight"].to(device=device, dtype=dtype),
            case_input["o_bias"].to(device=device, dtype=dtype),
        )
        self.ff_norm = _LN(
            case_input["ff_norm_weight"].to(device=device, dtype=dtype),
            case_input["ff_norm_bias"].to(device=device, dtype=dtype),
            self.norm_eps,
        )
        self.ff_in = _Linear(
            case_input["ff_in_weight"].to(device=device, dtype=dtype),
            case_input["ff_in_bias"].to(device=device, dtype=dtype),
        )
        self.ff_out = _Linear(
            case_input["ff_out_weight"].to(device=device, dtype=dtype),
            case_input["ff_out_bias"].to(device=device, dtype=dtype),
        )

        # Pre-quantize encoder K/V (read-only, fixed).
        self.q_k, self.s_k = _quantize_tensor(
            case_input["encoder_k"].to(device=device, dtype=dtype)
        )
        self.q_v, self.s_v = _quantize_tensor(
            case_input["encoder_v"].to(device=device, dtype=dtype)
        )

    def forward(self, case_input):
        device = case_input["decoder_x"].device

        # Quantize runtime input decoder_x at the boundary, then dequantize for compute.
        q_x, s_x = _quantize_tensor(case_input["decoder_x"])
        x = _dequantize(q_x, s_x).to(device=device)

        # Dequantize fixed K/V for this run.
        k = _dequantize(self.q_k, self.s_k).to(device=device)
        v = _dequantize(self.q_v, self.s_v).to(device=device)

        heads = self.heads
        d_kv = self.d_kv

        # ---- Cross-attention sublayer (pre-norm style) ----
        # 1. LayerNorm on decoder state
        n1 = self.cross_norm(x)

        # 2. Q projection
        q = self.q_proj(n1)  # (B, T_q, hidden)

        B, T_q, H = q.shape
        # Reshape to (B, heads, T_q, d_kv)
        q = q.view(B, T_q, heads, d_kv).transpose(1, 2)

        # 3. Attention: scores = Q @ K^T * scale
        # K is (B, heads, T_kv, d_kv)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.attention_scale

        # 4. Softmax
        probs = F.softmax(scores, dim=-1)

        # 5. Attend: probs @ V -> (B, heads, T_q, d_kv)
        attn_out = torch.matmul(probs, v)

        # 6. Reshape back to (B, T_q, hidden)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T_q, H)

        # 7. Output projection + bias -> cross-attn delta
        cross_update = self.o_proj(attn_out)

        # 8. Add cross-attn delta to decoder state
        after_cross = x + cross_update

        # ---- Feed-forward sublayer ----
        # 9. Second LayerNorm
        ff_input = self.ff_norm(after_cross)

        # 10. FF-in: linear + bias + ReLU
        ff_hid = F.relu(self.ff_in(ff_input))

        # 11. FF-out: linear + bias  -> ff delta
        ff_update = self.ff_out(ff_hid)

        # Final delta = cross_update + ff_update (i.e. h_out - x)
        result = cross_update + ff_update

        # Return shape (1, 1, 1024) on input device, fp32
        return result.to(device=device, dtype=torch.float32)


SOLUTION = CrossAttentionDecoderSolution
