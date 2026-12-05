# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 reference implementation for layerscale_swiglu_encoder_block (vision_sequence).

Per-tensor symmetric INT8 quantization at the operation boundary, float32 arithmetic
for all intermediate computation.
"""

import torch
import torch.nn.functional as F


def quantize_tensor(t: torch.Tensor) -> torch.Tensor:
    """Quantize a float32 tensor to INT8 and dequantize back to float32.

    Per-tensor symmetric: scale = amax / 127, round-to-nearest ties-to-even,
    clamp to [-127, 127]. The -128 bin is unused. All-zero tensors use scale=1.0.
    """
    assert t.dtype == torch.float32, f"expected float32, got {t.dtype}"
    amax = t.abs().max()
    if amax == 0.0:
        scale = 1.0
    else:
        scale = amax / 127.0
    q = torch.round(t / scale)  # round-to-nearest ties-to-even (bankers rounding)
    q = q.clamp(-127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


class LayerScaleSwiGLUEncoderBlockSolution:
    solution_id = "int8_layerscale_swiglu_encoder_block"

    def __init__(self, case_context):
        # No preprocessing needed; all quantization happens at run() boundary.
        pass

    def forward(self, case_input):
        # Extract inputs
        x = case_input["x"]
        attn_out_w = case_input["attn_out"]
        attn_out_b = case_input["attn_out_bias"]
        branch_scales = case_input["branch_scales"]
        ff_in_w = case_input["ff_in"]
        ff_in_b = case_input["ff_in_bias"]
        ff_out_w = case_input["ff_out"]
        ff_out_b = case_input["ff_out_bias"]
        heads = case_input["heads"]
        norm_biases = case_input["norm_biases"]
        norm_eps = float(case_input["norm_eps"])
        norm_weights = case_input["norm_weights"]
        qkv_bias = case_input["qkv_bias"]
        qkv_w = case_input["qkv_weight"]

        # Original device/dtype for output
        orig_device = x.device
        orig_dtype = torch.float32  # All inputs are FP32

        # Ensure float32 for quantization
        def to_f32(t):
            return t.to(torch.float32) if t.dtype != torch.float32 else t

        x = to_f32(x)
        attn_out_w = to_f32(attn_out_w)
        attn_out_b = to_f32(attn_out_b)
        branch_scales = to_f32(branch_scales)
        ff_in_w = to_f32(ff_in_w)
        ff_in_b = to_f32(ff_in_b)
        ff_out_w = to_f32(ff_out_w)
        ff_out_b = to_f32(ff_out_b)
        norm_biases = to_f32(norm_biases)
        norm_weights = to_f32(norm_weights)
        qkv_bias = to_f32(qkv_bias)
        qkv_w = to_f32(qkv_w)

        # ---- Quantize all floating-point operands at the boundary ----
        x = quantize_tensor(x)
        qkv_w = quantize_tensor(qkv_w)
        qkv_bias = quantize_tensor(qkv_bias)
        attn_out_w = quantize_tensor(attn_out_w)
        attn_out_b = quantize_tensor(attn_out_b)
        ff_in_w = quantize_tensor(ff_in_w)
        ff_in_b = quantize_tensor(ff_in_b)
        ff_out_w = quantize_tensor(ff_out_w)
        ff_out_b = quantize_tensor(ff_out_b)
        norm_weights = quantize_tensor(norm_weights)
        norm_biases = quantize_tensor(norm_biases)
        branch_scales = quantize_tensor(branch_scales)

        # Extract per-branch parameters
        ln1_w = norm_weights[0]  # (1536,)
        ln1_b = norm_biases[0]  # (1536,)
        ln2_w = norm_weights[1]  # (1536,)
        ln2_b = norm_biases[1]  # (1536,)
        ls1 = branch_scales[0]  # (1536,)
        ls2 = branch_scales[1]  # (1536,)

        B, N, D = x.shape  # (1, 257, 1536)
        head_dim = D // heads  # 64

        # =========================================================================
        # Attention branch (Pre-LN -> QKV -> MHA -> OutProj -> LayerScale -> Residual)
        # =========================================================================

        # Pre-LayerNorm 1
        residual = x
        h = F.layer_norm(x, (D,), weight=ln1_w, bias=ln1_b, eps=norm_eps)

        # QKV linear: h @ qkv_w.T + qkv_bias
        qkv = F.linear(h, qkv_w, qkv_bias)  # (B, N, 3*D)
        qkv = qkv.reshape(B, N, 3, heads, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # each (B, heads, N, head_dim)

        # Scaled dot-product attention (bidirectional / full attention)
        scale_attn = head_dim**-0.5
        attn_scores = (
            torch.matmul(Q, K.transpose(-2, -1)) * scale_attn
        )  # (B, heads, N, N)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_weights, V)  # (B, heads, N, head_dim)

        # Reshape back
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)  # (B, N, D)

        # Output projection
        attn_out = F.linear(attn_out, attn_out_w, attn_out_b)

        # LayerScale + residual
        attn_out = attn_out * ls1
        x = residual + attn_out

        # =========================================================================
        # SwiGLU FFN branch (Pre-LN -> FFIn -> SwiGLU -> FFOut -> LayerScale -> Residual)
        # =========================================================================

        # Pre-LayerNorm 2
        residual = x
        h = F.layer_norm(x, (D,), weight=ln2_w, bias=ln2_b, eps=norm_eps)

        # FF input projection: (B, N, D) -> (B, N, 2*hidden)
        ff_hidden = F.linear(h, ff_in_w, ff_in_b)  # (B, N, 8192)
        gate, value = ff_hidden.chunk(2, dim=-1)  # each (B, N, 4096)

        # SwiGLU: silu(gate) * value
        ff_hidden = F.silu(gate) * value

        # FF output projection
        ff_out = F.linear(ff_hidden, ff_out_w, ff_out_b)  # (B, N, D)

        # LayerScale + residual
        ff_out = ff_out * ls2
        x = residual + ff_out

        return x.to(orig_device)


SOLUTION = LayerScaleSwiGLUEncoderBlockSolution
