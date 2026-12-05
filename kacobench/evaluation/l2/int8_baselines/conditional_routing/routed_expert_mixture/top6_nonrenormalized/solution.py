# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""
INT8 quality-reference implementation for top6_nonrenormalized MoE.

Per-tensor symmetric INT8 quantization:
  - Each weight tensor (gate, up, down, router) is quantized once in build().
  - Activation x is quantized once per run() at the operation boundary.
  - All matmul / reduction / accumulation runs in float32 on dequantized values.
  - Intermediates (router scores, gate/up projections, silu, hidden states)
    are NOT re-quantized.
"""

import torch
import torch.nn.functional as F


def quantize_int8(tensor):
    """
    Per-tensor symmetric INT8 quantization with round-to-nearest, ties-to-even.

    Returns (q_int8, scale) where:
      amax = max(abs(tensor))
      scale = amax / 127   (or 1.0 for an all-zero tensor)
      q = clamp(round_ties_to_even(tensor / scale), -127, 127) as int8
    The -128 bin is intentionally unused.
    """
    assert tensor.dtype in (torch.float32, torch.bfloat16, torch.float16), (
        f"unexpected dtype for quantization: {tensor.dtype}"
    )
    t = tensor.to(torch.float32)
    if not torch.isfinite(t).all():
        raise ValueError("Non-finite values in tensor to quantize")
    amax = t.abs().max()
    if amax == 0.0:
        scale = 1.0
        q = torch.zeros_like(t, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    q = torch.clamp(torch.round(t / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def dequantize_int8(q, scale):
    """Dequantize an int8 tensor back to float32."""
    return q.to(torch.float32) * scale


class Int8MoESolution:
    solution_id = "int8_per_tensor_moe"

    def __init__(self, case_context):
        # Quantized (int8 + scale) fixed weights, populated in build().
        self._gate_q = None
        self._gate_scale = None
        self._up_q = None
        self._up_scale = None
        self._down_q = None
        self._down_scale = None
        self._router_q = None
        self._router_scale = None
        self._top_k = None
        self._device = None

        case_input = case_context["case_input"]

        # Remember top_k and device.
        self._top_k = int(case_input["top_k"])
        self._device = case_input["x"].device

        # Cast bf16 weights to float32 then quantize each as one tensor.
        gate = case_input["gate"].to(torch.float32)  # (E, I, H)
        up = case_input["up"].to(torch.float32)  # (E, I, H)
        down = case_input["down"].to(torch.float32)  # (E, H, I)
        router = case_input["router"].to(torch.float32)  # (E, H)

        self._gate_q, self._gate_scale = quantize_int8(gate)
        self._up_q, self._up_scale = quantize_int8(up)
        self._down_q, self._down_scale = quantize_int8(down)
        self._router_q, self._router_scale = quantize_int8(router)

        # Move quantized weights to the input device if needed.
        self._gate_q = self._gate_q.to(self._device)
        self._up_q = self._up_q.to(self._device)
        self._down_q = self._down_q.to(self._device)
        self._router_q = self._router_q.to(self._device)

    def forward(self, case_input):
        """
        Run the MoE forward pass on INT8-quantized weights and activations.

        All arithmetic is in float32 on dequantized values; the final output is
        cast back to bf16 to match the reference output dtype.
        """
        x_bf16 = case_input["x"]
        top_k = int(case_input.get("top_k", self._top_k))
        device = x_bf16.device

        # ---- Dequantize fixed weights to float32 ---------------------------
        gate_f32 = dequantize_int8(
            self._gate_q.to(device), self._gate_scale
        )  # (E, I, H)
        up_f32 = dequantize_int8(self._up_q.to(device), self._up_scale)  # (E, I, H)
        down_f32 = dequantize_int8(
            self._down_q.to(device), self._down_scale
        )  # (E, H, I)
        router_f32 = dequantize_int8(
            self._router_q.to(device), self._router_scale
        )  # (E, H)

        # ---- Quantize activation x once at the boundary ---------------------
        x_f32 = x_bf16.to(torch.float32)
        x_q, x_scale = quantize_int8(x_f32)
        x_dq = dequantize_int8(x_q, x_scale)  # (T, H)

        T, H = x_dq.shape
        E = gate_f32.shape[0]
        I = gate_f32.shape[1]

        # ---- Routing: scores = softmax(x @ W_router^T) ----------------------
        # Computed in float32 on dequantized operands.
        logits = x_dq @ router_f32.t()  # (T, E)
        scores = F.softmax(logits, dim=-1)
        w, idx = torch.topk(scores, top_k, dim=-1)  # w, idx: (T, K)

        # ---- FFN: for each (token, selected-expert) pair --------------------
        # Gather the expert weights actually used, then compute the SwiGLU FFN
        # in a single batched matmul per projection.
        #
        # idx is (T, K).  Flatten the selected-expert dimension to (T*K,).
        idx_flat = idx.reshape(-1)  # (T*K,)
        w_flat = w.reshape(-1, 1)  # (T*K, 1)

        # Selected expert weights: (T*K, I, H) for gate/up, (T*K, H, I) for down.
        gate_sel = gate_f32[idx_flat]  # (T*K, I, H)
        up_sel = up_f32[idx_flat]  # (T*K, I, H)
        down_sel = down_f32[idx_flat]  # (T*K, H, I)

        # Repeat each token's activation K times (one per selected expert).
        x_rep = x_dq.unsqueeze(1).expand(T, top_k, H).reshape(T * top_k, H)  # (T*K, H)

        # gate_proj = x @ gate_e^T  ->  (T*K, I)
        gate_proj = torch.bmm(x_rep.unsqueeze(1), gate_sel.transpose(1, 2)).squeeze(1)
        # up_proj = x @ up_e^T      ->  (T*K, I)
        up_proj = torch.bmm(x_rep.unsqueeze(1), up_sel.transpose(1, 2)).squeeze(1)

        # SwiGLU: silu(gate_proj) * up_proj  ->  (T*K, I)
        hidden = F.silu(gate_proj) * up_proj

        # down_proj = hidden @ down_e^T  ->  (T*K, H)
        ffn_out = torch.bmm(hidden.unsqueeze(1), down_sel.transpose(1, 2)).squeeze(1)

        # Weight by router weight: w_{t,e} * ffn_e(x_t)
        weighted = ffn_out * w_flat  # (T*K, H)

        # Sum over the K selected experts per token.
        y = weighted.view(T, top_k, H).sum(dim=1)  # (T, H)

        # Cast back to bf16 to match reference output dtype.
        return y.to(torch.bfloat16)


SOLUTION = Int8MoESolution
