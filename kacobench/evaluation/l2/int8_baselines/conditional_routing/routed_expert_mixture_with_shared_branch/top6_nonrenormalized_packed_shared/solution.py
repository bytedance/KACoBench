# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference for shared_expert_moe_path.

Per-tensor symmetric INT8 quantization (ties-to-even rounding, -128 unused).
The router/softmax/topk path uses float32 (discrete control); weights and
activations that feed numerical matmuls are INT8-quantized once at the
public boundary and dequantized into float32 for the arithmetic.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _quantize_per_tensor(t: torch.Tensor):
    """Symmetric per-tensor INT8 quantization with ties-to-even rounding.

    Returns (q_int8, scale) where q_int8 is torch.int8 in [-127, 127].
    """
    assert torch.isfinite(t).all(), "quantize requires finite inputs"
    t_f32 = t.to(torch.float32).contiguous()
    amax = t_f32.abs().max()
    if amax.item() == 0.0:
        scale = torch.tensor(1.0, dtype=torch.float32, device=t.device)
        q = torch.zeros_like(t_f32, dtype=torch.int8)
        return q, scale
    scale = amax / 127.0
    # round-to-nearest, ties-to-even
    scaled = t_f32 / scale
    q = torch.round(scaled)
    # torch.round already does ties-to-even for floating values .5 on CUDA/CPU
    q = q.clamp(-127, 127).to(torch.int8)
    return q, scale


def _dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale


class _Solution:
    solution_id = "int8_quality_ref"

    def __init__(self, case_context):
        self._built = False
        # Quantized (static) weights
        self._qw = {}

        case_input = case_context["case_input"]
        device = case_input["x"].device
        # Quantize the static weight tensors once at build time.
        # Weights: all are bf16, we cast to fp32, quantize per-tensor.
        for name in (
            "routed_down",
            "routed_gate",
            "routed_up",
            "router",
            "shared_down",
            "shared_gate",
            "shared_up",
        ):
            t = case_input[name]
            if t.device != device:
                t = t.to(device)
            q, s = _quantize_per_tensor(t)
            self._qw[name] = (q, s)
        # router_bias is fp32, already small but we keep it as fp32 (control/bias)
        self._router_bias = case_input["router_bias"].to(
            device=device, dtype=torch.float32
        )
        self._device = device
        self._built = True

    def forward(self, case_input):
        # --- Constants / control inputs (do not quantize discrete control) ---
        top_k = int(case_input["top_k"])
        normalize_topk = bool(case_input.get("normalize_topk_prob", True))
        use_shared_gate = bool(
            case_input.get("use_shared_expert_gate", "shared_expert_gate" in case_input)
        )
        routed_scaling = float(case_input.get("routed_scaling_factor", 1.0))

        device = case_input["x"].device
        out_dtype = case_input["x"].dtype
        # Bring x into float32 (bf16->fp32)
        x = case_input["x"].to(device=device, dtype=torch.float32)

        if not self._built:
            # build not called - quantize weights on the fly once
            self.build({"case_input": case_input})

        # Ensure weights live on this device
        for name, (q, s) in self._qw.items():
            if q.device != device:
                self._qw[name] = (
                    q.to(device),
                    s.to(device) if s.device != device else s,
                )
        if self._router_bias.device != device:
            self._router_bias = self._router_bias.to(device)

        # =====================================================================
        # Quantize x ONCE at the public operation boundary. All numerical
        # computation below uses the dequantized value x_f.
        # =====================================================================
        x_q, x_s = _quantize_per_tensor(x)
        x_f = _dequantize(x_q, x_s)  # (T, 1280)

        # =====================================================================
        # Router / top-k selection (discrete/control path).
        # Logits are computed in float32 on dequantized operands; softmax/topk
        # yields indices and weights (indices are discrete; weights feed the
        # expert combine so they stay float32).
        # =====================================================================
        router_q, router_s = self._qw["router"]
        router = _dequantize(router_q, router_s)  # (64, 1280)
        logits = F.linear(x_f, router)  # (T, 64) float32
        logits = logits + self._router_bias.to(logits.dtype)
        scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
        weights, indices = torch.topk(scores, top_k, dim=-1)
        if normalize_topk:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        weights = weights * routed_scaling

        num_experts = int(self._qw["routed_gate"][0].shape[0])
        combine = torch.zeros(
            x.shape[0], num_experts, device=device, dtype=torch.float32
        )
        combine.scatter_add_(1, indices, weights)

        # =====================================================================
        # Routed experts — batched over all 64 experts.
        # routed_gate : (64, 896, 1280)  gate(x @ W_gate.T)  -> (64, T, 896)
        # routed_up   : (64, 896, 1280)  x @ W_up.T         -> (64, T, 896)
        # SwiGLU      : silu(gate) * up
        # routed_down : (64, 1280, 896)  hidden @ W_down.T  -> (64, T, 1280)
        # Weighted combine via the per-(token,expert) scores.
        # =====================================================================
        rg_q, rg_s = self._qw["routed_gate"]  # (64,896,1280)
        ru_q, ru_s = self._qw["routed_up"]  # (64,896,1280)
        rd_q, rd_s = self._qw["routed_down"]  # (64,1280,896)

        rg_f = _dequantize(rg_q, rg_s)
        ru_f = _dequantize(ru_q, ru_s)
        rd_f = _dequantize(rd_q, rd_s)

        gate = torch.einsum("tk,eik->eti", x_f, rg_f)  # (64, T, 896)
        up = torch.einsum("tk,eik->eti", x_f, ru_f)  # (64, T, 896)
        hidden = F.silu(gate) * up  # (64, T, 896)
        expert_out = torch.einsum("eti,eni->etn", hidden, rd_f)  # (64, T, 1280)

        # combine: (T, E); combine over E
        routed_out = torch.einsum("te,etn->tn", combine, expert_out)  # (T, 1280)

        # =====================================================================
        # Shared branch (single SwiGLU MLP)
        # shared_gate : (1792, 1280)
        # shared_up   : (1792, 1280)
        # shared_down : (1280, 1792)
        # =====================================================================
        sg_q, sg_s = self._qw["shared_gate"]
        su_q, su_s = self._qw["shared_up"]
        sd_q, sd_s = self._qw["shared_down"]
        sg_f = _dequantize(sg_q, sg_s)
        su_f = _dequantize(su_q, su_s)
        sd_f = _dequantize(sd_q, sd_s)

        sh_gate = F.linear(x_f, sg_f)  # (T, 1792)
        sh_up = F.linear(x_f, su_f)  # (T, 1792)
        sh_hidden = F.silu(sh_gate) * sh_up
        shared_out = F.linear(sh_hidden, sd_f)  # (T, 1280)

        if use_shared_gate:
            seg = case_input.get("shared_expert_gate")
            if seg is not None:
                cache_key = "_seg_cache"
                if not hasattr(self, cache_key):
                    seg_q, seg_s = _quantize_per_tensor(
                        seg.to(device=device, dtype=torch.float32)
                    )
                    setattr(self, cache_key, (seg_q, seg_s))
                seg_q, seg_s = getattr(self, cache_key)
                if seg_q.device != device:
                    seg_q = seg_q.to(device)
                    seg_s = seg_s.to(device)
                    setattr(self, cache_key, (seg_q, seg_s))
                seg_f = _dequantize(seg_q, seg_s)
                shared_scale = torch.sigmoid(F.linear(x_f, seg_f))
                shared_out = shared_scale * shared_out

        out = routed_out + shared_out
        return out.to(dtype=out_dtype)


SOLUTION = _Solution
