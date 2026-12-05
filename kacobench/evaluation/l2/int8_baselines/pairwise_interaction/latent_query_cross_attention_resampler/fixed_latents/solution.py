# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality reference for latent_query_cross_attention_resampler / fixed_latents.

Per-tensor symmetric INT8: one scale per floating-point operand at the public operation
boundary. Weights/biases may be pre-quantized once in `build()`; runtime activations are
quantized in `run()`. The dequantized values flow through the native math in float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _qdq(x: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize-dequantize with round-to-nearest, ties-to-even.

    * finite input required
    * amax = max(abs(x)); scale = amax/127 (or 1.0 if amax == 0)
    * q = clamp(round(x/scale), -127, 127) cast to int8; the -128 bucket is intentionally unused
    * returns q.float() * scale (same shape/dtype/device as x, but float32 compute)
    """
    if not x.is_floating_point():
        return x
    f = x.detach().to(torch.float32)
    if not torch.isfinite(f).all():
        raise ValueError("INT8 quantization requires finite inputs")
    amax = f.abs().amax()
    scale = (
        amax / 127.0
        if bool(amax.item() > 0)
        else torch.tensor(1.0, dtype=torch.float32, device=f.device)
    )
    q = torch.clamp(torch.round(f / scale), -127.0, 127.0).to(torch.int8)
    return q.to(torch.float32) * scale


class Solution:
    solution_id = "int8_per_tensor_latent_resampler"

    def __init__(self, case_context) -> None:
        self._qw = self._qb = None
        self._kw = self._kb = None
        self._vw = self._vb = None
        self._ow = self._ob = None
        self._out_dtype: torch.dtype | None = None
        self._built = False

        # For formal L2, `case_input` is the full dict (weights + runtime tensors).
        # Pre-quantize weights/biases once; run() will quantize the per-call activations.
        ci = case_context.get("case_input", case_context)
        self._qw = _qdq(ci["q_weight"])
        self._qb = _qdq(ci["q_bias"])
        self._kw = _qdq(ci["k_weight"])
        self._kb = _qdq(ci["k_bias"])
        self._vw = _qdq(ci["v_weight"])
        self._vb = _qdq(ci["v_bias"])
        self._ow = _qdq(ci["out_weight"])
        self._ob = _qdq(ci["out_bias"])
        self._out_dtype = ci["q_weight"].dtype
        self._built = True

    def forward(self, case_input) -> torch.Tensor:
        heads = int(case_input["heads"])
        if (
            str(case_input.get("visibility_policy", "causal_no_mask"))
            != "causal_no_mask"
        ):
            raise ValueError("frozen policy requires causal_no_mask")

        # Weights: use pre-quantized copies from build() when available.
        if self._built:
            qw, qb, kw, kb, vw, vb, ow, ob = (
                self._qw,
                self._qb,
                self._kw,
                self._kb,
                self._vw,
                self._vb,
                self._ow,
                self._ob,
            )
            out_dtype = self._out_dtype
        else:
            qw = _qdq(case_input["q_weight"])
            qb = _qdq(case_input["q_bias"])
            kw = _qdq(case_input["k_weight"])
            kb = _qdq(case_input["k_bias"])
            vw = _qdq(case_input["v_weight"])
            vb = _qdq(case_input["v_bias"])
            ow = _qdq(case_input["out_weight"])
            ob = _qdq(case_input["out_bias"])
            out_dtype = case_input["q_weight"].dtype

        # Activations: quantize at the public operation boundary.
        vision = _qdq(case_input["vision_tokens"]).float()
        latent = _qdq(case_input["latent_queries"]).float()
        source = torch.cat([vision, latent], dim=1)

        dim = latent.shape[-1] // heads
        q = (
            F.linear(latent, qw, qb)
            .view(latent.shape[0], latent.shape[1], heads, dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(source, kw, kb)
            .view(source.shape[0], source.shape[1], heads, dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(source, vw, vb)
            .view(source.shape[0], source.shape[1], heads, dim)
            .transpose(1, 2)
        )

        # Frozen L3 contract: mask-free cross-attention with is_causal=True.
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ctx = ctx.transpose(1, 2).reshape_as(latent)
        out = F.linear(ctx, ow, ob)
        return out.to(dtype=out_dtype)


SOLUTION = Solution
