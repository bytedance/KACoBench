# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Top-k mixture-of-experts reference calculation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .common import _activation


def _moe_dispatch_output(case_input: dict[str, Any], *, dtype) -> torch.Tensor:
    """Top-k MoE row dispatch + per-expert SwiGLU FFN, combined into the routed output.

    This is the VECTORIZED form of the (mathematically identical) reference: instead of a Python
    ``for`` loop over experts — each iteration running a dense FFN over ALL tokens and masking the
    contribution — the per-expert GEMMs are done as ONE batched ``(E, T, *)`` matmul and the routed
    combine is a single weighted reduction over the expert axis. The arithmetic is the same one such a
    loop performs (same softmax routing, same top-k, same per-expert ``silu(x@gateᵀ)*(x@upᵀ)@downᵀ``
    in the reference ``dtype``, same combine weights); batching only removes the interpreter overhead,
    so the baseline is a real batched-GEMM reference rather than a Python expert loop.

    Shapes: ``x`` ``(T, k)``; ``router`` ``(E, k)``;
    ``gate``/``up`` ``(E, h, k)``; ``down`` ``(E, k, h)`` (so ``down.shape[-2] == k`` is the output
    width). The dense per-expert work matches the loop exactly — the FFN of token ``t`` for expert
    ``e`` depends only on row ``t`` of ``x``, so batching over experts does not change any value.
    """
    tensors = case_input
    x = tensors["x"].to(torch.float32)
    router = tensors["router"].to(torch.float32)
    # Final DeepSeek-OCR performs the router Linear itself in FP32, before the
    # FP32 softmax.  Expert projections remain in the source BF16 dtype.
    scores = torch.softmax(
        F.linear(x.float(), router.float()), dim=-1, dtype=torch.float32
    )
    num_experts = int(tensors["gate"].shape[0])
    top_k = max(1, min(int(tensors["top_k"]), scores.shape[-1]))
    weights, indices = torch.topk(scores, top_k, dim=-1)

    # Per-token, per-expert combine weight: a per-expert loop computes, for each expert e,
    # ``(weights * (indices == e)).sum(-1)``. Because top-k indices are distinct per row, this is a
    # scatter of the top-k weights into a dense ``(T, E)`` table (fp32, then cast to ``dtype``).
    combine = torch.zeros(x.shape[0], num_experts, device=x.device, dtype=weights.dtype)
    combine.scatter_add_(1, indices, weights)
    combine = combine.to(dtype)  # (T, E)

    # Batched per-expert SwiGLU FFN over ALL tokens, in the reference dtype — one (E, T, *) matmul
    # per projection instead of E Python iterations. matmul broadcasts the (T, k) activation over
    # the expert batch, i.e. expert e computes exactly ``x @ gate[e]ᵀ`` etc., as a per-expert loop would.
    x_d = x.to(dtype)
    gate_w = tensors["gate"].to(dtype)  # (E, h, k)
    up_w = tensors["up"].to(dtype)  # (E, h, k)
    down_w = tensors["down"].to(dtype)  # (E, k, h)
    gate = torch.matmul(x_d, gate_w.transpose(-2, -1))  # (E, T, h)
    up = torch.matmul(x_d, up_w.transpose(-2, -1))  # (E, T, h)
    hidden = _activation(gate, "silu") * up  # (E, T, h)
    expert_out = torch.matmul(hidden.to(dtype), down_w.transpose(-2, -1))  # (E, T, k)

    # Routed combine: output[t] = sum_e combine[t, e] * expert_out[e, t]. The per-element product
    # matches ``token_weight * ffn`` of a per-expert loop; experts a token does not route to
    # contribute weight 0 (an exact no-op in the sum), so this equals the loop's masked accumulation.
    weighted = combine.transpose(0, 1).unsqueeze(-1) * expert_out  # (E, T, k)
    return weighted.sum(dim=0).to(dtype)
