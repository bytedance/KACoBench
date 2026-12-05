# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Reference oracle for an MoE path with routed and always-on shared experts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _shared_expert_moe_path_components(
    case_input: dict[str, Any], *, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the routed and shared branches before their final sum."""
    x = case_input["x"].to(dtype)
    router = case_input["router"]
    router_bias = case_input["router_bias"]
    logits = F.linear(x.float(), router.float())
    # DeepSeek-OCR has no router bias. Its source package carries an exact zero
    # only because the shared case ABI predates this provenance. Cast that zero
    # to the native autocast logit dtype so it cannot promote the real BF16
    # router Linear output before the requested FP32 softmax.
    router_bias = router_bias.to(logits.dtype)
    scores = torch.softmax(
        logits + router_bias,
        dim=-1,
        dtype=torch.float32,
    )
    top_k = int(case_input["top_k"])
    weights, indices = torch.topk(scores, top_k, dim=-1)
    # Selected weights are normalized unless the case says otherwise.  Qwen1.5-MoE's
    # deployed contract has norm_topk_prob=false, so its real profiled cases keep
    # the selected probabilities exactly as returned by the full softmax.
    if bool(case_input.get("normalize_topk_prob", True)):
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    weights = weights * float(case_input.get("routed_scaling_factor", 1.0))

    num_experts = int(case_input["routed_gate"].shape[0])
    combine = torch.zeros(x.shape[0], num_experts, device=x.device, dtype=torch.float32)
    combine.scatter_add_(1, indices, weights)

    gate = torch.matmul(x, case_input["routed_gate"].to(dtype).transpose(-2, -1))
    up = torch.matmul(x, case_input["routed_up"].to(dtype).transpose(-2, -1))
    hidden = F.silu(gate) * up
    expert_output = torch.matmul(
        hidden, case_input["routed_down"].to(dtype).transpose(-2, -1)
    )
    routed = (combine.T.to(dtype).unsqueeze(-1) * expert_output).sum(dim=0)

    shared_hidden = F.silu(F.linear(x, case_input["shared_gate"].to(dtype))) * F.linear(
        x, case_input["shared_up"].to(dtype)
    )
    shared = F.linear(shared_hidden, case_input["shared_down"].to(dtype))
    use_shared_gate = bool(
        case_input.get("use_shared_expert_gate", "shared_expert_gate" in case_input)
    )
    if use_shared_gate:
        shared_scale = torch.sigmoid(
            F.linear(x, case_input["shared_expert_gate"].to(dtype))
        )
        shared = shared_scale * shared
    return routed.to(dtype), shared.to(dtype)


def _shared_expert_moe_path_output(
    case_input: dict[str, Any], *, dtype: torch.dtype
) -> torch.Tensor:
    routed, shared = _shared_expert_moe_path_components(case_input, dtype=dtype)
    return (routed + shared).to(dtype)
