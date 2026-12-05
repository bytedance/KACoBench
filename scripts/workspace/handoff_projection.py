# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared disclosure rules for author-side handoff card/spec projection."""

from __future__ import annotations

from typing import Any


# Operation/shape contract only. Numerical distributions, profiles, structured difficulty knobs,
# provenance, and generation controls are deliberately absent.
L12_PUBLIC_PARAM_KEYS: tuple[str, ...] = (
    "operation",
    "m",
    "n",
    "k",
    "batch_size",
    "broadcast_a",
    "broadcast_b",
    "channels",
    "seq_len",
    "kernel_size",
    "in_features",
    "out_features",
    "rows",
    "cols",
    "rank",
    "residual_cols",
    "out_channels",
    "height",
    "width",
    "depth",
    "hidden_size",
    "hidden_features",
    "intermediate_size",
    "shared_intermediate_size",
    "state_size",
    "chunk_size",
    "num_experts",
    "num_tokens",
    "top_k",
    "heads",
    "kv_heads",
    "head_dim",
    "head_v_dim",
    "q_len",
    "kv_len",
    "query_len",
    "memory_len",
    "d_kv",
    "d_nope",
    "d_rope",
    "kv_lora_rank",
    "num_groups",
    "expansion_factor",
    "window_size",
    "shift_size",
    "loop_steps",
    "activation",
    "gated",
    "training_forward",
    "dropout_p",
    "block_layout",
    "phase",
    "conv_padding_mode",
    "b_layout",
    "rope_theta",
    "rms_eps",
    "norm_eps",
    "ln_eps",
)


def project_l12_parameters(meta: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed projection of L1/L2 parameters into the agent-visible contract."""
    params = meta.get("parameters") or {}
    if not isinstance(params, dict):
        return {}
    return {key: params[key] for key in L12_PUBLIC_PARAM_KEYS if key in params}


__all__ = ["L12_PUBLIC_PARAM_KEYS", "project_l12_parameters"]
