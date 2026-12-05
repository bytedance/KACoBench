# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.l2.operator_bindings — the RUNTIME BINDING layer for L1/L2 operator oracles.

The pure-declaration registry (``kacobench.operators``) is stdlib-only and carries NO callables. This
module — in the trusted runtime layer, where importing torch + the answer-side oracle functions is
fine — BINDS each L1/L2 ``runner`` to its baseline-oracle callable, keyed by the same runner strings.
``dispatch.torch_ref`` looks the oracle up here instead of running a per-runner if-ladder.

IMPORT DIRECTION (load-bearing): this module imports ONLY ``.oracles`` and the ``frozen_l2_*`` oracles (answer-side
primitives). It MUST NOT import ``dispatch`` or ``l3_eval`` — that would create a
``dispatch -> operator_bindings -> dispatch`` cycle. It binds ONLY the L1/L2 tensor oracles; L3
builders and eval specs live in the family registry ``kacobench.evaluation.l3.families``.

Each binding is ``(meta, case_input, dtype) -> torch.Tensor``.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

from .frozen_l2_pairwise import pairwise_output
from .frozen_l2_positionwise import positionwise_output
from .frozen_l2_state import persistent_state_output
from .frozen_l2_structures import structural_output
from .frozen_l2_qwen_decoder import qwen18_decoder_layer_output

from .oracles.conv import _convolution_output
from .oracles.cross_attention_decoder import _cross_attention_decoder_block_delta
from .oracles.gqa_decode import _grouped_query_decode_output
from .oracles.moe import _moe_dispatch_output
from .oracles.moe_shared import _shared_expert_moe_path_output

OracleFn = Callable[[dict[str, Any], dict[str, Any], "torch.dtype"], "torch.Tensor"]


# --- per-runner oracle bodies ------------------------------------------------------------------ #


def _oracle_attention(meta, ci, dtype):
    q = ci["q"].to(dtype)
    k = ci["k"].to(dtype)
    v = ci["v"].to(dtype)
    scale = (
        q.shape[-1] ** -0.5
        if "attention_scale" not in ci
        else float(ci["attention_scale"])
    )
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if q.shape[2] > 1:
        query_positions = torch.arange(q.shape[2], device=q.device).unsqueeze(-1)
        key_positions = torch.arange(k.shape[2], device=q.device).unsqueeze(0)
        scores = scores.masked_fill(
            ~(key_positions <= query_positions).view(1, 1, q.shape[2], k.shape[2]),
            torch.finfo(scores.dtype).min,
        )
    return torch.matmul(F.softmax(scores, dim=-1), v)


def _oracle_grouped_query_prefill(meta, ci, dtype):
    q, k, v = (ci[name].to(dtype) for name in ("q", "k", "v"))
    repeat = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(repeat, dim=1)
    v = v.repeat_interleave(repeat, dim=1)
    # The logical contract is causal scaled-dot-product GQA over prepared Q/K/V.
    # Use the same numerically stable SDPA boundary as the final LongVILA phase;
    # no claim is made about a fused kernel's internal accumulation dtype.
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=True,
        scale=float(ci["attention_scale"]),
    )


def _oracle_grouped_query_decode(meta, ci, dtype):
    return _grouped_query_decode_output(ci, dtype=dtype)


def _oracle_cross_attention_decoder_block(meta, ci, dtype):
    return _cross_attention_decoder_block_delta(ci, dtype=dtype)


def _oracle_convolution(meta, ci, dtype):
    return _convolution_output(ci, dtype=dtype)


def _oracle_moe_dispatch(meta, ci, dtype):
    return _moe_dispatch_output(ci, dtype=dtype)


def _oracle_shared_expert_moe_path(meta, ci, dtype):
    return _shared_expert_moe_path_output(ci, dtype=dtype)


def _oracle_frozen_pairwise(meta, ci, dtype):
    return pairwise_output(meta, ci, dtype)


def _oracle_frozen_positionwise(meta, ci, dtype):
    return positionwise_output(meta, ci, dtype)


def _oracle_frozen_persistent_state(meta, ci, dtype):
    return persistent_state_output(meta, ci, dtype)


def _oracle_frozen_structural(meta, ci, dtype):
    return structural_output(meta, ci, dtype)


def _oracle_frozen_qwen18_decoder_layer(meta, ci, dtype):
    return qwen18_decoder_layer_output(meta, ci, dtype)


# runner -> oracle callable. ONLY the L1/L2 tensor runners; L3 stays inline in dispatch.
L1L2_ORACLES: dict[str, OracleFn] = {
    "frozen_pairwise_reference": _oracle_frozen_pairwise,
    "frozen_positionwise_reference": _oracle_frozen_positionwise,
    "frozen_persistent_state_reference": _oracle_frozen_persistent_state,
    "frozen_structural_reference": _oracle_frozen_structural,
    "frozen_qwen18_decoder_layer_reference": _oracle_frozen_qwen18_decoder_layer,
    "attention_kv_reference": _oracle_attention,
    "grouped_query_prefill_reference": _oracle_grouped_query_prefill,
    "grouped_query_decode_reference": _oracle_grouped_query_decode,
    "convolution_reference": _oracle_convolution,
    "moe_path_reference": _oracle_moe_dispatch,
    "shared_expert_moe_path_reference": _oracle_shared_expert_moe_path,
    "cross_attention_decoder_block_delta_reference": _oracle_cross_attention_decoder_block,
}


def oracle_for(meta: dict[str, Any]) -> OracleFn | None:
    """The L1/L2 oracle callable for this case's runner, or None for an L3 runner (handled inline)."""
    return L1L2_ORACLES.get(meta.get("runner", ""))


__all__ = ["L1L2_ORACLES", "oracle_for", "OracleFn"]
