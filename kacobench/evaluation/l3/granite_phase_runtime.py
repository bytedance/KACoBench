# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Official GraniteMoeHybrid prefill/decode bridge across Transformers runtimes.

Transformers 4.57.x requires generation's ``prepare_inputs_for_generation``
path to allocate ``HybridMambaAttentionDynamicCache``.  A bare
``forward(use_cache=True)`` intentionally returns no cache.  Transformers
5.12.x moved cache construction into the model forward.  This adapter follows
the installed runtime's official preparation semantics and never fabricates a
cache or reimplements Granite model code.
"""

from __future__ import annotations

import inspect
from typing import Any


def is_granite_hybrid_module(module: Any) -> bool:
    return (
        getattr(getattr(module, "config", None), "model_type", None)
        == "granitemoehybrid"
    )


def _cache_position(cache: Any | None, input_ids: Any) -> Any:
    import torch

    start = 0 if cache is None else int(cache.get_seq_length())
    return torch.arange(
        start,
        start + int(input_ids.shape[1]),
        dtype=torch.int64,
        device=input_ids.device,
    )


def _prepared_inputs(
    module: Any,
    input_ids: Any,
    *,
    attention_mask: Any | None,
    past_key_values: Any | None,
) -> dict[str, Any]:
    if not is_granite_hybrid_module(module):
        raise TypeError("Granite phase adapter received a non-GraniteMoeHybrid module")
    prepare = getattr(module, "prepare_inputs_for_generation", None)
    if not callable(prepare):
        raise TypeError(
            "Granite module has no official generation input preparation method"
        )

    parameters = inspect.signature(prepare).parameters
    kwargs: dict[str, Any] = {
        "past_key_values": past_key_values,
        "attention_mask": attention_mask,
        "use_cache": True,
    }
    if "cache_position" in parameters:
        # Transformers 4.57.x: this official model override creates
        # HybridMambaAttentionDynamicCache when past_key_values is absent.
        kwargs["cache_position"] = _cache_position(past_key_values, input_ids)
    elif "next_sequence_length" in parameters:
        # Transformers 5.12.x: the generic generation preparation path leaves
        # cache creation to GraniteMoeHybridModel.forward.
        kwargs["next_sequence_length"] = int(input_ids.shape[1])
        kwargs["is_first_iteration"] = past_key_values is None

    prepared = prepare(input_ids, **kwargs)
    if not isinstance(prepared, dict) or (
        prepared.get("input_ids") is None and prepared.get("inputs_embeds") is None
    ):
        raise ValueError(
            "official Granite generation preparation returned invalid model inputs"
        )
    if "use_cache" not in prepared:
        prepared["use_cache"] = True
    return prepared


def granite_prefill_forward(
    module: Any, input_ids: Any, *, attention_mask: Any | None = None
) -> Any:
    """Run generation prefill, retaining only the last-position vocabulary logits."""
    prepared = _prepared_inputs(
        module,
        input_ids,
        attention_mask=attention_mask,
        past_key_values=None,
    )
    if "logits_to_keep" not in inspect.signature(module.forward).parameters:
        raise TypeError("Granite prefill runtime does not support logits_to_keep")
    prepared["logits_to_keep"] = 1
    output = module(**prepared)
    if getattr(output, "past_key_values", None) is None:
        raise ValueError("official Granite prefill did not return its hybrid cache")
    logits = getattr(output, "logits", None)
    if logits is None or logits.dim() != 3 or logits.shape[1] != 1:
        raise ValueError("official Granite prefill did not return last-position logits")
    return output


def granite_decode_forward(
    module: Any,
    input_ids: Any,
    past_key_values: Any,
    *,
    attention_mask: Any | None = None,
) -> Any:
    """Run one Granite decode step from the exact prefill cache trajectory."""
    if past_key_values is None:
        raise ValueError("Granite decode requires an official prefill cache")
    prepared = _prepared_inputs(
        module,
        input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
    )
    output = module(**prepared)
    if getattr(output, "past_key_values", None) is None:
        raise ValueError(
            "official Granite decode did not return its updated hybrid cache"
        )
    return output


__all__ = [
    "granite_decode_forward",
    "granite_prefill_forward",
    "is_granite_hybrid_module",
]
