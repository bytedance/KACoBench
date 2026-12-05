# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""L3 token re-roll helpers for timed token batches."""

from __future__ import annotations

from typing import Any

import torch


def _vocab_size_for(case_input: dict[str, Any]) -> int | None:
    """Best-effort vocab size for re-rolling a fresh token batch: from the LM ``model_config``,
    else the live ``module``'s config, else the generated ``weights`` config. ``None`` if none
    is discoverable (caller then falls back to the as-is representative batch)."""
    mc = case_input.get("model_config")
    if isinstance(mc, dict) and mc.get("vocab_size"):
        return int(mc["vocab_size"])
    for key in ("module", "weights"):
        cfg = getattr(case_input.get(key), "config", None)
        vocab = getattr(cfg, "vocab_size", None)
        if vocab:
            return int(vocab)
    return None


def fresh_token_ids_like(rep_ids, case_input, *, secret_seed, device):
    """Re-roll a token batch of the SAME shape as ``rep_ids`` from a runtime SECRET seed, so the
    timed forward runs on tokens the submission never saw during the untimed accuracy passes.
    Falls back to ``rep_ids`` unchanged if no vocab size is discoverable."""

    vocab = _vocab_size_for(case_input)
    if not vocab:
        return rep_ids
    g = torch.Generator(device=device).manual_seed(int(secret_seed) % (2**63 - 1))
    return torch.randint(
        0, vocab, tuple(rep_ids.shape), generator=g, device=device, dtype=torch.long
    )
