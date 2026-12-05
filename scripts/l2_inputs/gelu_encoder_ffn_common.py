# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared tensor helpers for the B1 DNABERT and T6 BGE reranker L2 materializers.

Both sources are BERT-style encoders. This module holds the pieces their
materializers share: exact FP32 tensor copies, the padding additive attention
bias rebuilt from a real token mask, and the checkpoint-native weight extraction
for the exact-GELU feed-forward and the post-norm GELU encoder layer. Each
per-source materializer owns its own checkpoint loading, real forward, boundary
capture, oracle parity and package writing — this module never loads a
checkpoint, never runs a forward and never writes case metadata.
"""

from __future__ import annotations

from typing import Any

import torch


def fp32(value: torch.Tensor) -> torch.Tensor:
    """Return the exact FP32 CPU copy of one captured/frozen tensor."""
    return value.detach().to(device="cpu", dtype=torch.float32).contiguous()


def padding_additive_bias(
    attention_mask: torch.Tensor,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the real additive attention bias from a 0/1 token attention mask.

    The mask comes from the real tokenized input batch; valid key positions get
    0 and padded key positions get the frozen ``finfo.min`` used by the runner's
    encoder proxy.  Padded query rows are left visible (matching the source
    forward, which masks keys only); the materializer's parity gate fails closed
    if this reconstruction does not reproduce the captured layer output.
    """
    if attention_mask.ndim != 2:
        raise ValueError("token attention mask must be [batch, seq]")
    valid = attention_mask.to(device=device).bool()
    zeros = torch.zeros((), device=device, dtype=dtype)
    masked = torch.full((), torch.finfo(dtype).min, device=device, dtype=dtype)
    return torch.where(valid[:, None, None, :], zeros, masked)


def bert_ffn_weight_roles(layer: Any) -> dict[str, dict[str, torch.Tensor]]:
    """Extract the exact-GELU FFN weights from one BERT/XLM-RoBERTa layer.

    ``intermediate.dense`` is the biased H->4H projection and ``output.dense`` the
    biased 4H->H projection; both are native ``nn.Linear`` weights stored
    ``[out, in]`` — the frozen ``F.linear`` runner ABI — and serialized verbatim.
    """
    return {
        "weights": {
            "in_weight": fp32(layer.intermediate.dense.weight),
            "in_bias": fp32(layer.intermediate.dense.bias),
            "out_weight": fp32(layer.output.dense.weight),
            "out_bias": fp32(layer.output.dense.bias),
        }
    }


def bert_encoder_weight_roles(layer: Any) -> dict[str, dict[str, torch.Tensor]]:
    """Extract the separate-QKV all-bias post-norm encoder-layer weights.

    ``norm_weights``/``norm_biases`` stack the two post-attention/post-FFN
    LayerNorms as ``[2, hidden]`` in the exact order the runner indexes them.
    """
    attention = layer.attention
    self_attention = attention.self
    return {
        "weights": {
            "q_weight": fp32(self_attention.query.weight),
            "q_bias": fp32(self_attention.query.bias),
            "k_weight": fp32(self_attention.key.weight),
            "k_bias": fp32(self_attention.key.bias),
            "v_weight": fp32(self_attention.value.weight),
            "v_bias": fp32(self_attention.value.bias),
            "attn_out": fp32(attention.output.dense.weight),
            "attn_out_bias": fp32(attention.output.dense.bias),
            "norm_weights": torch.stack(
                [
                    fp32(attention.output.LayerNorm.weight),
                    fp32(layer.output.LayerNorm.weight),
                ]
            ),
            "norm_biases": torch.stack(
                [
                    fp32(attention.output.LayerNorm.bias),
                    fp32(layer.output.LayerNorm.bias),
                ]
            ),
            "ff_in": fp32(layer.intermediate.dense.weight),
            "ff_in_bias": fp32(layer.intermediate.dense.bias),
            "ff_out": fp32(layer.output.dense.weight),
            "ff_out_bias": fp32(layer.output.dense.bias),
        }
    }
