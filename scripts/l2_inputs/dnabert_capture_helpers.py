# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""DNABERT row selection and attention weights for current L2 materialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


INPUT_FILE = "test_scoring_inputs.jsonl"


def dna_to_kmers(sequence: str, *, k: int = 3) -> str:
    normalized = "".join(sequence.split()).upper()
    if len(normalized) != 500 or set(normalized) - set("ACGT"):
        raise ValueError("frozen enhancer input must be exactly 500 A/C/G/T bases")
    return " ".join(
        normalized[index : index + k] for index in range(len(normalized) - k + 1)
    )


def select_observations(
    input_root: Path, tokenizer: Any, *, count: int = 3
) -> list[list[int]]:
    """Token ids of the first ``count`` scoring rows."""
    path = input_root / INPUT_FILE
    observations = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if set(row) != {"row_id", "sequence"}:
                raise ValueError("unexpected enhancer input-only schema")
            encoded = tokenizer(
                dna_to_kmers(str(row["sequence"])),
                add_special_tokens=True,
            ).input_ids
            if len(encoded) != 500:
                raise ValueError("DNABERT 3-mer token geometry differs")
            observations.append([int(value) for value in encoded])
            if len(observations) == count:
                return observations
    raise ValueError("DNABERT scoring input leaf is too short")


def _fp32(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize the exact FP32 B1 phase value on CPU."""
    return tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()


def attention_weights(
    model: Any, layer_index: int
) -> dict[str, dict[str, torch.Tensor]]:
    layer = model.bert.encoder.layer[layer_index]
    attention = layer.attention
    return {
        "weights": {
            "q_weight": _fp32(attention.self.query.weight),
            "q_bias": _fp32(attention.self.query.bias),
            "k_weight": _fp32(attention.self.key.weight),
            "k_bias": _fp32(attention.self.key.bias),
            "v_weight": _fp32(attention.self.value.weight),
            "v_bias": _fp32(attention.self.value.bias),
            "out_weight": _fp32(attention.output.dense.weight),
            "out_bias": _fp32(attention.output.dense.bias),
        }
    }
