# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Model loading and teacher-forced row selection for current B3 L2 panels."""

from __future__ import annotations

import json
from itertools import zip_longest
from pathlib import Path
from typing import Any

import torch


CHECKPOINT_ID = "nferruz/ProtGPT2"
REVISION = "ff981fc96771d6f6d3b6453f94772d3cb6c7b90b"
INPUT_FILE = "swissprot_inputs.jsonl"
REFERENCE_FILE = "swissprot_references.jsonl"
MAXIMUM_FULL_TOKENS = 512
EXPECTED_PARAMETER_COUNT = 774_030_080
EXPECTED_CONFIG = {
    "model_type": "gpt2",
    "architectures": ["GPT2LMHeadModel"],
    "n_layer": 36,
    "n_embd": 1280,
    "n_head": 20,
    "activation_function": "gelu_new",
    "layer_norm_epsilon": 1e-5,
    "n_positions": 1024,
}
# GPT2 sets the MLP inner width to 4 * n_embd when n_inner is unset.
HIDDEN_SIZE = 1280
INTERMEDIATE_SIZE = 5120


def load_tokenizer(snapshot: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, use_fast=True, trust_remote_code=False
    )
    if len(tokenizer) != 50_257 or tokenizer.eos_token_id != 0:
        raise ValueError("ProtGPT2 tokenizer identity differs from the frozen contract")
    return tokenizer


def load_model(
    snapshot: Path, *, device: str = "cuda", dtype: "torch.dtype" = torch.float32
):
    """Load the pinned ProtGPT2 model for FP32 panel capture."""
    from transformers import AutoModelForCausalLM

    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    for key, expected in EXPECTED_CONFIG.items():
        if config.get(key) != expected:
            raise ValueError(
                f"frozen ProtGPT2 config mismatch for {key}: {config.get(key)!r}"
            )
    model_path = snapshot / "pytorch_model.bin"
    if not model_path.is_file() or model_path.stat().st_size == 0:
        raise ValueError("ProtGPT2 checkpoint is missing or empty")
    model = (
        AutoModelForCausalLM.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            dtype=dtype,
        )
        .eval()
        .to(device)
    )
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != EXPECTED_PARAMETER_COUNT:
        raise ValueError(f"ProtGPT2 parameter count differs: {count}")
    if len(model.transformer.h) != EXPECTED_CONFIG["n_layer"]:
        raise ValueError("ProtGPT2 decoder-layer count differs")
    return model


def select_teacher_forced_capture_row(input_root: Path, tokenizer: Any) -> list[int]:
    """Token ids (prefix plus continuation) of the row for the requested panel purpose."""
    input_path = input_root / INPUT_FILE
    reference_path = input_root / REFERENCE_FILE

    from kacobench.inputs.l2.materialized_l2 import materialization_row_offset

    legal_row_offset = materialization_row_offset()
    legal_row_count = 0
    with (
        input_path.open("r", encoding="utf-8") as input_handle,
        reference_path.open("r", encoding="utf-8") as reference_handle,
    ):
        for input_line, reference_line in zip_longest(input_handle, reference_handle):
            if input_line is None or reference_line is None:
                raise ValueError("Swiss-Prot input/reference leaf cardinality mismatch")
            left = json.loads(input_line)
            right = json.loads(reference_line)
            if set(left) != {"row_id", "prefix"}:
                raise ValueError("unexpected Swiss-Prot input schema")
            if set(right) != {"row_id", "continuation"}:
                raise ValueError("unexpected Swiss-Prot reference schema")
            if left["row_id"] != right["row_id"]:
                raise ValueError(
                    "Swiss-Prot input/reference row identifiers are misaligned"
                )
            prefix = left["prefix"]
            continuation = right["continuation"]
            if not isinstance(prefix, str) or not prefix:
                raise ValueError("Swiss-Prot prefix is empty or not a string")
            if not isinstance(continuation, str) or not continuation:
                raise ValueError("Swiss-Prot continuation is empty or not a string")

            prefix_ids = [
                int(value)
                for value in tokenizer(prefix, add_special_tokens=False).input_ids
            ]
            full_ids = [
                int(value)
                for value in tokenizer(
                    prefix + continuation, add_special_tokens=False
                ).input_ids
            ]
            if not prefix_ids or full_ids[: len(prefix_ids)] != prefix_ids:
                raise ValueError(
                    "Swiss-Prot tokenizer continuation boundary parity failed"
                )
            if len(prefix_ids) >= len(full_ids):
                raise ValueError("Swiss-Prot continuation produced no scored tokens")
            if len(full_ids) > MAXIMUM_FULL_TOKENS:
                continue
            if legal_row_count < legal_row_offset:
                legal_row_count += 1
                continue
            return full_ids
    raise ValueError("Swiss-Prot workload contains no legal teacher-forced row")
