# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Pinned geometry, runtime loading and block helpers for current E1 L2 capture."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any


CHECKPOINT_ID = "ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M-rollout"
REVISION = "53cce4de1e1500dbce42283eae6242e73f60f8a1"

ENCODER_BLOCKS = 25
DECODER_BLOCKS = 5
HIDDEN_SIZE = 2560
HEADS = 16
FFN_WIDTH = 10240
STEPS = 4
NORM_EPS = 1e-5
WORKLOAD = "E1 four-step autoregressive rollout on real MERRA-2 initialization"


def load_formal_runtime(formal_runtime_file: Path) -> Any:
    """Load the accepted frozen Prithvi-WxC formal-runtime module by file path."""
    if not formal_runtime_file.is_file():
        raise ValueError("frozen Prithvi-WxC formal runtime file is absent or unsafe")
    runtime_repo = formal_runtime_file.resolve().parents[2]
    kacobench = importlib.import_module("kacobench")
    runtime_package = str(runtime_repo / "kacobench")
    if runtime_package not in kacobench.__path__:
        kacobench.__path__.insert(0, runtime_package)
    spec = importlib.util.spec_from_file_location(
        "kaco_frozen_prithvi_wxc_formal", formal_runtime_file
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load frozen Prithvi-WxC formal runtime")
    formal = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = formal
    spec.loader.exec_module(formal)
    return formal


def build_rollout_model(
    formal: Any,
    *,
    checkpoint: Path,
    config: Path,
    data_root: Path,
    meta: dict[str, Any],
    meta_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Strict-load the real Prithvi-WxC rollout module through the formal runtime."""
    from kacobench import asset_paths

    snapshot = Path(
        f"models--{CHECKPOINT_ID.replace('/', '--')}", "snapshots", REVISION
    )
    weight = snapshot / meta["model_recipe"]["checkpoint_file"]
    root = asset_paths.pin_checkpoint_cache(checkpoint, weight)
    if (root / snapshot / "config.yaml").resolve() != Path(config).resolve():
        raise ValueError(f"{config} is not the snapshot config beside {checkpoint}")
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    case_input = formal.build_frozen_weather_case_input(meta, meta_dir, device=device)
    return case_input


def read_rollout_rows(inputs: Path) -> list[dict[str, Any]]:
    """Read the input-only initialization panel without opening references."""
    import json

    rows = [
        json.loads(line)
        for line in inputs.read_text(encoding="utf-8").splitlines()
        if line
    ]
    expected = {"history_times", "initialization_time", "sample_id"}
    if any(set(row) != expected for row in rows):
        raise ValueError("E1 materializer accepts only the input-only panel schema")
    return rows


# --------------------------------------------------------------------------- #
# Block-structure validation and window reshape                                #
# --------------------------------------------------------------------------- #
def transformer_stacks(model: Any) -> tuple[Any, Any]:
    encoder = model.encoder.lgl_block.transformers
    decoder = model.decoder.lgl_block.transformers
    if len(encoder) != ENCODER_BLOCKS or len(decoder) != DECODER_BLOCKS:
        raise RuntimeError("Prithvi-WxC transformer stack sizes differ")
    return encoder, decoder


def block_parts(block: Any) -> dict[str, Any]:
    """Return the norm/attention/mlp submodules of one prenorm transformer block."""
    import torch

    attention_norm = block.attention[0]
    attention = block.attention[1]
    ffn_norm = block.ff[0]
    mlp = block.ff[1]
    if (
        tuple(attention.qkv_layer.weight.shape) != (3 * HIDDEN_SIZE, HIDDEN_SIZE)
        or attention.qkv_layer.bias is not None
        or tuple(attention.w_layer.weight.shape) != (HIDDEN_SIZE, HIDDEN_SIZE)
        or attention.w_layer.bias is not None
        or tuple(mlp.net[0].weight.shape) != (FFN_WIDTH, HIDDEN_SIZE)
        or mlp.net[0].bias is None
        or tuple(mlp.net[3].weight.shape) != (HIDDEN_SIZE, FFN_WIDTH)
        or mlp.net[3].bias is None
        or not isinstance(mlp.net[1], torch.nn.GELU)
    ):
        raise RuntimeError("Prithvi-WxC transformer block contract differs")
    return {
        "attention_norm": attention_norm,
        "attention": attention,
        "ffn_norm": ffn_norm,
        "mlp": mlp,
    }


def reshape_attention_window(tensor: Any) -> Any:
    """Collapse all leading dims so attention runs over the second-to-last axis.

    A Prithvi-WxC transformer block attends over the last-but-one axis of its
    input (the local mask-unit token axis, or the transposed global axis for
    global blocks -- the LGL wrapper performs the transpose OUTSIDE the block).
    Collapsing the leading dims into a single window batch yields the runner's
    ``[windows, seq, hidden]`` layout.  Correctness is guaranteed downstream by
    the numerical parity gate, which fails closed if this assumption is wrong.
    """
    if tensor.dim() < 2:
        raise RuntimeError("Prithvi-WxC attention input must be at least 2-D")
    seq = int(tensor.shape[-2])
    hidden = int(tensor.shape[-1])
    if hidden != HIDDEN_SIZE:
        raise RuntimeError(f"Prithvi-WxC hidden width differs: {hidden}")
    return tensor.reshape(-1, seq, hidden).contiguous()
