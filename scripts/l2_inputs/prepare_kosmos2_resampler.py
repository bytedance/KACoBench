#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare the Kosmos-2 latent-resampler L2 input."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.evaluation.l3 import kosmos2_caption_formal as formal
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output
from kacobench.inputs.l2.materialized_l2 import build_phase_precision_context
from scripts.l2_inputs.capture_manifest import write_package
from scripts.l2_inputs.capture_utils import run_capture_cli


PACKAGE_ID = (
    "kosmos2_latent_query_cross_attention_resampler_fixed_latents_fp32_v1_panel_v1"
)
SOURCE_ID = "M1-2:Kosmos-2:latent_query_cross_attention_resampler:causal_runtime"
CASE_ID = "latent_query_cross_attention_resampler"
INPUT_ID = "fixed_latents"
OPERATION = CASE_ID


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    delta = left - right
    rel = float(
        (
            torch.linalg.vector_norm(delta)
            / torch.linalg.vector_norm(right).clamp_min(1e-30)
        ).cpu()
    )
    max_abs = float(delta.abs().max().cpu())
    cosine = float(F.cosine_similarity(left, right, dim=0).cpu())
    return {
        "relative_l2": rel,
        "max_abs": max_abs,
        "cosine": cosine,
        "pass": bool(rel <= 5e-6 and max_abs <= 1e-4),
    }


def materialize(
    *, meta: Path, data_root: Path, checkpoint_cache: Path, asset_root: Path
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Kosmos-2 resampler materialization requires CUDA")
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    case_meta = json.loads(meta.read_text(encoding="utf-8"))
    helper = formal.load_kosmos2_caption_helper(
        case_meta["model_recipe"], allow_download=False
    )
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    examples = formal.load_kosmos2_caption_examples(
        case_meta, max_examples=2, allow_download=False
    )
    _row_selection_index, example = select_materialization_item(examples[formal.TASK])
    case_input = formal.build_kosmos2_caption_case_input(
        case_meta,
        meta.parent,
        device="cuda",
        allow_download=False,
    )
    tensors = formal.prepare_kosmos2_caption_tensors(
        example,
        helper,
        case_input,
        device="cuda",
    )
    projection = case_input["module"].image_to_text_projection
    captured: dict[str, torch.Tensor] = {}

    def dense_post(_module, _args, output):
        captured["vision_tokens"] = output.detach().cpu().contiguous()

    def projection_post(_module, _args, output):
        branch = output[0] if isinstance(output, (tuple, list)) else output
        captured["official_output"] = branch.detach().cpu().contiguous()

    dense_handle = projection.dense.register_forward_hook(dense_post)
    projection_handle = projection.register_forward_hook(projection_post)
    original_sdpa = F.scaled_dot_product_attention
    visibility: list[dict[str, Any]] = []

    def traced_sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *extra,
        **kwargs,
    ):
        output = original_sdpa(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            *extra,
            **kwargs,
        )
        if query.shape[-2] == 64 and key.shape[-2] == 321:
            visibility.append(
                {
                    "query_shape": list(query.shape),
                    "key_shape": list(key.shape),
                    "attn_mask_present": attn_mask is not None,
                    "is_causal": bool(is_causal),
                }
            )
        return output

    current = dict(case_input)
    current.update(tensors)
    F.scaled_dot_product_attention = traced_sdpa
    try:
        with torch.inference_mode():
            formal.kosmos2_caption_baseline(current)
    finally:
        F.scaled_dot_product_attention = original_sdpa
        dense_handle.remove()
        projection_handle.remove()
    if set(captured) != {"vision_tokens", "official_output"}:
        raise RuntimeError(f"Kosmos-2 resampler hook capture differs: {set(captured)}")
    if visibility != [
        {
            "query_shape": [1, 32, 64, 64],
            "key_shape": [1, 32, 321, 64],
            "attn_mask_present": False,
            "is_causal": True,
        }
    ]:
        raise RuntimeError(f"Kosmos-2 resampler visibility differs: {visibility}")

    attention = projection.x_attn
    weights = {
        "q_weight": attention.q_proj.weight.detach().cpu().contiguous(),
        "q_bias": attention.q_proj.bias.detach().cpu().contiguous(),
        "k_weight": attention.k_proj.weight.detach().cpu().contiguous(),
        "k_bias": attention.k_proj.bias.detach().cpu().contiguous(),
        "v_weight": attention.v_proj.weight.detach().cpu().contiguous(),
        "v_bias": attention.v_proj.bias.detach().cpu().contiguous(),
        "out_weight": attention.out_proj.weight.detach().cpu().contiguous(),
        "out_bias": attention.out_proj.bias.detach().cpu().contiguous(),
        "latent_queries": projection.latent_query.detach()
        .cpu()
        .unsqueeze(0)
        .contiguous(),
    }
    activations = {"vision_tokens": captured["vision_tokens"]}
    case_input_l2 = {
        "vision_tokens": activations["vision_tokens"],
        "latent_queries": weights["latent_queries"],
        **{name: value for name, value in weights.items() if name != "latent_queries"},
        "heads": int(attention.num_heads),
        "visibility_policy": "causal_no_mask",
        "operation": OPERATION,
    }
    predicted = pairwise_output({"operation": OPERATION}, case_input_l2, torch.float32)
    parity = _similarity(predicted, captured["official_output"])
    if not parity["pass"]:
        raise RuntimeError(
            f"Kosmos-2 causal resampler official parity failed: {parity}"
        )

    precision = build_phase_precision_context(
        {"weights": weights, "activations": activations},
        slot="M1-2",
        checkpoint=formal.MODEL_ID,
        revision=formal.MODEL_REVISION,
        workload="COCO 2017 captioning deterministic generation",
        phase="multimodal_generate",
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    precision["activation_directions"] = {
        "boundary_inputs": {"tensor_dtypes": {"vision_tokens": "float32"}}
    }
    from kacobench.inputs.l2.materialized_l2 import selected_depth_roles

    role = selected_depth_roles(1)[0]
    write_package(
        asset_root / PACKAGE_ID,
        package_id=PACKAGE_ID,
        source_id=SOURCE_ID,
        family="pairwise_interaction",
        case_id=CASE_ID,
        input_id=INPUT_ID,
        operation=OPERATION,
        semantic_scalars={
            "heads": 32,
            "visibility_policy": "causal_no_mask",
            "operation": OPERATION,
        },
        weights={role: weights},
        activations={role: activations},
        precision_contexts={role: precision},
    )


def main() -> int:
    return run_capture_cli(
        materialize,
        meta=None,
        data_root=None,
        checkpoint_cache=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
