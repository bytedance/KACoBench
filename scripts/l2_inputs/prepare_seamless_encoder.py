#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare SeamlessM4T speech-encoder and attention-adapter L2 inputs.

The final L3 SeamlessM4T loader, workload builder, input preparation and
baseline own the model execution.  This script attaches hooks to exactly one
``seamless_s2st_baseline`` call, checks the frozen L2 equations against the
official outputs, and serializes only the captured L2 boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    select_materialization_item,
    selected_depth_roles,
    selected_eligible_ranks,
)
from kacobench.evaluation.l3.seamless_s2st_formal import (  # noqa: E402
    build_seamless_s2st_case_input,
    load_seamless_s2st_examples,
    load_seamless_s2st_helper,
    prepare_seamless_s2st_tensors,
    seamless_s2st_baseline,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_clone as _cpu,
    dtype_name as _dtype,
    run_capture_cli,
)
from scripts.l2_inputs.seamless_capture_helpers import (  # noqa: E402
    CHECKPOINT_ID,
    PHASE,
    REVISION,
    SLOT,
    WORKLOAD,
    parity_metrics as _metrics,
    validate_source as _validate_source,
)

ENCODER_INDICES = tuple(selected_eligible_ranks(24))
ENCODER_ROLES = selected_depth_roles(24)
ADAPTER_ROLES = selected_depth_roles(1)

ENCODER_PACKAGE_ID = (
    "seamless_a3_ffn_attention_conv_ffn_block_speech_sequence_fp32_v1_panel_v1"
)
ADAPTER_PACKAGE_ID = (
    "seamless_a3_strided_attention_adapter_subsampled_sequence_fp32_v1_panel_v1"
)
ENCODER_SOURCE_ID = (
    f"{SLOT}:seamless-m4t-v2-large:ffn_attention_conv_ffn_block:speech_sequence"
)
ADAPTER_SOURCE_ID = (
    f"{SLOT}:seamless-m4t-v2-large:strided_attention_adapter:subsampled_sequence"
)


def _capture_final_l3(
    *,
    meta: Mapping[str, Any],
    repo_root: Path,
    device: str,
) -> tuple[Any, dict[str, list[dict[str, Any]]]]:
    helper = load_seamless_s2st_helper(
        meta["model_recipe"], allow_download=False, load_asr=False
    )
    examples = load_seamless_s2st_examples(meta, max_examples=2, allow_download=False)
    _row_index, example = select_materialization_item(next(iter(examples.values())))
    case_input = build_seamless_s2st_case_input(
        meta,
        repo_root,
        device=device,
        allow_download=False,
    )
    case_input.update(
        prepare_seamless_s2st_tensors(
            example,
            helper,
            case_input,
            device=device,
        )
    )
    model = case_input["module"]
    modules = dict(model.named_modules())
    paths = [
        *(f"speech_encoder.encoder.layers.{index}" for index in ENCODER_INDICES),
        "speech_encoder.adapter.layers.0",
    ]
    captures: dict[str, list[dict[str, Any]]] = {path: [] for path in paths}
    handles = []
    for path in paths:
        if path not in modules:
            raise RuntimeError(f"A3 selected module path missing: {path}")

        def pre_hook(_module, positional, kwargs, *, module_path=path):
            captures[module_path].append(
                {
                    "args": [
                        _cpu(value) if torch.is_tensor(value) else value
                        for value in positional
                    ],
                    "kwargs": {
                        key: _cpu(value) if torch.is_tensor(value) else value
                        for key, value in kwargs.items()
                    },
                }
            )

        def post_hook(_module, _positional, _kwargs, output, *, module_path=path):
            hidden = output[0] if isinstance(output, tuple) else output
            captures[module_path][-1]["official_output"] = _cpu(hidden)

        handles.extend(
            (
                modules[path].register_forward_pre_hook(pre_hook, with_kwargs=True),
                modules[path].register_forward_hook(post_hook, with_kwargs=True),
            )
        )
    entered_autocast = bool(torch.is_autocast_enabled("cuda"))
    try:
        with torch.inference_mode():
            seamless_s2st_baseline(case_input)
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("A3 final L3 execution unexpectedly used ambient autocast")
    for path, rows in captures.items():
        if len(rows) != 2 or any("official_output" not in row for row in rows):
            raise RuntimeError(
                f"A3 {path} expected two complete calls, got {len(rows)}"
            )
        if not torch.equal(rows[0]["args"][0], rows[1]["args"][0]):
            raise RuntimeError(
                f"A3 repeated {path} calls do not share the same real input"
            )
        if not torch.equal(rows[0]["official_output"], rows[1]["official_output"]):
            raise RuntimeError(f"A3 repeated {path} calls are not deterministic")
    parameter_dtypes = sorted({_dtype(value) for value in model.parameters()})
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(f"A3 parameter precision changed: {parameter_dtypes}")
    return model, captures


def _encoder_weights(module: Any) -> dict[str, torch.Tensor]:
    return {
        "norm_weights": _cpu(
            torch.stack(
                [
                    module.ffn1_layer_norm.weight,
                    module.self_attn_layer_norm.weight,
                    module.conv_module.layer_norm.weight,
                    module.ffn2_layer_norm.weight,
                    module.final_layer_norm.weight,
                ]
            )
        ),
        "norm_biases": _cpu(
            torch.stack(
                [
                    module.ffn1_layer_norm.bias,
                    module.self_attn_layer_norm.bias,
                    module.conv_module.layer_norm.bias,
                    module.ffn2_layer_norm.bias,
                    module.final_layer_norm.bias,
                ]
            )
        ),
        "ff1_in": _cpu(module.ffn1.intermediate_dense.weight),
        "ff1_in_bias": _cpu(module.ffn1.intermediate_dense.bias),
        "ff1_out": _cpu(module.ffn1.output_dense.weight),
        "ff1_out_bias": _cpu(module.ffn1.output_dense.bias),
        "qkv_weight": _cpu(
            torch.cat(
                [
                    module.self_attn.linear_q.weight,
                    module.self_attn.linear_k.weight,
                    module.self_attn.linear_v.weight,
                ]
            )
        ),
        "qkv_bias": _cpu(
            torch.cat(
                [
                    module.self_attn.linear_q.bias,
                    module.self_attn.linear_k.bias,
                    module.self_attn.linear_v.bias,
                ]
            )
        ),
        "attn_out": _cpu(module.self_attn.linear_out.weight),
        "attn_out_bias": _cpu(module.self_attn.linear_out.bias),
        "conv_in": _cpu(module.conv_module.pointwise_conv1.weight.squeeze(-1)),
        "depthwise_weight": _cpu(module.conv_module.depthwise_conv.weight),
        "conv_out": _cpu(module.conv_module.pointwise_conv2.weight.squeeze(-1)),
        "conv_norm_weight": _cpu(module.conv_module.depthwise_layer_norm.weight),
        "conv_norm_bias": _cpu(module.conv_module.depthwise_layer_norm.bias),
        "ff2_in": _cpu(module.ffn2.intermediate_dense.weight),
        "ff2_in_bias": _cpu(module.ffn2.intermediate_dense.bias),
        "ff2_out": _cpu(module.ffn2.output_dense.weight),
        "ff2_out_bias": _cpu(module.ffn2.output_dense.bias),
        "relative_key": _cpu(module.self_attn.distance_embedding.weight),
    }


def _adapter_weights(module: Any) -> dict[str, torch.Tensor]:
    return {
        "residual_conv": _cpu(module.residual_conv.weight),
        "residual_conv_bias": _cpu(module.residual_conv.bias),
        "attention_conv": _cpu(module.self_attn_conv.weight),
        "attention_conv_bias": _cpu(module.self_attn_conv.bias),
        "qkv_weight": _cpu(
            torch.cat(
                [
                    module.self_attn.linear_q.weight,
                    module.self_attn.linear_k.weight,
                    module.self_attn.linear_v.weight,
                ]
            )
        ),
        "qkv_bias": _cpu(
            torch.cat(
                [
                    module.self_attn.linear_q.bias,
                    module.self_attn.linear_k.bias,
                    module.self_attn.linear_v.bias,
                ]
            )
        ),
        "attn_out": _cpu(module.self_attn.linear_out.weight),
        "attn_out_bias": _cpu(module.self_attn.linear_out.bias),
        "ff_in": _cpu(module.ffn.intermediate_dense.weight),
        "ff_in_bias": _cpu(module.ffn.intermediate_dense.bias),
        "ff_out": _cpu(module.ffn.output_dense.weight),
        "ff_out_bias": _cpu(module.ffn.output_dense.bias),
        "norm_weights": _cpu(
            torch.stack(
                [
                    module.residual_layer_norm.weight,
                    module.self_attn_layer_norm.weight,
                    module.ffn_layer_norm.weight,
                ]
            )
        ),
        "norm_biases": _cpu(
            torch.stack(
                [
                    module.residual_layer_norm.bias,
                    module.self_attn_layer_norm.bias,
                    module.ffn_layer_norm.bias,
                ]
            )
        ),
    }


def _precision(
    weights: Mapping[str, torch.Tensor], activations: Mapping[str, torch.Tensor]
) -> dict[str, Any]:
    result = build_phase_precision_context(
        {"weights": weights, "activations": activations},
        slot=SLOT,
        checkpoint=CHECKPOINT_ID,
        revision=REVISION,
        workload=WORKLOAD,
        phase=PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    result["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                key: _dtype(value) for key, value in sorted(activations.items())
            },
        },
    }
    return result


def _encoder_package(
    *, asset_root: Path, model: Any, captures: Mapping[str, list[dict[str, Any]]]
) -> None:
    layers = model.speech_encoder.encoder.layers
    if len(layers) != 24 or selected_eligible_ranks(len(layers)) != list(
        ENCODER_INDICES
    ):
        raise RuntimeError("A3 Conformer eligible list or depth selection changed")
    weights_by_depth = {}
    activations_by_depth = {}
    precision_contexts = {}
    for role, index in zip(ENCODER_ROLES, ENCODER_INDICES, strict=True):
        path = f"speech_encoder.encoder.layers.{index}"
        module = layers[index]
        capture = captures[path][0]
        weights = _encoder_weights(module)
        activations = {
            "x": capture["args"][0],
            "padding_mask": capture["kwargs"]["conv_attention_mask"].bool(),
        }
        scalars = {
            "relative_left": int(module.self_attn.left_max_position_embeddings),
            "relative_right": int(module.self_attn.right_max_position_embeddings),
            "heads": int(module.self_attn.num_heads),
            "norm_eps": float(module.ffn1_layer_norm.eps),
            "operation": "ffn_attention_conv_ffn_block",
        }
        l2_input = {**weights, **activations, **scalars}
        with torch.inference_mode():
            predicted = structural_output(
                {"operation": "ffn_attention_conv_ffn_block"},
                {
                    key: value.cuda() if torch.is_tensor(value) else value
                    for key, value in l2_input.items()
                },
                torch.float32,
            )
        metrics = _metrics(predicted, capture["official_output"].cuda())
        if not metrics["pass"]:
            raise RuntimeError(
                f"A3 Conformer source parity failed at {path}: {metrics}"
            )
        weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        precision_contexts[role] = _precision(weights, activations)
    write_package(
        asset_root / ENCODER_PACKAGE_ID,
        package_id=ENCODER_PACKAGE_ID,
        source_id=ENCODER_SOURCE_ID,
        family="composite_blocks",
        case_id="ffn_attention_conv_ffn_block",
        input_id="speech_sequence",
        operation="ffn_attention_conv_ffn_block",
        semantic_scalars={
            "relative_left": 64,
            "relative_right": 8,
            "heads": 16,
            "norm_eps": 1e-5,
            "operation": "ffn_attention_conv_ffn_block",
        },
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def _adapter_package(
    *, asset_root: Path, model: Any, captures: Mapping[str, list[dict[str, Any]]]
) -> None:
    path = "speech_encoder.adapter.layers.0"
    if len(model.speech_encoder.adapter.layers) != 1:
        raise RuntimeError("A3 adapter eligible list changed")
    module = model.speech_encoder.adapter.layers[0]
    capture = captures[path][0]
    weights = _adapter_weights(module)
    activations = {"x": capture["args"][0], "padding_mask": capture["args"][1].bool()}
    scalars = {
        "heads": int(module.self_attn.num_heads),
        "kernel_size": int(module.residual_conv.kernel_size[0]),
        "stride": int(module.residual_conv.stride[0]),
        "norm_eps": float(module.residual_layer_norm.eps),
        "operation": "strided_attention_adapter",
    }
    l2_input = {**weights, **activations, **scalars}
    with torch.inference_mode():
        predicted = structural_output(
            {"operation": "strided_attention_adapter"},
            {
                key: value.cuda() if torch.is_tensor(value) else value
                for key, value in l2_input.items()
            },
            torch.float32,
        )
    official = capture["official_output"].cuda()
    hidden_metrics = _metrics(predicted[..., :-1], official)
    input_mask = activations["padding_mask"].cuda()
    pad = scalars["stride"] // 2
    output_lengths = (
        torch.div(
            input_mask.sum(-1) + 2 * pad - (scalars["kernel_size"] - 1) - 1,
            scalars["stride"],
            rounding_mode="floor",
        )
        + 1
    )
    expected_mask = torch.arange(official.shape[1], device=official.device).unsqueeze(
        0
    ) < output_lengths.unsqueeze(1)
    mask_match = bool(torch.equal(predicted[..., -1].bool(), expected_mask))
    if not hidden_metrics["pass"] or not mask_match:
        raise RuntimeError(
            f"A3 adapter source parity failed: hidden={hidden_metrics}, mask={mask_match}"
        )
    role = ADAPTER_ROLES[0]
    write_package(
        asset_root / ADAPTER_PACKAGE_ID,
        package_id=ADAPTER_PACKAGE_ID,
        source_id=ADAPTER_SOURCE_ID,
        family="composite_blocks",
        case_id="strided_attention_adapter",
        input_id="subsampled_sequence",
        operation="strided_attention_adapter",
        semantic_scalars=scalars,
        weights={role: weights},
        activations={role: activations},
        precision_contexts={role: _precision(weights, activations)},
    )


def materialize(
    *,
    meta_path: Path,
    repo_root: Path,
    asset_root: Path,
    device: str,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("A3 L2 panel capture requires CUDA")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    _validate_source(meta)
    model, captures = _capture_final_l3(
        meta=meta,
        repo_root=repo_root,
        device=device,
    )
    _encoder_package(asset_root=asset_root, model=model, captures=captures)
    _adapter_package(asset_root=asset_root, model=model, captures=captures)


def capture(*, meta: Path, repo_root: Path, asset_root: Path, checkpoint_dir: Path):
    from kacobench import asset_paths

    asset_paths.pin_hf_snapshot(checkpoint_dir, CHECKPOINT_ID, REVISION)
    materialize(
        meta_path=meta, repo_root=repo_root, asset_root=asset_root, device="cuda"
    )


def main() -> int:
    return run_capture_cli(
        capture, meta=None, repo_root=None, asset_root=None, checkpoint_dir=None
    )


if __name__ == "__main__":
    raise SystemExit(main())
