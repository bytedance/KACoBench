#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare SeamlessM4T cross-attention, duration and convolution L2 inputs."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    select_materialization_item,
    selected_depth_roles,
    selected_eligible_ranks,
)
from kacobench.evaluation.l2.oracles.conv import _convolution_output  # noqa: E402
from kacobench.evaluation.l2.oracles.cross_attention_decoder import (  # noqa: E402
    _cross_attention_decoder_block_delta,
)
from kacobench.evaluation.l3.seamless_s2st_formal import (  # noqa: E402
    build_seamless_s2st_case_input,
    load_seamless_s2st_examples,
    load_seamless_s2st_helper,
    prepare_seamless_s2st_tensors,
    seamless_s2st_baseline,
)


LAYERS = tuple(selected_eligible_ranks(24))
DEPTH_ROLES = selected_depth_roles(24)
CONV_ROLES = selected_depth_roles(2)
DECODE_CALL_INDEX = 1

SPECS = {
    "cross_decoder": {
        "family": "composite_blocks",
        "case_id": "cross_attention_decoder_layer",
        "input_id": "batched_decode",
        "operation": "cross_attention_decoder_block_delta",
    },
    "duration_vocoder": {
        "family": "composite_blocks",
        "case_id": "duration_sequence_expansion",
        "input_id": "length_cropped_after_expansion",
        "operation": "duration_sequence_expansion",
    },
    "duration_t2u": {
        "family": "composite_blocks",
        "case_id": "duration_sequence_expansion",
        "input_id": "masked_zero_duration",
        "operation": "duration_sequence_expansion",
    },
    "cross_module": {
        "family": "pairwise_interaction",
        "case_id": "prenorm_projected_cross_attention",
        "input_id": "encoder_decoder_branch",
        "operation": "prenorm_projected_cross_attention",
    },
    "conv_glu": {
        "family": "regular_neighborhood_mixing",
        "case_id": "strided_conv_glu_branch",
        "input_id": "gated_conv_path",
        "operation": "strided_glu_conv1d",
    },
}
for _name, _spec in SPECS.items():
    _spec["package_id"] = (
        f"seamless_a3_{_spec['case_id']}_{_spec['input_id']}_fp32_v1_panel_v1"
    )
    _spec["source_id"] = (
        f"{SLOT}:seamless-m4t-v2-large:{_spec['case_id']}:{_spec['input_id']}"
    )


def _cross_weights(layer: Any, *, include_ffn: bool) -> dict[str, torch.Tensor]:
    attention = layer.cross_attention
    result = {
        "cross_norm_weight": _cpu(layer.cross_attention_layer_norm.weight),
        "cross_norm_bias": _cpu(layer.cross_attention_layer_norm.bias),
        "q_weight": _cpu(attention.q_proj.weight),
        "q_bias": _cpu(attention.q_proj.bias),
        "k_weight": _cpu(attention.k_proj.weight),
        "k_bias": _cpu(attention.k_proj.bias),
        "v_weight": _cpu(attention.v_proj.weight),
        "v_bias": _cpu(attention.v_proj.bias),
        "o_weight": _cpu(attention.out_proj.weight),
        "o_bias": _cpu(attention.out_proj.bias),
    }
    if include_ffn:
        result.update(
            {
                "ff_norm_weight": _cpu(layer.ffn_layer_norm.weight),
                "ff_norm_bias": _cpu(layer.ffn_layer_norm.bias),
                "ff_in_weight": _cpu(layer.ffn.fc1.weight),
                "ff_in_bias": _cpu(layer.ffn.fc1.bias),
                "ff_out_weight": _cpu(layer.ffn.fc2.weight),
                "ff_out_bias": _cpu(layer.ffn.fc2.bias),
            }
        )
    return result


def _duration_weights(module: Any) -> dict[str, torch.Tensor]:
    return {
        "duration_conv1_weight": _cpu(module.conv1.weight),
        "duration_conv1_bias": _cpu(module.conv1.bias),
        "duration_norm1_weight": _cpu(module.ln1.weight),
        "duration_norm1_bias": _cpu(module.ln1.bias),
        "duration_conv2_weight": _cpu(module.conv2.weight),
        "duration_conv2_bias": _cpu(module.conv2.bias),
        "duration_norm2_weight": _cpu(module.ln2.weight),
        "duration_norm2_bias": _cpu(module.ln2.bias),
        "duration_weight": _cpu(module.proj.weight),
        "duration_bias": _cpu(module.proj.bias),
    }


def _precision(
    weights: Mapping[str, torch.Tensor],
    activations: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"weights": weights, "activations": activations}
    if states:
        payload["states"] = states
    result = build_phase_precision_context(
        payload,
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


def _cache_snapshot(
    attention: Any, past_key_values: Any
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if past_key_values is None or not hasattr(past_key_values, "cross_attention_cache"):
        return None
    cache = past_key_values.cross_attention_cache
    layer = cache.layers[int(attention.layer_idx)]
    keys = getattr(layer, "keys", None)
    values = getattr(layer, "values", None)
    if keys is None or values is None:
        return None
    return _cpu(keys), _cpu(values)


def _capture_final_l3(*, meta: Mapping[str, Any], repo_root: Path, device: str):
    helper = load_seamless_s2st_helper(
        meta["model_recipe"], allow_download=False, load_asr=False
    )
    examples = load_seamless_s2st_examples(meta, max_examples=2, allow_download=False)
    candidates = [example for rows in examples.values() for example in rows]
    _row_index, example = select_materialization_item(candidates)
    case_input = build_seamless_s2st_case_input(
        meta,
        repo_root,
        device=device,
        allow_download=False,
    )
    case_input.update(
        prepare_seamless_s2st_tensors(example, helper, case_input, device=device)
    )
    model = case_input["module"]
    modules = dict(model.named_modules())
    cross: dict[int, list[dict[str, Any]]] = {index: [] for index in LAYERS}
    conv: dict[str, list[dict[str, Any]]] = {
        "speech_encoder.adapter.layers.0.residual_conv": [],
        "speech_encoder.adapter.layers.0.self_attn_conv": [],
    }
    duration: dict[str, list[dict[str, Any]]] = {
        "t2u_model.model.decoder.duration_predictor": [],
        "vocoder.dur_predictor": [],
    }
    vocoder_inputs: list[torch.Tensor] = []
    handles = []

    for index in LAYERS:
        layer_path = f"text_decoder.layers.{index}"
        norm_path = f"{layer_path}.cross_attention_layer_norm"
        attention_path = f"{layer_path}.cross_attention"
        for path in (layer_path, norm_path, attention_path):
            if path not in modules:
                raise RuntimeError(f"A3 selected decoder module missing: {path}")

        def norm_pre(_module, positional, kwargs, *, layer_index=index):
            del kwargs
            cross[layer_index].append({"decoder_x": _cpu(positional[0])})

        def attention_pre(module, positional, kwargs, *, layer_index=index):
            del positional
            row = cross[layer_index][-1]
            row["normalized_decoder"] = _cpu(kwargs["hidden_states"])
            row["encoder_hidden"] = _cpu(kwargs["encoder_hidden_states"])
            cached = _cache_snapshot(module, kwargs.get("past_key_values"))
            if cached is not None:
                row["encoder_k"], row["encoder_v"] = cached

        def attention_post(_module, _positional, _kwargs, output, *, layer_index=index):
            cross[layer_index][-1]["official_branch"] = _cpu(output[0])

        def layer_post(_module, _positional, _kwargs, output, *, layer_index=index):
            cross[layer_index][-1]["official_layer_output"] = _cpu(output[0])

        handles.extend(
            [
                modules[norm_path].register_forward_pre_hook(
                    norm_pre, with_kwargs=True
                ),
                modules[attention_path].register_forward_pre_hook(
                    attention_pre, with_kwargs=True
                ),
                modules[attention_path].register_forward_hook(
                    attention_post, with_kwargs=True
                ),
                modules[layer_path].register_forward_hook(layer_post, with_kwargs=True),
            ]
        )

    for path in conv:
        module = modules[path]

        def conv_pre(_module, positional, kwargs, *, module_path=path):
            del kwargs
            conv[module_path].append({"x": _cpu(positional[0])})

        def conv_post(_module, _positional, _kwargs, output, *, module_path=path):
            conv[module_path][-1]["projected_2c"] = _cpu(output)

        handles.extend(
            [
                module.register_forward_pre_hook(conv_pre, with_kwargs=True),
                module.register_forward_hook(conv_post, with_kwargs=True),
            ]
        )

    for path in duration:
        module = modules[path]

        def duration_pre(_module, positional, kwargs, *, module_path=path):
            duration[module_path].append(
                {
                    "x": _cpu(positional[0]),
                    "padding_mask": (
                        _cpu(kwargs["padding_mask"]).bool()
                        if kwargs.get("padding_mask") is not None
                        else None
                    ),
                }
            )

        def duration_post(_module, _positional, _kwargs, output, *, module_path=path):
            duration[module_path][-1]["official_log_duration"] = _cpu(output)

        handles.extend(
            [
                module.register_forward_pre_hook(duration_pre, with_kwargs=True),
                module.register_forward_hook(duration_post, with_kwargs=True),
            ]
        )

    def vocoder_pre(_module, positional, kwargs):
        value = positional[0] if positional else kwargs["input_ids"]
        vocoder_inputs.append(_cpu(value))

    handles.append(
        modules["vocoder"].register_forward_pre_hook(vocoder_pre, with_kwargs=True)
    )
    try:
        with torch.inference_mode():
            seamless_s2st_baseline(case_input)
    finally:
        for handle in handles:
            handle.remove()

    for index, rows in cross.items():
        if len(rows) < 2 or any(
            key not in rows[DECODE_CALL_INDEX]
            for key in (
                "decoder_x",
                "encoder_k",
                "encoder_v",
                "official_branch",
                "official_layer_output",
            )
        ):
            raise RuntimeError(
                f"A3 decoder layer {index} did not expose a cached decode boundary"
            )
    for path, rows in conv.items():
        if len(rows) != 2 or not torch.equal(rows[0]["x"], rows[1]["x"]):
            raise RuntimeError(f"A3 adapter Conv-GLU repeat contract changed: {path}")
    if any(len(rows) != 1 for rows in duration.values()) or len(vocoder_inputs) != 1:
        raise RuntimeError("A3 duration execution count changed")
    if sorted({_dtype(value) for value in model.parameters()}) != ["float32"]:
        raise RuntimeError("A3 parameter precision changed")
    return model, cross, conv, duration, vocoder_inputs[0]


def _cuda_input(*parts: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for part in parts:
        result.update(
            {
                key: value.cuda() if torch.is_tensor(value) else value
                for key, value in part.items()
            }
        )
    return result


def _write(root: Path, spec: Mapping[str, Any], **tensors: Any) -> None:
    write_package(
        root / spec["package_id"],
        package_id=spec["package_id"],
        source_id=spec["source_id"],
        family=spec["family"],
        case_id=spec["case_id"],
        input_id=spec["input_id"],
        operation=spec["operation"],
        **tensors,
    )


def _materialize_cross_module(root, model, cross):
    spec = SPECS["cross_module"]
    weights_by_depth, activations_by_depth, precision_contexts = {}, {}, {}
    for role, index in zip(DEPTH_ROLES, LAYERS, strict=True):
        layer = model.text_decoder.layers[index]
        row = cross[index][0]
        weights = _cross_weights(layer, include_ffn=False)
        weights["norm_weight"] = weights.pop("cross_norm_weight")
        weights["norm_bias"] = weights.pop("cross_norm_bias")
        activations = {
            "decoder_hidden": row["decoder_x"],
            "encoder_hidden": row["encoder_hidden"],
        }
        scalars = {
            "heads": 16,
            "attention_scale": float(layer.cross_attention.scaling),
            "norm_eps": float(layer.cross_attention_layer_norm.eps),
            "operation": spec["operation"],
        }
        predicted = pairwise_output(
            {"operation": spec["operation"]},
            _cuda_input(weights, activations, scalars),
            torch.float32,
        )
        metrics = _metrics(predicted, row["official_branch"].cuda())
        if not metrics["pass"]:
            raise RuntimeError(
                f"A3 projected cross-attention parity failed at layer {index}: {metrics}"
            )
        weights_by_depth[role], activations_by_depth[role] = weights, activations
        precision_contexts[role] = _precision(weights, activations)
    _write(
        root,
        spec,
        semantic_scalars={
            "heads": 16,
            "attention_scale": 0.125,
            "norm_eps": 1e-5,
            "operation": spec["operation"],
        },
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def _materialize_cross_decoder(root, model, cross):
    spec = SPECS["cross_decoder"]
    weights_by_depth, activations_by_depth, states_by_depth = {}, {}, {}
    precision_contexts = {}
    for role, index in zip(DEPTH_ROLES, LAYERS, strict=True):
        layer = model.text_decoder.layers[index]
        row = cross[index][DECODE_CALL_INDEX]
        weights = _cross_weights(layer, include_ffn=True)
        for name in ("k_weight", "k_bias", "v_weight", "v_bias"):
            weights.pop(name)
        activations = {"decoder_x": row["decoder_x"]}
        states = {"encoder_k": row["encoder_k"], "encoder_v": row["encoder_v"]}
        scalars = {
            "heads": 16,
            "d_kv": 64,
            "attention_scale": float(layer.cross_attention.scaling),
            "norm_eps": float(layer.cross_attention_layer_norm.eps),
            "operation": spec["operation"],
        }
        predicted = _cross_attention_decoder_block_delta(
            _cuda_input(weights, activations, states, scalars),
            dtype=torch.float32,
        )
        expected = row["official_layer_output"].cuda() - row["decoder_x"].cuda()
        metrics = _metrics(predicted, expected)
        if not metrics["pass"]:
            raise RuntimeError(
                f"A3 decoder composite parity failed at layer {index}: {metrics}"
            )
        weights_by_depth[role], activations_by_depth[role], states_by_depth[role] = (
            weights,
            activations,
            states,
        )
        precision_contexts[role] = _precision(weights, activations, states)
    _write(
        root,
        spec,
        semantic_scalars={
            "heads": 16,
            "d_kv": 64,
            "attention_scale": 0.125,
            "norm_eps": 1e-5,
            "operation": spec["operation"],
        },
        weights=weights_by_depth,
        activations=activations_by_depth,
        states=states_by_depth,
        precision_contexts=precision_contexts,
    )


def _duration_expected(x, padding_mask, log_duration, policy):
    raw = torch.expm1(log_duration.float()).round().clamp(min=1).long()
    valid = raw * padding_mask.long()
    lengths = valid.sum(-1)
    rows, duration_rows = [], []
    for index in range(x.shape[0]):
        selected = valid[index] if policy == "masked_zero_duration" else raw[index]
        expanded = torch.repeat_interleave(x[index], selected, dim=0)
        expanded_duration = torch.repeat_interleave(selected.float(), selected, dim=0)
        length = int(lengths[index])
        rows.append(expanded[:length])
        duration_rows.append(expanded_duration[:length])
    maximum = max(row.shape[0] for row in rows)
    output_mask = torch.arange(maximum).unsqueeze(0) < lengths.unsqueeze(1)
    return torch.cat(
        [
            torch.stack(
                [F.pad(row, (0, 0, 0, maximum - row.shape[0])) for row in rows]
            ),
            torch.stack(
                [F.pad(row, (0, maximum - row.shape[0])) for row in duration_rows]
            ).unsqueeze(-1),
            output_mask.float().unsqueeze(-1),
        ],
        -1,
    )


def _materialize_duration(root, model, duration, vocoder_input_ids, *, kind):
    if kind == "duration_t2u":
        path = "t2u_model.model.decoder.duration_predictor"
        module = model.t2u_model.model.decoder.duration_predictor
        padding_policy, predictor_uses_mask = "masked_zero_duration", True
    else:
        path = "vocoder.dur_predictor"
        module = model.vocoder.dur_predictor
        padding_policy, predictor_uses_mask = "length_cropped_after_expansion", False
    spec, row = SPECS[kind], duration[path][0]
    weights = _duration_weights(module)
    padding_mask = (
        row["padding_mask"]
        if predictor_uses_mask
        else (vocoder_input_ids != int(model.vocoder.pad_token_id))
    )
    activations = {"x": row["x"], "padding_mask": padding_mask.bool()}
    scalars = {
        "duration_kernel_size": int(module.conv1.kernel_size[0]),
        "norm_eps": float(module.ln1.eps),
        "padding_policy": padding_policy,
        "predictor_uses_padding_mask": predictor_uses_mask,
        "operation": spec["operation"],
    }
    predicted = structural_output(
        {"operation": spec["operation"]},
        _cuda_input(weights, activations, scalars),
        torch.float32,
    )
    expected = _duration_expected(
        row["x"],
        padding_mask.bool(),
        row["official_log_duration"],
        padding_policy,
    ).cuda()
    metrics = _metrics(predicted, expected)
    if not metrics["pass"]:
        raise RuntimeError(f"A3 {kind} parity failed: {metrics}")
    role = selected_depth_roles(1)[0]
    _write(
        root,
        spec,
        semantic_scalars=scalars,
        weights={role: weights},
        activations={role: activations},
        precision_contexts={role: _precision(weights, activations)},
    )


def _materialize_conv_glu(root, model, conv):
    spec = SPECS["conv_glu"]
    paths = (
        "speech_encoder.adapter.layers.0.residual_conv",
        "speech_encoder.adapter.layers.0.self_attn_conv",
    )
    weights_by_depth, activations_by_depth, precision_contexts = {}, {}, {}
    for role, rank in zip(CONV_ROLES, selected_eligible_ranks(len(paths)), strict=True):
        path = paths[rank]
        module, row = dict(model.named_modules())[path], conv[path][0]
        weights = {"weight": _cpu(module.weight), "bias": _cpu(module.bias)}
        activations = {"x": row["x"]}
        scalars = {
            "padding": int(module.padding[0]),
            "groups": int(module.groups),
            "stride": int(module.stride[0]),
            "operation": spec["operation"],
        }
        predicted = _convolution_output(
            _cuda_input(weights, activations, scalars), dtype=torch.float32
        )
        expected = F.glu(row["projected_2c"].cuda(), dim=1)
        metrics = _metrics(predicted, expected)
        if not metrics["pass"]:
            raise RuntimeError(f"A3 Conv-GLU parity failed for {path}: {metrics}")
        weights_by_depth[role], activations_by_depth[role] = weights, activations
        precision_contexts[role] = _precision(weights, activations)
    _write(
        root,
        spec,
        semantic_scalars={
            "padding": 4,
            "groups": 1,
            "stride": 8,
            "operation": spec["operation"],
        },
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def materialize(
    *,
    meta_path: Path,
    repo_root: Path,
    asset_root: Path,
    device: str,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("A3 review materialization requires CUDA")
    meta = json.loads(meta_path.read_text())
    _validate_source(meta)
    model, cross, conv, duration, vocoder_ids = _capture_final_l3(
        meta=meta,
        repo_root=repo_root,
        device=device,
    )
    _materialize_cross_module(asset_root, model, cross)
    _materialize_cross_decoder(asset_root, model, cross)
    _materialize_duration(asset_root, model, duration, vocoder_ids, kind="duration_t2u")
    _materialize_duration(
        asset_root, model, duration, vocoder_ids, kind="duration_vocoder"
    )
    _materialize_conv_glu(asset_root, model, conv)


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
