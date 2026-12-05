#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare Kosmos-2 FFN, prefill and decode L2 inputs.

The model, processor, frozen COCO workload and 64-token generation phase are
owned by ``kacobench.evaluation.l3.kosmos2_caption_formal``.  This script only
registers direct hooks, observes all 24 decoder layers during that phase and
assembles their L2 inputs. The causal latent resampler has a separate preparation
entry point.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.evaluation.l3 import kosmos2_caption_formal as formal  # noqa: E402
from scripts.l2_inputs.capture_manifest import (  # noqa: E402
    load_capture_template,
    write_package,
)
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_fp32_clone as _fp32,
    run_capture_cli,
)


TEXT_LAYERS = 24
SELECTED_INDICES = tuple(selected_eligible_ranks(TEXT_LAYERS))

DEPTHS = selected_depth_roles(TEXT_LAYERS)

SPECS = (
    {
        "kind": "ffn",
        "case_id": "gelu_feed_forward_with_layernorm",
        "input_id": "compact_sequence",
        "operation": "gelu_feed_forward_with_layernorm",
        "package_id": "kosmos2_gelu_feed_forward_with_layernorm_compact_sequence_fp32_v1_panel_v1",
    },
    {
        "kind": "prefill",
        "case_id": "projected_innernorm_causal_mha_prefill",
        "input_id": "causal_sequence",
        "operation": "projected_innernorm_causal_mha_prefill",
        "package_id": "kosmos2_projected_innernorm_causal_mha_prefill_causal_sequence_fp32_v1_panel_v1",
    },
    {
        "kind": "decode",
        "case_id": "projected_innernorm_causal_mha_decode",
        "input_id": "cache_update",
        "operation": "projected_innernorm_causal_mha_decode",
        "package_id": "kosmos2_projected_innernorm_causal_mha_decode_cache_update_fp32_v1_panel_v1",
    },
)


def _cpu(value: torch.Tensor) -> torch.Tensor:
    result = value.detach().to(device="cpu").contiguous().clone()
    if result.is_floating_point() and result.dtype != torch.float32:
        raise RuntimeError("M1-2 final L3 boundary unexpectedly left FP32")
    return result


def _cache_kv(cache: Any, layer_index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    if cache is None:
        return None
    if hasattr(cache, "layers"):
        layers = cache.layers
        if layer_index >= len(layers):
            return None
        layer = layers[layer_index]
        keys, values = getattr(layer, "keys", None), getattr(layer, "values", None)
        if keys is None or values is None:
            return None
        return keys, values
    try:
        item = cache[layer_index]
    except (IndexError, KeyError, TypeError):
        return None
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return item[0], item[1]
    return None


def _attention_weights(layer: Any) -> dict[str, torch.Tensor]:
    attention = layer.self_attn
    return {
        "q_weight": _fp32(attention.q_proj.weight),
        "q_bias": _fp32(attention.q_proj.bias),
        "k_weight": _fp32(attention.k_proj.weight),
        "k_bias": _fp32(attention.k_proj.bias),
        "v_weight": _fp32(attention.v_proj.weight),
        "v_bias": _fp32(attention.v_proj.bias),
        "inner_norm_weight": _fp32(attention.inner_attn_ln.weight),
        "inner_norm_bias": _fp32(attention.inner_attn_ln.bias),
        "out_weight": _fp32(attention.out_proj.weight),
        "out_bias": _fp32(attention.out_proj.bias),
    }


def _ffn_weights(layer: Any) -> dict[str, torch.Tensor]:
    ffn = layer.ffn
    return {
        "in_weight": _fp32(ffn.fc1.weight),
        "in_bias": _fp32(ffn.fc1.bias),
        "inner_norm_weight": _fp32(ffn.ffn_layernorm.weight),
        "inner_norm_bias": _fp32(ffn.ffn_layernorm.bias),
        "out_weight": _fp32(ffn.fc2.weight),
        "out_bias": _fp32(ffn.fc2.bias),
    }


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left, right = (
        actual.detach().float().reshape(-1),
        expected.detach().float().reshape(-1),
    )
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    max_abs = float((left - right).abs().max())
    return {
        "cosine": cosine,
        "relative_l2": relative_l2,
        "max_abs": max_abs,
        "pass": bool(cosine >= 0.99999 and relative_l2 <= 1e-4),
    }


def _empty_cache(
    hidden: torch.Tensor, attention: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = hidden.shape[-1] // int(attention.num_heads)
    shape = (hidden.shape[0], int(attention.num_heads), 0, head_dim)
    return hidden.new_empty(shape), hidden.new_empty(shape)


def _capture_final_l3(
    case_input: Mapping[str, Any],
    tensors: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    """Run one official generation and retain prefill + first decode boundaries."""
    model = case_input["module"]
    layers = model.text_model.model.layers
    if len(layers) != TEXT_LAYERS:
        raise RuntimeError("Kosmos-2 decoder layer count differs")

    selected = set(SELECTED_INDICES)
    captures = {
        index: {"prefill": {}, "decode": {}, "ffn": {}} for index in SELECTED_INDICES
    }
    attention_events: dict[int, list[str]] = {index: [] for index in range(TEXT_LAYERS)}
    ffn_events: dict[int, list[str]] = {index: [] for index in range(TEXT_LAYERS)}
    pending: dict[int, dict[str, Any] | None] = {
        index: None for index in SELECTED_INDICES
    }
    handles = []

    for index, layer in enumerate(layers):
        attention = layer.self_attn
        ffn = layer.ffn

        def attention_pre(_module, args, kwargs, *, layer_index=index):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError("Kosmos-2 attention hook lacks hidden_states")
            phase = "prefill" if hidden.shape[1] > 1 else "decode"
            attention_events[layer_index].append(phase)
            if layer_index not in selected or captures[layer_index][phase]:
                return
            cache = kwargs.get("past_key_values", kwargs.get("past_key_value"))
            prior = _cache_kv(cache, layer_index)
            if prior is None:
                prior = _empty_cache(hidden, _module)
            item = {
                "hidden": _cpu(hidden),
                "prior_k": _cpu(prior[0]),
                "prior_v": _cpu(prior[1]),
                "cache_object": cache,
            }
            captures[layer_index][phase] = item
            pending[layer_index] = item

        def attention_post(_module, args, kwargs, output, *, layer_index=index):
            item = pending.get(layer_index)
            if item is None:
                return
            branch = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(branch, torch.Tensor):
                raise RuntimeError("Kosmos-2 attention hook output differs")
            item["official_branch"] = _cpu(branch)
            cache = item.pop("cache_object")
            present = _cache_kv(cache, layer_index)
            if (
                present is None
                and isinstance(output, (tuple, list))
                and len(output) >= 3
            ):
                candidate = output[2]
                if isinstance(candidate, (tuple, list)) and len(candidate) >= 2:
                    present = (candidate[0], candidate[1])
            if present is None:
                raise RuntimeError(
                    f"Kosmos-2 layer {layer_index} did not expose present K/V"
                )
            item["present_k"] = _cpu(present[0])
            item["present_v"] = _cpu(present[1])
            pending[layer_index] = None

        def ffn_pre(_module, args, *, layer_index=index):
            if len(args) != 1 or not isinstance(args[0], torch.Tensor):
                raise RuntimeError("Kosmos-2 FFN hook boundary differs")
            hidden = args[0]
            phase = "prefill" if hidden.shape[1] > 1 else "decode"
            ffn_events[layer_index].append(phase)
            if (
                layer_index in selected
                and phase == "prefill"
                and not captures[layer_index]["ffn"]
            ):
                captures[layer_index]["ffn"] = {"x": _cpu(hidden)}

        def ffn_post(_module, _args, output, *, layer_index=index):
            item = captures.get(layer_index, {}).get("ffn")
            if item and "official_output" not in item:
                if not isinstance(output, torch.Tensor):
                    raise RuntimeError("Kosmos-2 FFN output boundary differs")
                item["official_output"] = _cpu(output)

        handles.append(
            attention.register_forward_pre_hook(attention_pre, with_kwargs=True)
        )
        handles.append(
            attention.register_forward_hook(attention_post, with_kwargs=True)
        )
        handles.append(ffn.register_forward_pre_hook(ffn_pre))
        handles.append(ffn.register_forward_hook(ffn_post))

    current = dict(case_input)
    current.update(tensors)
    try:
        with torch.inference_mode():
            generated = formal.kosmos2_caption_baseline(current)
    finally:
        for handle in handles:
            handle.remove()

    if (
        not isinstance(generated, torch.Tensor)
        or generated.ndim != 2
        or generated.shape[0] != 1
    ):
        raise RuntimeError("Kosmos-2 final L3 generation output differs")
    expected_attention = attention_events[0]
    expected_ffn = ffn_events[0]
    if (
        not expected_attention
        or expected_attention[0] != "prefill"
        or "decode" not in expected_attention
    ):
        raise RuntimeError("Kosmos-2 final phase did not execute prefill and decode")
    if any(events != expected_attention for events in attention_events.values()):
        raise RuntimeError(
            "Kosmos-2 attention execution sequence differs across layers"
        )
    if any(events != expected_ffn for events in ffn_events.values()):
        raise RuntimeError("Kosmos-2 FFN execution sequence differs across layers")
    for index in SELECTED_INDICES:
        for phase in ("prefill", "decode"):
            required = {
                "hidden",
                "prior_k",
                "prior_v",
                "official_branch",
                "present_k",
                "present_v",
            }
            if set(captures[index][phase]) != required:
                raise RuntimeError(
                    f"Kosmos-2 layer {index} {phase} capture is incomplete"
                )
        if set(captures[index]["ffn"]) != {"x", "official_output"}:
            raise RuntimeError(f"Kosmos-2 layer {index} FFN capture is incomplete")

    return captures


def _roles_and_expected(
    spec: Mapping[str, Any],
    layer: Any,
    captured: Mapping[str, Any],
) -> tuple[dict[str, dict[str, torch.Tensor]], torch.Tensor]:
    if spec["kind"] == "ffn":
        weights = _ffn_weights(layer)
        point = captured["ffn"]
        roles = {
            "weights": weights,
            "activations": {"x": _cpu(point["x"])},
        }
        return roles, _cpu(point["official_output"])

    weights = _attention_weights(layer)
    point = captured[spec["kind"]]
    roles = {
        "weights": weights,
        "activations": {"hidden": _cpu(point["hidden"])},
        "states": {
            "prior_k": _cpu(point["prior_k"]),
            "prior_v": _cpu(point["prior_v"]),
        },
    }
    expected = _cpu(point["official_branch"])
    if spec["kind"] == "decode":
        expected = torch.cat(
            (
                expected.reshape(-1),
                _cpu(point["present_k"]).reshape(-1),
                _cpu(point["present_v"]).reshape(-1),
            )
        )
    return roles, expected


def _parity(
    spec: Mapping[str, Any],
    roles: Mapping[str, Mapping[str, torch.Tensor]],
    expected: torch.Tensor,
) -> dict[str, Any]:
    case_input = {
        name: value.cuda()
        for values in roles.values()
        for name, value in values.items()
    }
    case_input["operation"] = spec["operation"]
    if spec["kind"] == "ffn":
        case_input["norm_eps"] = 1e-5
        actual = structural_output(
            {"operation": spec["operation"]}, case_input, torch.float32
        )
    else:
        case_input.update({"heads": 32, "norm_eps": 1e-5})
        actual = pairwise_output(
            {"operation": spec["operation"]}, case_input, torch.float32
        )
    return _similarity(actual, expected.cuda())


def _conform_package(
    spec: Mapping[str, Any],
    *,
    layers: Any,
    captures: Mapping[int, Mapping[str, Any]],
    asset_root: Path,
) -> None:
    template = load_capture_template(ROOT, spec["package_id"])
    weights: dict[str, dict[str, torch.Tensor]] = {}
    activations: dict[str, dict[str, torch.Tensor]] = {}
    states: dict[str, dict[str, torch.Tensor]] | None = (
        {} if spec["kind"] != "ffn" else None
    )
    for role, index in zip(DEPTHS, SELECTED_INDICES, strict=True):
        roles, expected = _roles_and_expected(spec, layers[index], captures[index])
        parity = _parity(spec, roles, expected)
        if parity["pass"] is not True:
            raise RuntimeError(
                f"Kosmos-2 {spec['operation']} {role} parity failed: {parity}"
            )
        weights[role] = roles["weights"]
        activations[role] = roles["activations"]
        if states is not None:
            states[role] = roles["states"]

    scalars = {"operation": spec["operation"], "norm_eps": 1e-5}
    if spec["kind"] != "ffn":
        scalars["heads"] = 32
    write_package(
        asset_root / spec["package_id"],
        package_id=spec["package_id"],
        source_id=template["source_id"],
        family=template["family"],
        case_id=spec["case_id"],
        input_id=spec["input_id"],
        operation=spec["operation"],
        semantic_scalars=scalars,
        weights=weights,
        activations=activations,
        states=states,
        precision_contexts={role: template["precision_context"] for role in DEPTHS},
    )


def conform(
    *,
    meta: Path,
    data_root: Path,
    checkpoint_cache: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("M1-2 Kosmos-2 L2 panel capture requires CUDA")
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    case_meta = json.loads(meta.read_text(encoding="utf-8"))
    phase = (case_meta.get("parameters") or {}).get("phase")
    if phase != "multimodal_generate":
        raise ValueError("M1-2 final L3 phase differs")
    helper = formal.load_kosmos2_caption_helper(
        case_meta["model_recipe"], allow_download=False
    )
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    examples = formal.load_kosmos2_caption_examples(
        case_meta, max_examples=2, allow_download=False
    )
    _, example = select_materialization_item(examples[formal.TASK])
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
    captures = _capture_final_l3(case_input, tensors)
    layers = case_input["module"].text_model.model.layers
    for spec in SPECS:
        _conform_package(spec, layers=layers, captures=captures, asset_root=asset_root)


def main() -> int:
    return run_capture_cli(
        conform, meta=None, data_root=None, checkpoint_cache=None, asset_root=None
    )


if __name__ == "__main__":
    raise SystemExit(main())
