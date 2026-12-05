#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare seven Granite-4.0-H L2 source packages.

The final L3 task spec owns checkpoint loading, the frozen HotpotQA row,
tokenization, prefill, decode-cache creation and every model call.  Hooks on
those phase executions jointly capture the seven frozen L2 boundaries.  This
script never calls the model directly and never constructs a cache.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Mapping

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.evaluation.cache_compat import granite_hybrid_cache_layer_state  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_state import persistent_state_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_eligible_ranks,
)
from kacobench.evaluation.l2.operator_bindings import (  # noqa: E402
    _oracle_grouped_query_decode,
    _oracle_grouped_query_prefill,
)

SLOT = "T2-1"
CHECKPOINT = "ibm-granite/granite-4.0-h-350m"
REVISION = "3b17b717b8f2f5d305b0a92c1491e239aeda19c8"
PREFILL_META = (
    ROOT
    / "cases/l3/text/granite_hotpotqa_generation_prefill/hotpotqa_distractor_stratified_1000/meta.json"
)
DECODE_META = (
    ROOT
    / "cases/l3/text/granite_hotpotqa_generation_decode/hotpotqa_distractor_stratified_1000/meta.json"
)


WORKLOAD = "frozen HotpotQA distractor stratified-1000 generation"
from kacobench.inputs.l2.materialized_l2 import selected_depth_roles

DEPTH_ROLES = selected_depth_roles(32)
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_clone as _cpu,
    dtype_name as _dtype,
    read_json as _read,
    run_capture_cli,
)

PARITY_RELATIVE_L2_MAX = 0.08
PARITY_COSINE_MIN = 0.995

CASES: dict[str, dict[str, Any]] = {
    "grouped_query_prefill": {
        "family": "pairwise_interaction",
        "input_id": "custom_scale",
        "operation": "grouped_query_prefill_core",
        "kind": "attention_core",
        "phase": "prefill",
        "package_id": "granite_grouped_query_prefill_custom_scale_bf16_v1_panel_v1",
        "source_id": "T2-1:granite-4.0-h-350m:grouped_query_prefill:custom_scale",
    },
    "grouped_query_decode": {
        "family": "pairwise_interaction",
        "input_id": "custom_scale",
        "operation": "grouped_query_decode_core",
        "kind": "attention_core",
        "phase": "decode",
        "package_id": "granite_grouped_query_decode_custom_scale_bf16_v1_panel_v1",
        "source_id": "T2-1:granite-4.0-h-350m:grouped_query_decode:custom_scale",
    },
    "headwise_state_scan": {
        "family": "persistent_state_update",
        "input_id": "head_organized_chunk",
        "operation": "headwise_state_scan",
        "kind": "mamba_core",
        "phase": "prefill",
        "package_id": "granite4_headwise_state_scan_bf16_v1_panel_v1",
        "source_id": "T2-1:ibm-granite-4.0-h-350m:headwise_state_scan",
    },
    "headwise_state_mixer_prefill": {
        "family": "persistent_state_update",
        "input_id": "sequence_prefill",
        "operation": "mamba2_mixer_prefill",
        "kind": "mamba_module",
        "phase": "prefill",
        "package_id": "granite4_headwise_state_mixer_prefill_bf16_v1_panel_v1",
        "source_id": "T2-1:ibm-granite-4.0-h-350m:headwise_state_mixer_prefill",
    },
    "headwise_state_mixer_decode": {
        "family": "persistent_state_update",
        "input_id": "single_token_state_update",
        "operation": "mamba2_mixer_decode",
        "kind": "mamba_module",
        "phase": "decode",
        "package_id": "granite4_headwise_state_mixer_decode_bf16_v1_panel_v1",
        "source_id": "T2-1:ibm-granite-4.0-h-350m:headwise_state_mixer_decode",
    },
    "projected_nope_gqa_prefill": {
        "family": "pairwise_interaction",
        "input_id": "custom_scale_sequence",
        "operation": "projected_nope_gqa_prefill",
        "kind": "attention_module",
        "phase": "prefill",
        "package_id": "granite4_projected_nope_gqa_prefill_bf16_v1_panel_v1",
        "source_id": "T2-1:ibm-granite-4.0-h-350m:projected_nope_gqa_prefill",
    },
    "projected_nope_gqa_decode": {
        "family": "pairwise_interaction",
        "input_id": "single_token_custom_scale",
        "operation": "projected_nope_gqa_decode",
        "kind": "attention_module",
        "phase": "decode",
        "package_id": "granite4_projected_nope_gqa_decode_bf16_v1_panel_v1",
        "source_id": "T2-1:ibm-granite-4.0-h-350m:projected_nope_gqa_decode",
    },
}


def _metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1).cpu()
    right = expected.detach().float().reshape(-1).cpu()
    if left.shape != right.shape:
        return {
            "shape_match": False,
            "actual_shape": list(left.shape),
            "expected_shape": list(right.shape),
            "pass": False,
        }
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    return {
        "shape_match": True,
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": float(delta.abs().max()),
        "threshold": {
            "relative_l2_max": PARITY_RELATIVE_L2_MAX,
            "cosine_min": PARITY_COSINE_MIN,
        },
        "pass": bool(
            relative_l2 <= PARITY_RELATIVE_L2_MAX and cosine >= PARITY_COSINE_MIN
        ),
    }


def _cache_pair(
    cache: Any, index: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if cache is None:
        return None, None
    layer = granite_hybrid_cache_layer_state(cache, index)
    if layer["kind"] != "kv":
        raise TypeError(f"T2-1 cache layer {index} is not an attention layer")
    return layer["keys"], layer["values"]


def _mamba_weights(model: Any, index: int) -> dict[str, torch.Tensor]:
    layer = model.model.layers[index]
    module = layer.mamba
    return {
        "norm_weight": _cpu(layer.input_layernorm.weight),
        "in_weight": _cpu(module.in_proj.weight),
        "conv_weight": _cpu(module.conv1d.weight.squeeze(1)),
        "conv_bias": _cpu(module.conv1d.bias),
        "out_weight": _cpu(module.out_proj.weight),
        "a": _cpu(-torch.exp(module.A_log.float())),
        "d_skip": _cpu(module.D),
        "dt_bias": _cpu(module.dt_bias),
        "post_gate_norm": _cpu(module.norm.weight),
    }


def _attention_weights(model: Any, index: int) -> dict[str, torch.Tensor]:
    layer = model.model.layers[index]
    module = layer.self_attn
    projections = (module.q_proj, module.k_proj, module.v_proj, module.o_proj)
    if any(projection.bias is not None for projection in projections):
        raise RuntimeError(
            "T2-1 exact Granite attention unexpectedly has projection bias"
        )
    return {
        "norm_weight": _cpu(layer.input_layernorm.weight),
        "q_weight": _cpu(module.q_proj.weight),
        "k_weight": _cpu(module.k_proj.weight),
        "v_weight": _cpu(module.v_proj.weight),
        "o_weight": _cpu(module.o_proj.weight),
    }


def _mamba_scalars(model: Any, index: int, operation: str) -> dict[str, Any]:
    module = model.model.layers[index].mamba
    return {
        "heads": int(module.num_heads),
        "head_dim": int(module.head_dim),
        "state_size": int(module.ssm_state_size),
        "num_groups": int(module.n_groups),
        "kernel_size": int(module.conv_kernel_size),
        "chunk_size": int(module.chunk_size),
        "norm_eps": float(module.layer_norm_epsilon),
        "operation": operation,
    }


def _attention_scalars(model: Any, index: int, operation: str) -> dict[str, Any]:
    module = model.model.layers[index].self_attn
    return {
        "heads": int(module.config.num_attention_heads),
        "kv_heads": int(module.config.num_key_value_heads),
        "attention_scale": float(module.scaling),
        "norm_eps": float(module.config.rms_norm_eps),
        "operation": operation,
    }


def _input_binding(case_id: str) -> dict[str, str]:
    spec = CASES[case_id]
    kind = spec["kind"]
    if kind == "attention_core":
        if spec["phase"] == "prefill":
            result = {name: f"activations.{name}" for name in ("q", "k", "v")}
        else:
            result = {
                name: f"activations.{name}" for name in ("q", "current_k", "current_v")
            }
            result.update({name: f"states.{name}" for name in ("prior_k", "prior_v")})
        result.update(
            {
                name: f"semantic_scalars.{name}"
                for name in ("attention_scale", "operation")
            }
        )
        return result
    if kind == "mamba_core":
        result = {name: f"activations.{name}" for name in ("x", "dt", "b", "c")}
        result.update({name: f"weights.{name}" for name in ("a", "d_skip", "dt_bias")})
        result["initial_state"] = "states.initial_state"
        result.update(
            {
                name: f"semantic_scalars.{name}"
                for name in ("num_groups", "chunk_size", "operation")
            }
        )
        return result
    if kind == "mamba_module":
        names = (
            "norm_weight",
            "in_weight",
            "conv_weight",
            "conv_bias",
            "out_weight",
            "a",
            "d_skip",
            "dt_bias",
            "post_gate_norm",
        )
        result = {name: f"weights.{name}" for name in names}
        result["hidden"] = "activations.hidden"
        if spec["phase"] == "decode":
            result.update(
                {
                    "conv_state": "states.conv_state",
                    "recurrent_state": "states.recurrent_state",
                }
            )
        scalar_names = (
            "heads",
            "head_dim",
            "state_size",
            "num_groups",
            "kernel_size",
            "chunk_size",
            "norm_eps",
            "operation",
        )
        result.update({name: f"semantic_scalars.{name}" for name in scalar_names})
        return result
    result = {
        name: f"weights.{name}"
        for name in ("norm_weight", "q_weight", "k_weight", "v_weight", "o_weight")
    }
    result["hidden"] = "activations.hidden"
    if spec["phase"] == "decode":
        result.update({"prior_k": "states.prior_k", "prior_v": "states.prior_v"})
    result.update(
        {
            name: f"semantic_scalars.{name}"
            for name in (
                "heads",
                "kv_heads",
                "attention_scale",
                "norm_eps",
                "operation",
            )
        }
    )
    return result


def _prepare_phase(spec, *, meta, helper, case_input, examples, baseline):
    wrapper, input_for, phase = spec.prepare_timing(
        scored_by_task=examples,
        helper=helper,
        case_input=case_input,
        params=meta["parameters"],
        ref_dtype=case_input["_dtype"],
        baseline_fn=baseline,
        device="cuda",
        timed_input_seed=0,
        n_prompts=1,
    )
    if phase != meta["parameters"]["phase"]:
        raise RuntimeError(f"T2-1 final L3 phase differs: {phase}")
    return wrapper(baseline), input_for


def _capture_final_l3(
    *,
    data_root: Path,
    checkpoint_cache: Path,
) -> tuple[Any, dict[str, Any]]:
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)

    from kacobench.dispatch import load_eval_examples
    from kacobench.evaluation.checkpoint import ModelRecipe
    from kacobench.evaluation.l3.timing_strategies import _l3_task_spec_for
    from transformers.models.granitemoehybrid import (
        modeling_granitemoehybrid as granite,
    )

    prefill_meta, decode_meta = _read(PREFILL_META), _read(DECODE_META)
    spec = _l3_task_spec_for(prefill_meta)
    recipe = ModelRecipe.from_mapping(prefill_meta["model_recipe"])
    helper = spec.load_helper(recipe, allow_download=False)
    examples = load_eval_examples(prefill_meta, max_examples=None, allow_download=False)
    rows = examples.get("frozen_text_generation") or []
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    _, row = select_materialization_item(rows)
    selected_examples = dict(examples)
    selected_examples["frozen_text_generation"] = [row]
    case_input = spec.build_case_input(
        prefill_meta, ROOT, device="cuda", allow_download=False
    )
    model = case_input["module"]
    baseline = spec.make_baseline_fn(
        case_input=case_input, ref_dtype=case_input["_dtype"]
    )
    if model.config._attn_implementation != "sdpa":
        raise RuntimeError(
            f"T2-1 final attention implementation changed: {model.config._attn_implementation}"
        )
    for name in ("mamba_chunk_scan_combined", "selective_state_update"):
        if not callable(getattr(granite, name, None)):
            raise RuntimeError(f"T2-1 final Granite fast-path kernel missing: {name}")

    layers = list(model.model.layers)
    mamba_all = [index for index, layer in enumerate(layers) if layer.mamba is not None]
    attention_all = [
        index for index, layer in enumerate(layers) if layer.self_attn is not None
    ]
    mamba_ranks = selected_eligible_ranks(len(mamba_all))
    attention_ranks = selected_eligible_ranks(len(attention_all))
    mamba_selected = [mamba_all[rank] for rank in mamba_ranks]
    attention_selected = [attention_all[rank] for rank in attention_ranks]
    selected = set(mamba_selected + attention_selected)

    captures: dict[str, dict[int, dict[str, Any]]] = {"prefill": {}, "decode": {}}
    execution = {
        name: {"mamba": [], "attention": []}
        for name in ("prefill", "decode_setup", "decode")
    }
    stage = {"name": None, "active_attention": None, "active_mamba": None}
    handles = []
    original_sdpa = F.scaled_dot_product_attention
    original_scan = granite.mamba_chunk_scan_combined
    original_update = granite.selective_state_update

    def capture_stage() -> str | None:
        return stage["name"] if stage["name"] in captures else None

    def decoder_pre(index: int):
        def hook(_module, args, kwargs):
            wanted = capture_stage()
            if wanted is None or index not in selected:
                return
            hidden = kwargs.get("hidden_states") if kwargs else None
            if hidden is None:
                hidden = args[0]
            captures[wanted].setdefault(index, {})["raw_hidden"] = _cpu(hidden)

        return hook

    def module_pre(index: int, kind: str):
        def hook(_module, args, kwargs):
            current = stage["name"]
            suffix = "mamba" if kind == "mamba" else "self_attn"
            execution[current][kind].append(f"model.layers.{index}.{suffix}")
            wanted = capture_stage()
            if wanted is None or index not in selected:
                return
            hidden = kwargs.get("hidden_states") if kwargs else None
            if hidden is None:
                hidden = args[0]
            row = captures[wanted].setdefault(index, {})
            row["normalized_hidden"] = _cpu(hidden)
            row["autocast_enabled"] = bool(torch.is_autocast_enabled("cuda"))
            if kind == "mamba":
                cache = kwargs.get("cache_params")
                layer_cache = (
                    None
                    if cache is None
                    else granite_hybrid_cache_layer_state(cache, index)
                )
                previous = bool(
                    layer_cache is not None and layer_cache["has_previous_state"]
                )
                row["prior_conv"] = _cpu(layer_cache["conv"]) if previous else None
                row["prior_recurrent"] = (
                    _cpu(layer_cache["recurrent"]) if previous else None
                )
                stage["active_mamba"] = index
            else:
                if kwargs.get("position_embeddings") is not None:
                    raise RuntimeError("T2-1 final Granite attention is no longer NoPE")
                prior_k, prior_v = _cache_pair(kwargs.get("past_key_values"), index)
                row["prior_k"] = None if prior_k is None else _cpu(prior_k)
                row["prior_v"] = None if prior_v is None else _cpu(prior_v)
                stage["active_attention"] = index

        return hook

    def module_post(index: int, kind: str):
        def hook(_module, _args, kwargs, output):
            wanted = capture_stage()
            if wanted is not None and index in selected:
                row = captures[wanted][index]
                value = output[0] if isinstance(output, tuple) else output
                row["module_output"] = _cpu(value)
                cache_key = "cache_params" if kind == "mamba" else "past_key_values"
                cache = kwargs.get(cache_key)
                if cache is None:
                    raise RuntimeError(
                        f"T2-1 {wanted} layer {index} cache boundary missing"
                    )
                layer_cache = granite_hybrid_cache_layer_state(cache, index)
                if kind == "mamba":
                    if layer_cache["kind"] != "linear":
                        raise RuntimeError("T2-1 Mamba layer received a KV cache state")
                    row["final_conv"] = _cpu(layer_cache["conv"])
                    row["final_recurrent"] = _cpu(layer_cache["recurrent"])
                else:
                    if layer_cache["kind"] != "kv":
                        raise RuntimeError(
                            "T2-1 attention layer received a recurrent cache state"
                        )
                    row["final_k"] = _cpu(layer_cache["keys"])
                    row["final_v"] = _cpu(layer_cache["values"])
            if kind == "mamba":
                stage["active_mamba"] = None
            else:
                stage["active_attention"] = None

        return hook

    def projection_post(index: int, name: str):
        def hook(_module, _args, output):
            wanted = capture_stage()
            if wanted is None or stage["active_attention"] != index:
                return
            module = layers[index].self_attn
            heads = (
                module.config.num_attention_heads
                if name == "current_q"
                else module.config.num_key_value_heads
            )
            value = output.view(
                output.shape[0], output.shape[1], heads, module.head_dim
            ).transpose(1, 2)
            captures[wanted][index][name] = _cpu(value)

        return hook

    def traced_sdpa(q, k, v, *args, **kwargs):
        output = original_sdpa(q, k, v, *args, **kwargs)
        wanted, index = capture_stage(), stage["active_attention"]
        if wanted is not None and index in attention_selected:
            captures[wanted][index]["official_context"] = _cpu(output)
        return output

    def traced_scan(x, dt, a, b, c, *args, **kwargs):
        result = original_scan(x, dt, a, b, c, *args, **kwargs)
        wanted, index = capture_stage(), stage["active_mamba"]
        if wanted is not None and index in mamba_selected:
            output, final_state = result
            captures[wanted][index]["scan_kernel"] = {
                "x": _cpu(x),
                "dt": _cpu(dt),
                "a": _cpu(a),
                "b": _cpu(b),
                "c": _cpu(c),
                "d_skip": _cpu(kwargs["D"]),
                "dt_bias": _cpu(kwargs["dt_bias"]),
                "output": _cpu(output),
                "final_state": _cpu(final_state),
            }
        return result

    def traced_update(state, x, dt, a, b, c, d, *args, **kwargs):
        wanted, index = capture_stage(), stage["active_mamba"]
        prior = None
        if wanted is not None and index in mamba_selected:
            prior = _cpu(state)
        result = original_update(state, x, dt, a, b, c, d, *args, **kwargs)
        if prior is not None:
            captures[wanted][index]["update_kernel"] = {
                "prior_state": prior,
                "x": _cpu(x),
                "dt": _cpu(dt),
                "a": _cpu(a),
                "b": _cpu(b),
                "c": _cpu(c),
                "d_skip": _cpu(d),
                "dt_bias": _cpu(kwargs["dt_bias"]),
                "output": _cpu(result),
                "final_state": _cpu(state),
            }
        return result

    for index, layer in enumerate(layers):
        kind = "mamba" if layer.mamba is not None else "attention"
        module = layer.mamba if kind == "mamba" else layer.self_attn
        handles.append(
            layer.register_forward_pre_hook(decoder_pre(index), with_kwargs=True)
        )
        handles.append(
            module.register_forward_pre_hook(module_pre(index, kind), with_kwargs=True)
        )
        handles.append(
            module.register_forward_hook(module_post(index, kind), with_kwargs=True)
        )
        if kind == "attention" and index in attention_selected:
            handles.append(
                module.q_proj.register_forward_hook(projection_post(index, "current_q"))
            )
            handles.append(
                module.k_proj.register_forward_hook(projection_post(index, "current_k"))
            )
            handles.append(
                module.v_proj.register_forward_hook(projection_post(index, "current_v"))
            )

    F.scaled_dot_product_attention = traced_sdpa
    granite.mamba_chunk_scan_combined = traced_scan
    granite.selective_state_update = traced_update
    try:
        prefill_call, prefill_input_for = _prepare_phase(
            spec,
            meta=prefill_meta,
            helper=helper,
            case_input=case_input,
            examples=selected_examples,
            baseline=baseline,
        )
        stage["name"] = "prefill"
        prefill_ci = prefill_input_for(0)
        with torch.inference_mode():
            prefill_call(prefill_ci)

        decode_call, decode_input_for = _prepare_phase(
            spec,
            meta=decode_meta,
            helper=helper,
            case_input=case_input,
            examples=selected_examples,
            baseline=baseline,
        )
        stage["name"] = "decode_setup"
        decode_ci = decode_input_for(0)
        stage["name"] = "decode"
        with torch.inference_mode():
            decode_call(decode_ci)
        torch.cuda.synchronize()
    finally:
        stage["name"] = None
        F.scaled_dot_product_attention = original_sdpa
        granite.mamba_chunk_scan_combined = original_scan
        granite.selective_state_update = original_update
        for handle in handles:
            handle.remove()

    expected_mamba = [f"model.layers.{index}.mamba" for index in mamba_all]
    expected_attention = [f"model.layers.{index}.self_attn" for index in attention_all]
    for name in execution:
        if execution[name] != {
            "mamba": expected_mamba,
            "attention": expected_attention,
        }:
            raise RuntimeError(f"T2-1 {name} direct-hook census changed")
    for phase in ("prefill", "decode"):
        if set(captures[phase]) != selected:
            raise RuntimeError(f"T2-1 {phase} capture depth set changed")
        for index in mamba_selected:
            required = {
                "raw_hidden",
                "normalized_hidden",
                "module_output",
                "final_conv",
                "final_recurrent",
            }
            required.add("scan_kernel" if phase == "prefill" else "update_kernel")
            if not required <= set(captures[phase][index]):
                raise RuntimeError(
                    f"T2-1 {phase} Mamba layer {index} capture incomplete"
                )
        for index in attention_selected:
            required = {
                "raw_hidden",
                "normalized_hidden",
                "module_output",
                "current_q",
                "current_k",
                "current_v",
                "official_context",
                "final_k",
                "final_v",
            }
            if not required <= set(captures[phase][index]):
                raise RuntimeError(
                    f"T2-1 {phase} attention layer {index} capture incomplete"
                )
    if any(
        captures[phase][index]["autocast_enabled"]
        for phase in captures
        for index in captures[phase]
    ):
        raise RuntimeError(
            "T2-1 final phase unexpectedly enabled autocast at an L2 boundary"
        )

    return model, {
        "captures": captures,
        "mamba_selected": mamba_selected,
        "attention_selected": attention_selected,
    }


def _roles_expected(
    case_id: str,
    model: Any,
    capture: Mapping[str, Any],
    index: int,
) -> tuple[
    dict[str, torch.Tensor] | None,
    dict[str, torch.Tensor],
    dict[str, torch.Tensor] | None,
    dict[str, Any],
    torch.Tensor,
    torch.Tensor,
]:
    spec = CASES[case_id]
    phase = spec["phase"]
    row = capture["captures"][phase][index]
    operation = spec["operation"]
    kind = spec["kind"]
    if kind == "attention_core":
        if phase == "prefill":
            activations = {
                "q": row["current_q"],
                "k": row["current_k"],
                "v": row["current_v"],
            }
            states = None
            ci = {
                **activations,
                "attention_scale": float(model.model.layers[index].self_attn.scaling),
                "operation": operation,
            }
            actual = _oracle_grouped_query_prefill(
                {"operation": operation}, ci, torch.bfloat16
            )
            expected = row["official_context"]
        else:
            activations = {
                "q": row["current_q"],
                "current_k": row["current_k"],
                "current_v": row["current_v"],
            }
            states = {"prior_k": row["prior_k"], "prior_v": row["prior_v"]}
            ci = {
                **activations,
                **states,
                "attention_scale": float(model.model.layers[index].self_attn.scaling),
                "operation": operation,
            }
            actual = _oracle_grouped_query_decode(
                {"operation": operation}, ci, torch.bfloat16
            )
            expected = torch.cat(
                (
                    row["official_context"].reshape(-1),
                    row["final_k"].reshape(-1),
                    row["final_v"].reshape(-1),
                )
            )
        scalars = {
            "attention_scale": float(model.model.layers[index].self_attn.scaling),
            "operation": operation,
        }
        return None, activations, states, scalars, actual, expected
    if kind == "mamba_core":
        kernel = row["scan_kernel"]
        initial = torch.zeros_like(kernel["final_state"], dtype=torch.float32)
        weights = {
            "a": kernel["a"],
            "d_skip": kernel["d_skip"],
            "dt_bias": kernel["dt_bias"],
        }
        activations = {
            "x": kernel["x"],
            "dt": kernel["dt"],
            "b": kernel["b"],
            "c": kernel["c"],
        }
        states = {"initial_state": initial}
        module = model.model.layers[index].mamba
        scalars = {
            "num_groups": int(module.n_groups),
            "chunk_size": int(module.chunk_size),
            "operation": operation,
        }
        actual = persistent_state_output(
            {"operation": operation},
            {**weights, **activations, **states, **scalars},
            torch.bfloat16,
        )
        expected = torch.cat(
            (kernel["output"].reshape(-1), kernel["final_state"].reshape(-1))
        ).to(torch.bfloat16)
        return weights, activations, states, scalars, actual, expected
    if kind == "mamba_module":
        weights = _mamba_weights(model, index)
        activations = {"hidden": row["raw_hidden"]}
        states = (
            None
            if phase == "prefill"
            else {
                "conv_state": row["prior_conv"],
                "recurrent_state": row["prior_recurrent"],
            }
        )
        scalars = _mamba_scalars(model, index, operation)
        ci = {**weights, **activations, **({} if states is None else states), **scalars}
        actual = persistent_state_output({"operation": operation}, ci, torch.bfloat16)
        expected = torch.cat(
            (
                row["module_output"].reshape(-1),
                row["final_conv"].reshape(-1),
                row["final_recurrent"].reshape(-1),
            )
        ).to(torch.bfloat16)
        return weights, activations, states, scalars, actual, expected
    weights = _attention_weights(model, index)
    activations = {"hidden": row["raw_hidden"]}
    states = (
        None
        if phase == "prefill"
        else {"prior_k": row["prior_k"], "prior_v": row["prior_v"]}
    )
    scalars = _attention_scalars(model, index, operation)
    ci = {**weights, **activations, **({} if states is None else states), **scalars}
    actual = pairwise_output({"operation": operation}, ci, torch.bfloat16)
    expected_parts = [row["module_output"].reshape(-1)]
    if phase == "decode":
        expected_parts.extend((row["final_k"].reshape(-1), row["final_v"].reshape(-1)))
    expected = (
        torch.cat(expected_parts).to(torch.bfloat16)
        if phase == "decode"
        else expected_parts[0]
    )
    return weights, activations, states, scalars, actual, expected


def _precision(
    case_id: str,
    weights: dict[str, torch.Tensor] | None,
    activations: dict[str, torch.Tensor],
    states: dict[str, torch.Tensor] | None,
) -> dict[str, Any]:
    roles: dict[str, Mapping[str, torch.Tensor]] = {"activations": activations}
    if weights is not None:
        roles["weights"] = weights
    if states is not None:
        roles["states"] = states
    spec = CASES[case_id]
    result = build_phase_precision_context(
        roles,
        slot=SLOT,
        checkpoint=CHECKPOINT,
        revision=REVISION,
        workload=WORKLOAD,
        phase=spec["phase"],
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
    )
    result["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: _dtype(value) for name, value in sorted(activations.items())
            },
        },
    }
    return result


def _write_package(
    *,
    root: Path,
    case_id: str,
    model: Any,
    capture: Mapping[str, Any],
) -> None:
    spec = CASES[case_id]
    is_mamba = spec["kind"].startswith("mamba")
    selected_layers = (
        capture["mamba_selected"] if is_mamba else capture["attention_selected"]
    )

    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    states_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    precision_contexts: dict[str, dict[str, Any]] = {}
    shared_scalars = None
    for role, index in zip(DEPTH_ROLES, selected_layers, strict=True):
        weights, activations, states, scalars, actual, expected = _roles_expected(
            case_id,
            model,
            capture,
            index,
        )
        parity = _metrics(actual, expected)
        if not parity["pass"]:
            raise RuntimeError(f"T2-1 {case_id} {role} source parity failed: {parity}")
        if shared_scalars is None:
            shared_scalars = scalars
        elif shared_scalars != scalars:
            raise RuntimeError(f"T2-1 {case_id} semantic scalars differ across depths")
        if weights is not None:
            weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        if states is not None:
            states_by_depth[role] = states
        precision_contexts[role] = _precision(case_id, weights, activations, states)

    write_package(
        root / spec["package_id"],
        package_id=spec["package_id"],
        source_id=spec["source_id"],
        family=spec["family"],
        case_id=case_id,
        input_id=spec["input_id"],
        operation=spec["operation"],
        semantic_scalars=shared_scalars,
        weights=weights_by_depth or None,
        activations=activations_by_depth,
        states=states_by_depth or None,
        precision_contexts=precision_contexts,
        input_binding=_input_binding(case_id),
    )


def materialize(
    *,
    data_root: Path,
    checkpoint_cache: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T2-1 panel materialization requires CUDA")
    model, capture = _capture_final_l3(
        data_root=data_root,
        checkpoint_cache=checkpoint_cache,
    )
    for case_id in CASES:
        _write_package(root=asset_root, case_id=case_id, model=model, capture=capture)


def main() -> int:
    return run_capture_cli(
        materialize, data_root=None, checkpoint_cache=None, asset_root=None
    )


if __name__ == "__main__":
    raise SystemExit(main())
