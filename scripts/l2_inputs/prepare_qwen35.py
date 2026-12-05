#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare seven Qwen3.5 L2 source packages.

Execution is source-first.  The final L3 task spec owns checkpoint loading,
the frozen IFEval row, prompt tokenization, prefill, decode-cache creation and
the actual model calls.  Hooks attached to those phase calls jointly capture
all selected L2 boundaries; this script never calls ``model(...)`` and never
constructs a cache itself.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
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

SLOT = "T1-1"
CHECKPOINT = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DATASET_ROWS = 60
PREFILL_META = (
    ROOT
    / "cases/l3/text/instruction_following_qwen_0_8b_prefill/ifeval_official_prefix_60/meta.json"
)
DECODE_META = (
    ROOT
    / "cases/l3/text/instruction_following_qwen_0_8b_decode/ifeval_official_prefix_60/meta.json"
)


WORKLOAD = (
    f"frozen IFEval official prefix-{DATASET_ROWS} instruction-following generation"
)
from kacobench.inputs.l2.materialized_l2 import selected_depth_roles

DEPTH_ROLES = selected_depth_roles(24)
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
        "input_id": "standard_scale",
        "operation": "grouped_query_prefill_core",
        "kind": "attention_core",
        "phase": "prefill",
        "package_id": "qwen_grouped_query_prefill_standard_scale_bf16_v1_panel_v1",
        "source_id": "T1-1:qwen3.5-0.8b:grouped_query_prefill:standard_scale",
    },
    "grouped_query_decode": {
        "family": "pairwise_interaction",
        "input_id": "standard_scale",
        "operation": "grouped_query_decode_core",
        "kind": "attention_core",
        "phase": "decode",
        "package_id": "qwen_grouped_query_decode_standard_scale_bf16_v1_panel_v1",
        "source_id": "T1-1:qwen3.5-0.8b:grouped_query_decode:standard_scale",
    },
    "matrix_state_update": {
        "family": "persistent_state_update",
        "input_id": "matrix_memory_sequence",
        "operation": "matrix_state_update",
        "kind": "delta_core",
        "phase": "prefill",
        "package_id": "qwen35_matrix_state_update_bf16_v1_panel_v1",
        "source_id": "T1-1:qwen-qwen3.5-0.8b:matrix_state_update",
    },
    "matrix_state_mixer_prefill": {
        "family": "persistent_state_update",
        "input_id": "sequence_prefill",
        "operation": "gated_delta_mixer_prefill",
        "kind": "delta_module",
        "phase": "prefill",
        "package_id": "qwen35_matrix_state_mixer_prefill_bf16_v1_panel_v1",
        "source_id": "T1-1:qwen-qwen3.5-0.8b:matrix_state_mixer_prefill",
    },
    "matrix_state_mixer_decode": {
        "family": "persistent_state_update",
        "input_id": "single_token_state_update",
        "operation": "gated_delta_mixer_decode",
        "kind": "delta_module",
        "phase": "decode",
        "package_id": "qwen35_matrix_state_mixer_decode_bf16_v1_panel_v1",
        "source_id": "T1-1:qwen-qwen3.5-0.8b:matrix_state_mixer_decode",
    },
    "output_gated_projected_gqa_prefill": {
        "family": "pairwise_interaction",
        "input_id": "causal_sequence",
        "operation": "output_gated_projected_gqa_prefill",
        "kind": "attention_module",
        "phase": "prefill",
        "package_id": "qwen35_output_gated_projected_gqa_prefill_bf16_v1_panel_v1",
        "source_id": "T1-1:qwen-qwen3.5-0.8b:output_gated_projected_gqa_prefill",
    },
    "output_gated_projected_gqa_decode": {
        "family": "pairwise_interaction",
        "input_id": "single_token",
        "operation": "output_gated_projected_gqa_decode",
        "kind": "attention_module",
        "phase": "decode",
        "package_id": "qwen35_output_gated_projected_gqa_decode_bf16_v1_panel_v1",
        "source_id": "T1-1:qwen-qwen3.5-0.8b:output_gated_projected_gqa_decode",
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
    layer = cache.layers[index]
    return getattr(layer, "keys", None), getattr(layer, "values", None)


def _delta_weights(model: Any, index: int) -> dict[str, torch.Tensor]:
    layer = model.model.layers[index]
    module = layer.linear_attn
    return {
        "norm_weight": _cpu(1.0 + layer.input_layernorm.weight),
        "qkv_weight": _cpu(module.in_proj_qkv.weight),
        "z_weight": _cpu(module.in_proj_z.weight),
        "beta_weight": _cpu(module.in_proj_b.weight),
        "decay_weight": _cpu(module.in_proj_a.weight),
        "conv_weight": _cpu(module.conv1d.weight.squeeze(1)),
        "dt_bias": _cpu(module.dt_bias),
        "a_log": _cpu(module.A_log),
        "gated_norm_weight": _cpu(module.norm.weight),
        "out_weight": _cpu(module.out_proj.weight),
    }


def _attention_weights(model: Any, index: int) -> dict[str, torch.Tensor]:
    layer = model.model.layers[index]
    module = layer.self_attn
    packed = module.q_proj.weight.detach().view(
        module.config.num_attention_heads,
        2,
        module.head_dim,
        -1,
    )
    return {
        "norm_weight": _cpu(1.0 + layer.input_layernorm.weight),
        "q_weight": _cpu(packed[:, 0].reshape(-1, packed.shape[-1])),
        "output_gate_weight": _cpu(packed[:, 1].reshape(-1, packed.shape[-1])),
        "k_weight": _cpu(module.k_proj.weight),
        "v_weight": _cpu(module.v_proj.weight),
        "o_weight": _cpu(module.o_proj.weight),
        "q_norm_weight": _cpu(1.0 + module.q_norm.weight),
        "k_norm_weight": _cpu(1.0 + module.k_norm.weight),
    }


def _delta_scalars(model: Any, index: int, operation: str) -> dict[str, Any]:
    module = model.model.layers[index].linear_attn
    return {
        "key_heads": int(module.num_k_heads),
        "value_heads": int(module.num_v_heads),
        "key_head_dim": int(module.head_k_dim),
        "value_head_dim": int(module.head_v_dim),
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
    kind = CASES[case_id]["kind"]
    if kind == "attention_core":
        if CASES[case_id]["phase"] == "prefill":
            names = {name: f"activations.{name}" for name in ("q", "k", "v")}
        else:
            names = {
                name: f"activations.{name}" for name in ("q", "current_k", "current_v")
            }
            names.update({name: f"states.{name}" for name in ("prior_k", "prior_v")})
        names.update(
            {
                name: f"semantic_scalars.{name}"
                for name in ("attention_scale", "operation")
            }
        )
        return names
    if kind == "delta_core":
        names = {
            name: f"activations.{name}" for name in ("q", "k", "v", "decay", "beta")
        }
        names["initial_state"] = "states.initial_state"
        names["operation"] = "semantic_scalars.operation"
        return names
    if kind == "delta_module":
        names = {
            name: f"weights.{name}"
            for name in (
                "norm_weight",
                "qkv_weight",
                "z_weight",
                "beta_weight",
                "decay_weight",
                "conv_weight",
                "dt_bias",
                "a_log",
                "gated_norm_weight",
                "out_weight",
            )
        }
        names["hidden"] = "activations.hidden"
        if CASES[case_id]["phase"] == "decode":
            names.update(
                {
                    "conv_state": "states.conv_state",
                    "recurrent_state": "states.recurrent_state",
                }
            )
        for name in (
            "key_heads",
            "value_heads",
            "key_head_dim",
            "value_head_dim",
            "norm_eps",
            "operation",
        ):
            names[name] = f"semantic_scalars.{name}"
        return names
    names = {
        name: f"weights.{name}"
        for name in (
            "norm_weight",
            "q_weight",
            "k_weight",
            "v_weight",
            "o_weight",
            "q_norm_weight",
            "k_norm_weight",
            "output_gate_weight",
        )
    }
    names.update(
        {
            "hidden": "activations.hidden",
            "rope_cos": "activations.rope_cos",
            "rope_sin": "activations.rope_sin",
        }
    )
    if CASES[case_id]["phase"] == "decode":
        names.update({"prior_k": "states.prior_k", "prior_v": "states.prior_v"})
    for name in ("heads", "kv_heads", "attention_scale", "norm_eps", "operation"):
        names[name] = f"semantic_scalars.{name}"
    return names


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
        raise RuntimeError(f"final L3 phase differs: {phase}")
    # The production runner wraps the same baseline through this identity
    # timing wrapper.  Invoke it here rather than bypassing the phase ABI.
    return wrapper(baseline), input_for


def _capture_final_l3(
    *, data_root: Path, checkpoint_cache: Path
) -> tuple[Any, dict[str, Any]]:
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    from kacobench.dispatch import load_eval_examples
    from kacobench.evaluation.checkpoint import ModelRecipe
    from kacobench.evaluation.l3.timing_strategies import _l3_task_spec_for
    from transformers.models.qwen3_5 import modeling_qwen3_5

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
            f"T1-1 final attention implementation changed: {model.config._attn_implementation}"
        )

    layers = list(model.model.layers)
    delta_all = [i for i, layer in enumerate(layers) if hasattr(layer, "linear_attn")]
    attention_all = [i for i, layer in enumerate(layers) if hasattr(layer, "self_attn")]
    delta_ranks = selected_eligible_ranks(len(delta_all))
    attention_ranks = selected_eligible_ranks(len(attention_all))
    delta_selected = [delta_all[r] for r in delta_ranks]
    attention_selected = [attention_all[r] for r in attention_ranks]
    selected = set(delta_selected + attention_selected)
    captures: dict[str, dict[int, dict[str, Any]]] = {"prefill": {}, "decode": {}}
    execution = {
        name: {"delta": [], "attention": []}
        for name in ("prefill", "decode_setup", "decode")
    }
    stage = {"name": None, "active_attention": None}
    handles = []
    originals: dict[int, tuple[Callable[..., Any], Callable[..., Any]]] = {}
    original_rope = modeling_qwen3_5.apply_rotary_pos_emb
    original_sdpa = F.scaled_dot_product_attention

    def capture_stage() -> str | None:
        return stage["name"] if stage["name"] in captures else None

    def module_pre(index: int, kind: str):
        def hook(_module, args, kwargs):
            current = stage["name"]
            execution[current][kind].append(
                f"model.layers.{index}.{'linear_attn' if kind == 'delta' else 'self_attn'}"
            )
            wanted = capture_stage()
            if wanted is None or index not in selected:
                return
            hidden = kwargs.get("hidden_states") if kwargs else None
            if hidden is None:
                hidden = args[0]
            row = captures[wanted].setdefault(index, {})
            # This is the architecture module's normalized internal hidden.
            # The frozen projected/mixer L2 boundary begins one level earlier,
            # at the decoder-layer input captured by ``decoder_pre`` below.
            row["normalized_hidden"] = _cpu(hidden)
            row["autocast_enabled"] = bool(torch.is_autocast_enabled("cuda"))
            row["module_output"] = None
            if kind == "delta":
                cache = kwargs.get("cache_params")
                previous = bool(cache is not None and cache.has_previous_state(index))
                row["prior_conv"] = (
                    _cpu(cache.layers[index].conv_states) if previous else None
                )
                row["prior_recurrent"] = (
                    _cpu(cache.layers[index].recurrent_states) if previous else None
                )
            else:
                cos, sin = kwargs["position_embeddings"]
                row["rope_cos"], row["rope_sin"] = _cpu(cos), _cpu(sin)
                prior_k, prior_v = _cache_pair(kwargs.get("past_key_values"), index)
                row["prior_k"] = None if prior_k is None else _cpu(prior_k)
                row["prior_v"] = None if prior_v is None else _cpu(prior_v)
                stage["active_attention"] = index

        return hook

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

    def module_post(index: int, kind: str):
        def hook(_module, _args, kwargs, output):
            wanted = capture_stage()
            if wanted is not None and index in selected:
                row = captures[wanted][index]
                value = output[0] if isinstance(output, tuple) else output
                row["module_output"] = _cpu(value)
                cache = kwargs.get(
                    "cache_params" if kind == "delta" else "past_key_values"
                )
                if cache is None:
                    raise RuntimeError(
                        f"T1-1 {wanted} layer {index} cache boundary missing"
                    )
                layer_cache = cache.layers[index]
                if kind == "delta":
                    row["final_conv"] = _cpu(layer_cache.conv_states)
                    row["final_recurrent"] = _cpu(layer_cache.recurrent_states)
                else:
                    row["final_k"] = _cpu(layer_cache.keys)
                    row["final_v"] = _cpu(layer_cache.values)
            if kind == "attention":
                stage["active_attention"] = None

        return hook

    def v_post(index: int):
        def hook(_module, _args, output):
            wanted = capture_stage()
            if (
                wanted is not None
                and stage["active_attention"] == index
                and index in attention_selected
            ):
                module = layers[index].self_attn
                value = output.view(
                    output.shape[0],
                    output.shape[1],
                    module.config.num_key_value_heads,
                    module.head_dim,
                ).transpose(1, 2)
                captures[wanted][index]["current_v"] = _cpu(value)

        return hook

    def traced_rope(q, k, cos, sin, *args, **kwargs):
        q_out, k_out = original_rope(q, k, cos, sin, *args, **kwargs)
        wanted, index = capture_stage(), stage["active_attention"]
        if wanted is not None and index in attention_selected:
            captures[wanted][index]["prepared_q"] = _cpu(q_out)
            captures[wanted][index]["current_k"] = _cpu(k_out)
        return q_out, k_out

    def traced_sdpa(q, k, v, *args, **kwargs):
        output = original_sdpa(q, k, v, *args, **kwargs)
        wanted, index = capture_stage(), stage["active_attention"]
        if wanted is not None and index in attention_selected:
            captures[wanted][index]["official_context"] = _cpu(output)
        return output

    for index, layer in enumerate(layers):
        kind = "delta" if index in delta_all else "attention"
        module = layer.linear_attn if kind == "delta" else layer.self_attn
        handles.append(
            layer.register_forward_pre_hook(decoder_pre(index), with_kwargs=True)
        )
        handles.append(
            module.register_forward_pre_hook(module_pre(index, kind), with_kwargs=True)
        )
        handles.append(
            module.register_forward_hook(module_post(index, kind), with_kwargs=True)
        )
        if kind == "attention":
            handles.append(module.v_proj.register_forward_hook(v_post(index)))
        elif index in delta_selected:
            originals[index] = (
                module.chunk_gated_delta_rule,
                module.recurrent_gated_delta_rule,
            )

            def wrap(original, *, layer_index=index):
                def call(query, key, value, **kwargs):
                    result = original(query, key, value, **kwargs)
                    wanted = capture_stage()
                    if wanted is not None:
                        captures[wanted][layer_index]["kernel"] = {
                            "q": _cpu(query),
                            "k": _cpu(key),
                            "v": _cpu(value),
                            "g": _cpu(kwargs["g"]),
                            "beta": _cpu(kwargs["beta"]),
                            "initial_state": None
                            if kwargs.get("initial_state") is None
                            else _cpu(kwargs["initial_state"]),
                            "output": _cpu(result[0]),
                            "final_state": None
                            if result[1] is None
                            else _cpu(result[1]),
                        }
                    return result

                return call

            module.chunk_gated_delta_rule = wrap(module.chunk_gated_delta_rule)
            module.recurrent_gated_delta_rule = wrap(module.recurrent_gated_delta_rule)

    modeling_qwen3_5.apply_rotary_pos_emb = traced_rope
    F.scaled_dot_product_attention = traced_sdpa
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
        modeling_qwen3_5.apply_rotary_pos_emb = original_rope
        F.scaled_dot_product_attention = original_sdpa
        for handle in handles:
            handle.remove()
        for index, (chunk, recurrent) in originals.items():
            layers[index].linear_attn.chunk_gated_delta_rule = chunk
            layers[index].linear_attn.recurrent_gated_delta_rule = recurrent

    expected_delta = [f"model.layers.{i}.linear_attn" for i in delta_all]
    expected_attention = [f"model.layers.{i}.self_attn" for i in attention_all]
    for name in execution:
        if execution[name] != {
            "delta": expected_delta,
            "attention": expected_attention,
        }:
            raise RuntimeError(f"T1-1 {name} direct-hook census changed")
    for phase in ("prefill", "decode"):
        if set(captures[phase]) != selected:
            raise RuntimeError(f"T1-1 {phase} capture depth set changed")
        for index in delta_selected:
            required = {
                "raw_hidden",
                "normalized_hidden",
                "module_output",
                "kernel",
                "final_conv",
                "final_recurrent",
            }
            if not required <= set(captures[phase][index]):
                raise RuntimeError(
                    f"T1-1 {phase} delta layer {index} capture incomplete"
                )
        for index in attention_selected:
            required = {
                "raw_hidden",
                "normalized_hidden",
                "module_output",
                "rope_cos",
                "rope_sin",
                "prepared_q",
                "current_k",
                "current_v",
                "official_context",
                "final_k",
                "final_v",
            }
            if not required <= set(captures[phase][index]):
                raise RuntimeError(
                    f"T1-1 {phase} attention layer {index} capture incomplete"
                )
    if any(captures[p][i]["autocast_enabled"] for p in captures for i in captures[p]):
        raise RuntimeError(
            "T1-1 final phase unexpectedly enabled autocast at an L2 boundary"
        )

    return model, {
        "captures": captures,
        "delta_selected": delta_selected,
        "attention_selected": attention_selected,
    }


def _roles_expected(case_id: str, model: Any, capture: Mapping[str, Any], index: int):
    spec = CASES[case_id]
    phase = spec["phase"]
    row = capture["captures"][phase][index]
    operation = spec["operation"]
    kind = spec["kind"]
    if kind == "attention_core":
        if phase == "prefill":
            activations = {
                "q": row["prepared_q"],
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
                "q": row["prepared_q"],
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
        return (
            None,
            activations,
            states,
            {
                "attention_scale": float(model.model.layers[index].self_attn.scaling),
                "operation": operation,
            },
            actual,
            expected,
        )
    if kind == "delta_core":
        kernel = row["kernel"]
        initial = kernel["initial_state"]
        if initial is None:
            q, v = kernel["q"], kernel["v"]
            initial = torch.zeros(
                q.shape[0], q.shape[2], q.shape[-1], v.shape[-1], dtype=torch.float32
            )
        activations = {
            "q": kernel["q"],
            "k": kernel["k"],
            "v": kernel["v"],
            "decay": torch.exp(kernel["g"]),
            "beta": kernel["beta"],
        }
        states = {"initial_state": initial}
        ci = {**activations, **states, "operation": operation}
        actual = persistent_state_output({"operation": operation}, ci, torch.bfloat16)
        expected = torch.cat(
            (kernel["output"].reshape(-1), kernel["final_state"].reshape(-1))
        ).to(torch.bfloat16)
        return None, activations, states, {"operation": operation}, actual, expected
    if kind == "delta_module":
        weights = _delta_weights(model, index)
        activations = {"hidden": row["raw_hidden"]}
        states = (
            None
            if phase == "prefill"
            else {
                "conv_state": row["prior_conv"],
                "recurrent_state": row["prior_recurrent"],
            }
        )
        scalars = _delta_scalars(model, index, operation)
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
    activations = {
        "hidden": row["raw_hidden"],
        "rope_cos": row["rope_cos"],
        "rope_sin": row["rope_sin"],
    }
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


def _precision(case_id: str, weights, activations, states) -> dict[str, Any]:
    roles = {"activations": activations}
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
    selected_layers = (
        capture["delta_selected"]
        if spec["kind"].startswith("delta")
        else capture["attention_selected"]
    )
    weights_by_depth, activations_by_depth, states_by_depth = {}, {}, {}
    precision_contexts = {}
    shared_scalars = None
    for role, index in zip(DEPTH_ROLES, selected_layers, strict=True):
        weights, activations, states, scalars, actual, expected = _roles_expected(
            case_id, model, capture, index
        )
        parity = _metrics(actual, expected)
        if not parity["pass"]:
            raise RuntimeError(f"T1-1 {case_id} {role} source parity failed: {parity}")
        if shared_scalars is None:
            shared_scalars = scalars
        elif shared_scalars != scalars:
            raise RuntimeError(f"T1-1 {case_id} semantic scalars differ across depths")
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


def materialize(*, data_root: Path, checkpoint_cache: Path, asset_root: Path) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T1-1 panel materialization requires CUDA")
    model, capture = _capture_final_l3(
        data_root=data_root, checkpoint_cache=checkpoint_cache
    )
    for case_id in CASES:
        _write_package(root=asset_root, case_id=case_id, model=model, capture=capture)


def main() -> int:
    return run_capture_cli(
        materialize, data_root=None, checkpoint_cache=None, asset_root=None
    )


if __name__ == "__main__":
    raise SystemExit(main())
