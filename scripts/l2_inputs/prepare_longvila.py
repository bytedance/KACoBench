#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare five language-layer L2 packages from one LongVILA generation.

Hooks capture the selected attention and feed-forward layers. The companion
projector script prepares the video-token projection package.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench import dispatch  # noqa: E402
from kacobench.evaluation.checkpoint import ModelRecipe  # noqa: E402
from kacobench.evaluation.l3.l3_eval import l3_eval_spec_for  # noqa: E402
from kacobench.evaluation.l3.longvila_video_formal import (  # noqa: E402
    TASK,
    load_longvila_video_examples,
    prepare_longvila_video_tensors,
)
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    materialization_row_offset,
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    dtype_name as _dtype,
    run_capture_cli,
)


SLOT = "VD1"
CHECKPOINT = "Efficient-Large-Model/qwen2-1.5b-longvila-256f"
REVISION = "4f639d8e2b2d16f70d5b4600b05b33b0c87ead25"
WORKLOAD = "MSR-VTT frozen 48-video captioning panel, 256 frames, greedy generation"
EXPECTED_LAYERS = 28
SELECTED_LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))
DEPTH_ROLES = selected_depth_roles(EXPECTED_LAYERS)
PREFILL_TOKEN_BUDGET = 512

PACKAGE_SPECS = {
    "prefill": {
        "package_id": "longvila_vd1_grouped_query_prefill_standard_scale_fp16_v1_panel_v1",
        "source_id": "VD1:LongVILA-1.5B-256f:grouped_query_prefill:standard_scale",
        "family": "pairwise_interaction",
        "case_id": "grouped_query_prefill",
        "input_id": "standard_scale",
        "operation": "grouped_query_prefill_core",
        "kind": "prefill",
    },
    "decode": {
        "package_id": "longvila_vd1_grouped_query_decode_standard_scale_fp16_v1_panel_v1",
        "source_id": "VD1:LongVILA-1.5B-256f:grouped_query_decode:standard_scale",
        "family": "pairwise_interaction",
        "case_id": "grouped_query_decode",
        "input_id": "standard_scale",
        "operation": "grouped_query_decode_core",
        "kind": "decode",
    },
    "swiglu": {
        "package_id": "longvila_vd1_swiglu_feed_forward_separate_gate_up_fp16_v1_panel_v1",
        "source_id": "VD1:LongVILA-1.5B-256f:swiglu_feed_forward:separate_gate_up",
        "family": "positionwise_channel_transform",
        "case_id": "swiglu_feed_forward",
        "input_id": "separate_gate_up",
        "operation": "swiglu_feed_forward_separate_gate_up",
        "kind": "swiglu",
    },
    "projected_prefill": {
        "package_id": "longvila_vd1_projected_rope_gqa_prefill_separate_qkv_gqa_fp16_v1_panel_v1",
        "source_id": "VD1:LongVILA-1.5B-256f:projected_rope_gqa_prefill:separate_qkv_gqa",
        "family": "pairwise_interaction",
        "case_id": "projected_rope_gqa_prefill",
        "input_id": "separate_qkv_gqa",
        "operation": "projected_rope_separate_qkv_prefill",
        "kind": "projected_prefill",
    },
    "projected_decode": {
        "package_id": "longvila_vd1_projected_rope_gqa_decode_cache_update_separate_qkv_gqa_fp16_v1_panel_v1",
        "source_id": "VD1:LongVILA-1.5B-256f:projected_rope_gqa_decode_cache_update:separate_qkv_gqa",
        "family": "pairwise_interaction",
        "case_id": "projected_rope_gqa_decode_cache_update",
        "input_id": "separate_qkv_gqa",
        "operation": "projected_rope_separate_qkv_decode_cache_update",
        "kind": "projected_decode",
    },
}


def _cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu().contiguous().clone()


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    if left.shape != right.shape:
        raise RuntimeError(
            f"VD1 parity shape differs: {tuple(left.shape)} != {tuple(right.shape)}"
        )
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    actual_finite = bool(left.isfinite().all())
    expected_finite = bool(right.isfinite().all())
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": float(delta.abs().max()),
        "actual_finite": actual_finite,
        "expected_finite": expected_finite,
        "pass": bool(
            actual_finite
            and expected_finite
            and relative_l2 <= 0.08
            and cosine >= 0.995
        ),
    }


def _panel_row_id(meta: Mapping[str, Any], data_root: Path, row_index: int) -> str:
    asset = meta["eval"]["dataset_asset"]
    panel = data_root / asset["dataset_key"] / asset["input"]["relative_path"]
    rows = [json.loads(line) for line in panel.read_text(encoding="utf-8").splitlines()]
    if not 0 <= row_index < len(rows):
        raise RuntimeError("VD1 panel row index is out of range")
    return rows[row_index]["row_id"]


def _cache_tensors(cache: Any, layer_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    keys = getattr(cache, "key_cache", None)
    values = getattr(cache, "value_cache", None)
    if not isinstance(keys, (list, tuple)) or not isinstance(values, (list, tuple)):
        raise RuntimeError("VD1 decode no longer uses the expected DynamicCache state")
    if layer_index >= len(keys) or layer_index >= len(values):
        raise RuntimeError("VD1 selected decode layer has no prior cache")
    key, value = keys[layer_index], values[layer_index]
    if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
        raise RuntimeError("VD1 selected decode cache is not tensor-backed")
    return key, value


def _pin_assets(checkpoint_dir: Path, source_root: Path) -> None:
    from kacobench import asset_paths
    from kacobench.evaluation.l3.longvila_video_formal import (
        MODEL_ID as LONGVILA_MODEL_ID,
        MODEL_REVISION as LONGVILA_MODEL_REVISION,
    )

    asset_paths.pin_hf_snapshot(
        checkpoint_dir, LONGVILA_MODEL_ID, LONGVILA_MODEL_REVISION
    )
    asset_paths.pin_source_cache(source_root, "NVlabs-VILA-36f6adcd")


def _capture_one_final_forward(
    *,
    meta_path: Path,
    repo_root: Path,
    data_root: Path,
    row_index: int,
) -> tuple[Any, dict[Any, dict[str, Any]]]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(meta["model_recipe"])
    if (
        meta.get("slot"),
        recipe.model,
        recipe.revision,
        recipe.dtype,
        (meta.get("parameters") or {}).get("phase"),
    ) != (SLOT, CHECKPOINT, REVISION, "float16", "video_generate"):
        raise RuntimeError("VD1 final L3 identity, precision or phase changed")
    row_id = _panel_row_id(meta, data_root, row_index)
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    spec = l3_eval_spec_for(meta)
    helper = spec.load_helper(recipe, allow_download=False)
    case_input = spec.build_case_input(
        meta, repo_root, device="cuda", allow_download=False
    )
    examples = load_longvila_video_examples(
        meta,
        max_examples=row_index + 1,
        allow_download=False,
    )[TASK]
    example = examples[row_index]
    if str(example["sample_id"]) != row_id:
        raise RuntimeError("VD1 workload loader row order differs")
    current = dict(case_input)
    current.update(
        prepare_longvila_video_tensors(
            example,
            helper,
            case_input,
            device="cuda",
        )
    )
    baseline = spec.make_baseline_fn(case_input=current, ref_dtype=torch.float16)
    model = current["module"]
    layers = list(model.llm.model.layers)
    if (
        len(layers) != EXPECTED_LAYERS
        or tuple(selected_eligible_ranks(len(layers))) != SELECTED_LAYERS
    ):
        raise RuntimeError("VD1 eligible language-module census changed")
    parameter_dtypes = sorted({_dtype(value) for value in model.parameters()})
    if parameter_dtypes != ["float16"]:
        raise RuntimeError(f"VD1 parameter precision changed: {parameter_dtypes}")

    captures: dict[Any, dict[str, Any]] = {index: {} for index in SELECTED_LAYERS}
    captures["projector"] = {}
    layer_inputs: dict[int, dict[str, torch.Tensor]] = {
        index: {} for index in SELECTED_LAYERS
    }
    phase_counts = {"prefill": [0] * EXPECTED_LAYERS, "decode": [0] * EXPECTED_LAYERS}
    active: dict[str, Any] = {"layer": None, "phase": None, "capture": False}
    handles = []

    def input_norm_pre(index: int):
        def hook(_module, args):
            hidden = args[0]
            phase = "prefill" if hidden.shape[1] > 1 else "decode"
            if (
                index in SELECTED_LAYERS
                and phase not in captures[index]
                and phase not in layer_inputs[index]
            ):
                limit = PREFILL_TOKEN_BUDGET if phase == "prefill" else hidden.shape[1]
                layer_inputs[index][phase] = _cpu(hidden[:, :limit])

        return hook

    def attention_pre(index: int):
        def hook(_module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError("VD1 attention hidden-state boundary changed")
            phase = "prefill" if hidden.shape[1] > 1 else "decode"
            phase_counts[phase][index] += 1
            capture = index in SELECTED_LAYERS and phase not in captures[index]
            if capture:
                if phase not in layer_inputs[index]:
                    raise RuntimeError("VD1 pre-RMSNorm hidden capture is missing")
                row: dict[str, Any] = {"hidden": layer_inputs[index].pop(phase)}
                if phase == "decode":
                    prior_k, prior_v = _cache_tensors(
                        kwargs.get("past_key_value"), index
                    )
                    row["prior_k"] = _cpu(prior_k)
                    row["prior_v"] = _cpu(prior_v)
                captures[index][phase] = row
            active.update(layer=index, phase=phase, capture=capture)

        return hook

    def attention_post(_index: int):
        def hook(_module, _args, _kwargs, output):
            index, phase = active.get("layer"), active.get("phase")
            if active.get("capture") and index in SELECTED_LAYERS:
                branch = output[0] if isinstance(output, tuple) else output
                if not isinstance(branch, torch.Tensor):
                    raise RuntimeError("VD1 attention branch output boundary changed")
                limit = PREFILL_TOKEN_BUDGET if phase == "prefill" else branch.shape[1]
                captures[index][phase]["official_branch_output"] = _cpu(
                    branch[:, :limit]
                )
            active.update(layer=None, phase=None, capture=False)

        return hook

    def v_post(index: int):
        def hook(_module, _args, output):
            if active.get("capture") and active.get("layer") == index:
                attention = layers[index].self_attn
                value = output.view(
                    output.shape[0],
                    output.shape[1],
                    attention.num_key_value_heads,
                    attention.head_dim,
                ).transpose(1, 2)
                phase = active["phase"]
                captures[index][phase]["v"] = _cpu(
                    value[:, :, :PREFILL_TOKEN_BUDGET] if phase == "prefill" else value
                )

        return hook

    def mlp_pre(index: int):
        def hook(_module, args):
            hidden = args[0]
            if (
                index in SELECTED_LAYERS
                and hidden.shape[1] > 1
                and "mlp" not in captures[index]
            ):
                captures[index]["mlp"] = {"x": _cpu(hidden[:, :PREFILL_TOKEN_BUDGET])}

        return hook

    def mlp_post(index: int):
        def hook(_module, args, output):
            if index in SELECTED_LAYERS and args[0].shape[1] > 1:
                row = captures[index].get("mlp")
                if row is not None and "official_output" not in row:
                    row["official_output"] = _cpu(output[:, :PREFILL_TOKEN_BUDGET])

        return hook

    def projector_pre(_module, args):
        if captures["projector"]:
            raise RuntimeError("VD1 multimodal projector executed more than once")
        if len(args) != 1 or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("VD1 multimodal projector input boundary changed")
        captures["projector"]["tokens"] = _cpu(args[0])

    def projector_post(_module, _args, output):
        if not isinstance(output, torch.Tensor):
            raise RuntimeError("VD1 multimodal projector output boundary changed")
        captures["projector"]["official_output"] = _cpu(output)

    for index, layer in enumerate(layers):
        handles.append(
            layer.input_layernorm.register_forward_pre_hook(input_norm_pre(index))
        )
        handles.append(
            layer.self_attn.register_forward_pre_hook(
                attention_pre(index), with_kwargs=True
            )
        )
        handles.append(
            layer.self_attn.register_forward_hook(
                attention_post(index), with_kwargs=True
            )
        )
        handles.append(layer.self_attn.v_proj.register_forward_hook(v_post(index)))
        handles.append(layer.mlp.register_forward_pre_hook(mlp_pre(index)))
        handles.append(layer.mlp.register_forward_hook(mlp_post(index)))
    handles.append(model.mm_projector.register_forward_pre_hook(projector_pre))
    handles.append(model.mm_projector.register_forward_hook(projector_post))

    from transformers.models.qwen2 import modeling_qwen2

    original_rope = modeling_qwen2.apply_rotary_pos_emb
    original_sdpa = F.scaled_dot_product_attention

    def traced_rope(q, k, cos, sin, *args, **kwargs):
        q_out, k_out = original_rope(q, k, cos, sin, *args, **kwargs)
        index, phase = active.get("layer"), active.get("phase")
        if active.get("capture") and index in SELECTED_LAYERS:
            limit = PREFILL_TOKEN_BUDGET if phase == "prefill" else q_out.shape[2]
            captures[index][phase]["q"] = _cpu(q_out[:, :, :limit])
            captures[index][phase]["current_k"] = _cpu(k_out[:, :, :limit])
            rope_cos = cos[0] if cos.ndim == 3 and cos.shape[0] == 1 else cos
            rope_sin = sin[0] if sin.ndim == 3 and sin.shape[0] == 1 else sin
            if rope_cos.ndim != 2 or rope_sin.ndim != 2:
                raise RuntimeError(
                    "VD1 rotary table boundary changed: "
                    f"{tuple(cos.shape)}/{tuple(sin.shape)}"
                )
            captures[index][phase]["rope_cos"] = _cpu(rope_cos[:limit])
            captures[index][phase]["rope_sin"] = _cpu(rope_sin[:limit])
        return q_out, k_out

    def traced_sdpa(q, k, v, *args, **kwargs):
        output = original_sdpa(q, k, v, *args, **kwargs)
        index, phase = active.get("layer"), active.get("phase")
        if active.get("capture") and index in SELECTED_LAYERS:
            limit = PREFILL_TOKEN_BUDGET if phase == "prefill" else output.shape[2]
            captures[index][phase]["official_context"] = _cpu(output[:, :, :limit])
        return output

    outer_autocast = bool(torch.is_autocast_enabled("cuda"))
    forward_calls = 0
    modeling_qwen2.apply_rotary_pos_emb = traced_rope
    F.scaled_dot_product_attention = traced_sdpa
    try:
        with torch.inference_mode():
            forward_calls += 1
            baseline(current)
        torch.cuda.synchronize()
    finally:
        modeling_qwen2.apply_rotary_pos_emb = original_rope
        F.scaled_dot_product_attention = original_sdpa
        for handle in handles:
            handle.remove()
    if outer_autocast or forward_calls != 1:
        raise RuntimeError(
            "VD1 materializer did not execute exactly one outer non-autocast L3 forward"
        )
    if phase_counts["prefill"] != [1] * EXPECTED_LAYERS:
        raise RuntimeError(f"VD1 prefill census changed: {phase_counts['prefill']}")
    if len(set(phase_counts["decode"])) != 1 or phase_counts["decode"][0] < 1:
        raise RuntimeError(f"VD1 decode census changed: {phase_counts['decode']}")
    for index in SELECTED_LAYERS:
        if set(captures[index]) != {"prefill", "decode", "mlp"}:
            raise RuntimeError(f"VD1 selected layer {index} capture is incomplete")
        if set(captures[index]["prefill"]) < {
            "hidden",
            "q",
            "current_k",
            "v",
            "rope_cos",
            "rope_sin",
            "official_context",
            "official_branch_output",
        }:
            raise RuntimeError(
                f"VD1 selected layer {index} prefill capture is incomplete"
            )
        if set(captures[index]["decode"]) < {
            "hidden",
            "q",
            "current_k",
            "v",
            "rope_cos",
            "rope_sin",
            "prior_k",
            "prior_v",
            "official_context",
            "official_branch_output",
        }:
            raise RuntimeError(
                f"VD1 selected layer {index} decode capture is incomplete"
            )
    if set(captures["projector"]) != {"tokens", "official_output"}:
        raise RuntimeError("VD1 multimodal projector capture is incomplete")
    return model, captures


def _precision_context(
    *,
    phase: str,
    activations: Mapping[str, torch.Tensor],
    weights: Mapping[str, torch.Tensor] | None = None,
    states: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    roles: dict[str, Mapping[str, torch.Tensor]] = {"activations": activations}
    if weights is not None:
        roles["weights"] = weights
    if states is not None:
        roles["states"] = states
    precision = build_phase_precision_context(
        roles,
        slot=SLOT,
        checkpoint=CHECKPOINT,
        revision=REVISION,
        workload=WORKLOAD,
        phase=phase,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    precision["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: _dtype(value) for name, value in activations.items()
            }
        }
    }
    return precision


def _semantic_scalars(spec: Mapping[str, Any], layer: Any) -> dict[str, Any]:
    kind = spec["kind"]
    return {
        "operation": spec["operation"],
        **(
            {"attention_scale": 128**-0.5}
            if kind in {"prefill", "decode", "projected_prefill", "projected_decode"}
            else {}
        ),
        **(
            {
                "heads": int(layer.self_attn.num_heads),
                "kv_heads": int(layer.self_attn.num_key_value_heads),
                "norm_eps": float(layer.input_layernorm.variance_epsilon),
            }
            if kind in {"projected_prefill", "projected_decode"}
            else {}
        ),
    }


def _build_package(
    *,
    package: Path,
    spec: Mapping[str, Any],
    model: Any,
    captures: Mapping[int, Mapping[str, Any]],
) -> None:
    kind = str(spec["kind"])
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    projected = kind in {"projected_prefill", "projected_decode"}
    weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if kind == "swiglu" or projected else None
    )
    states_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if kind in {"decode", "projected_decode"} else None
    )
    precision_by_depth: dict[str, dict[str, Any]] = {}
    parity_rows = []
    for role, layer_index in zip(DEPTH_ROLES, SELECTED_LAYERS, strict=True):
        layer = model.llm.model.layers[layer_index]
        if kind == "prefill":
            capture = captures[layer_index]["prefill"]
            activations = {
                "q": capture["q"],
                "k": capture["current_k"],
                "v": capture["v"],
            }
            states = None
            weights = None
            expected = capture["official_context"].to("cuda")
        elif kind == "decode":
            capture = captures[layer_index]["decode"]
            activations = {
                "q": capture["q"],
                "current_k": capture["current_k"],
                "current_v": capture["v"],
            }
            states = {"prior_k": capture["prior_k"], "prior_v": capture["prior_v"]}
            weights = None
            expected = torch.cat(
                (
                    capture["official_context"].reshape(-1),
                    torch.cat(
                        (capture["prior_k"], capture["current_k"]), dim=2
                    ).reshape(-1),
                    torch.cat((capture["prior_v"], capture["v"]), dim=2).reshape(-1),
                )
            ).to("cuda")
        elif kind == "swiglu":
            capture = captures[layer_index]["mlp"]
            activations = {"x": capture["x"]}
            states = None
            mlp = layer.mlp
            if any(
                module.bias is not None
                for module in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
            ):
                raise RuntimeError("VD1 SwiGLU projections gained bias")
            weights = {
                "gate_weight": _cpu(mlp.gate_proj.weight),
                "up_weight": _cpu(mlp.up_proj.weight),
                "out_weight": _cpu(mlp.down_proj.weight),
            }
            expected = capture["official_output"].to("cuda")
        else:
            phase = "prefill" if kind == "projected_prefill" else "decode"
            capture = captures[layer_index][phase]
            attention = layer.self_attn
            activations = {
                "hidden": capture["hidden"],
                "rope_cos": capture["rope_cos"],
                "rope_sin": capture["rope_sin"],
            }
            weights = {
                "norm_weight": _cpu(layer.input_layernorm.weight),
                "q_weight": _cpu(attention.q_proj.weight),
                "k_weight": _cpu(attention.k_proj.weight),
                "v_weight": _cpu(attention.v_proj.weight),
                "o_weight": _cpu(attention.o_proj.weight),
                "q_bias": _cpu(attention.q_proj.bias),
                "k_bias": _cpu(attention.k_proj.bias),
                "v_bias": _cpu(attention.v_proj.bias),
            }
            if attention.o_proj.bias is not None:
                weights["o_bias"] = _cpu(attention.o_proj.bias)
            if kind == "projected_decode":
                states = {
                    "prior_k": capture["prior_k"],
                    "prior_v": capture["prior_v"],
                }
                expected = torch.cat(
                    (
                        capture["official_branch_output"].reshape(-1),
                        torch.cat(
                            (capture["prior_k"], capture["current_k"]), dim=2
                        ).reshape(-1),
                        torch.cat((capture["prior_v"], capture["v"]), dim=2).reshape(
                            -1
                        ),
                    )
                ).to("cuda")
            else:
                states = None
                expected = capture["official_branch_output"].to("cuda")
        activations_by_depth[role] = activations
        if weights_by_depth is not None:
            assert weights is not None
            weights_by_depth[role] = weights
        if states_by_depth is not None:
            assert states is not None
            states_by_depth[role] = states

        actual = {
            **{name: value.to("cuda") for name, value in activations.items()},
            **({name: value.to("cuda") for name, value in (weights or {}).items()}),
            **({name: value.to("cuda") for name, value in (states or {}).items()}),
            **_semantic_scalars(spec, layer),
        }
        case_meta = json.loads(
            (
                ROOT
                / "cases"
                / "l2"
                / spec["family"]
                / spec["case_id"]
                / spec["input_id"]
                / "meta.json"
            ).read_text(encoding="utf-8")
        )
        source_meta = copy.deepcopy(case_meta)
        source_meta["reference_dtype"] = "fp16"
        predicted = dispatch.torch_ref(source_meta, actual)
        parity = _similarity(predicted, expected)
        parity_rows.append(
            {"depth_role": role, "model_layer_index": layer_index, **parity}
        )
        precision_by_depth[role] = _precision_context(
            phase=f"video_generate.{kind}",
            activations=activations,
            weights=weights,
            states=states,
        )

    if not all(row["pass"] for row in parity_rows):
        raise RuntimeError(
            f"VD1 {spec['case_id']}/{spec['input_id']} official parity failed: {parity_rows}"
        )

    write_package(
        package,
        package_id=spec["package_id"],
        source_id=spec["source_id"],
        family=spec["family"],
        case_id=spec["case_id"],
        input_id=spec["input_id"],
        operation=spec["operation"],
        semantic_scalars=_semantic_scalars(spec, model.llm.model.layers[0]),
        weights=weights_by_depth,
        activations=activations_by_depth,
        states=states_by_depth,
        precision_contexts=precision_by_depth,
    )


def materialize(
    *,
    meta: Path,
    repo_root: Path,
    data_root: Path,
    asset_root: Path,
    checkpoint_dir: Path,
    source_root: Path,
) -> None:
    _pin_assets(checkpoint_dir, source_root)
    if not torch.cuda.is_available():
        raise SystemExit("VD1 L2 panel capture requires CUDA")
    model, captures = _capture_one_final_forward(
        meta_path=meta,
        repo_root=repo_root,
        data_root=data_root,
        row_index=materialization_row_offset(),
    )
    attention = model.llm.model.layers[0].self_attn
    projection_biases = {
        "q": attention.q_proj.bias is not None,
        "k": attention.k_proj.bias is not None,
        "v": attention.v_proj.bias is not None,
        "o": attention.o_proj.bias is not None,
    }
    projector = model.mm_projector.layers
    projector_biases = {
        "in": projector[2].bias is not None,
        "out": projector[4].bias is not None,
    }
    if projection_biases != {"q": True, "k": True, "v": True, "o": False}:
        raise RuntimeError(
            f"VD1 attention projection bias topology changed: {projection_biases}"
        )
    if projector_biases != {"in": True, "out": True}:
        raise RuntimeError(f"VD1 projector bias topology changed: {projector_biases}")

    for spec in PACKAGE_SPECS.values():
        _build_package(
            package=asset_root / str(spec["package_id"]),
            spec=spec,
            model=model,
            captures=captures,
        )


def main() -> int:
    return run_capture_cli(
        materialize,
        meta=None,
        repo_root=None,
        data_root=None,
        asset_root=None,
        checkpoint_dir=None,
        source_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
