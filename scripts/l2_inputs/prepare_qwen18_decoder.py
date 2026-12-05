#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare Qwen-1.8B projected-attention and complete-decoder L2 inputs.

The script uses the final L3 loader, frozen CNN/DailyMail workload and generation
baseline.  Exactly one final generation is executed for each frozen short,
medium and long geometry.  Block hooks jointly capture projected-attention and
complete-layer prefill/decode boundaries at decoder layers 0/12/23.
"""

from __future__ import annotations

from collections import Counter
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

from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_qwen_decoder import (  # noqa: E402
    qwen18_decoder_layer_output,
)
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    dtype_name as _dtype,
    run_capture_cli,
)

SLOT = "T3-2"
GEOMETRIES = ("short", "medium", "long")
CHECKPOINT = "Qwen/Qwen-1_8B"
REVISION = "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
WORKLOAD = "CNN/DailyMail 3.0.0 test stratified 512 greedy summarization"
EXPECTED_LAYERS = 24
DEPTH_ROLES = selected_depth_roles(EXPECTED_LAYERS)
LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))


def _clone_pair(value: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise RuntimeError(f"Qwen cache entry changed: {type(value).__name__}")
    key, val = value
    if not isinstance(key, torch.Tensor) or not isinstance(val, torch.Tensor):
        raise RuntimeError("Qwen cache entry is no longer a tensor pair")
    return key.detach().clone(), val.detach().clone()


def _rope_pair(value: Any, *, query_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(value, (tuple, list)) or len(value) != 1:
        raise RuntimeError(
            "Qwen final route emitted unexpected dynamic-NTK RoPE groups"
        )
    pair = value[0]
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise RuntimeError("Qwen RoPE group is not a cos/sin pair")
    cos, sin = pair
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        raise RuntimeError("Qwen RoPE values are not tensors")
    cos = cos[:, -query_length:, :, :].detach().clone()
    sin = sin[:, -query_length:, :, :].detach().clone()
    return cos, sin


def _weights(block: Any) -> dict[str, torch.Tensor]:
    attention = block.attn
    mlp = block.mlp
    if attention.c_proj.bias is not None:
        raise RuntimeError("Qwen attention output projection gained bias")
    if any(module.bias is not None for module in (mlp.w1, mlp.w2, mlp.c_proj)):
        raise RuntimeError("Qwen SwiGLU projections gained bias")
    if attention.c_attn.bias is None:
        raise RuntimeError("Qwen packed QKV projection lost its checkpoint bias")
    return {
        "norm1_weight": block.ln_1.weight.detach(),
        "packed_qkv_weight": attention.c_attn.weight.detach(),
        "packed_qkv_bias": attention.c_attn.bias.detach(),
        "attention_out_weight": attention.c_proj.weight.detach(),
        "norm2_weight": block.ln_2.weight.detach(),
        "w1_weight": mlp.w1.weight.detach(),
        "w2_weight": mlp.w2.weight.detach(),
        "ffn_out_weight": mlp.c_proj.weight.detach(),
    }


def _official_cache_for_oracle(
    pair: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    key, value = pair
    # Qwen-1.8B stores [B, S, H, D]; the frozen L2 ABI uses [B, H, S, D].
    return key.transpose(1, 2).contiguous(), value.transpose(1, 2).contiguous()


def _capture_one_final_l3_forward(
    *,
    model: Any,
    baseline: Any,
    case_input: dict[str, Any],
    tokenizer: Any,
    example: Mapping[str, Any],
) -> dict[str, Any]:
    execution_counts: Counter[int] = Counter()
    execution_prefix: list[int] = []
    captures: dict[int, list[dict[str, Any]]] = {index: [] for index in LAYERS}
    handles = []

    for index, block in enumerate(model.transformer.h):

        def pre_hook(_module, args, kwargs, *, layer_index=index):
            execution_counts[layer_index] += 1
            if len(execution_prefix) < 2 * len(model.transformer.h):
                execution_prefix.append(layer_index)
            if layer_index not in captures or len(captures[layer_index]) >= 2:
                return
            hidden = kwargs.get("hidden_states") if kwargs else None
            if hidden is None:
                hidden = args[0]
            rotary = kwargs.get("rotary_pos_emb_list") if kwargs else None
            if rotary is None and len(args) > 1:
                rotary = args[1]
            prior = kwargs.get("layer_past") if kwargs else None
            if prior is None and len(args) > 2:
                prior = args[2]
            captures[layer_index].append(
                {
                    "hidden": hidden.detach().clone(),
                    "rope": _rope_pair(rotary, query_length=int(hidden.shape[1])),
                    "prior_cache": _clone_pair(prior),
                    "autocast_enabled": bool(torch.is_autocast_enabled()),
                }
            )

        def post_hook(_module, _args, _kwargs, output, *, layer_index=index):
            call_number = execution_counts[layer_index]
            if layer_index not in captures or call_number > 2:
                return
            if not isinstance(output, (tuple, list)) or len(output) < 2:
                raise RuntimeError("Qwen block output lost hidden/cache tuple")
            record = captures[layer_index][call_number - 1]
            record["output_hidden"] = output[0].detach().clone()
            record["present_cache"] = _clone_pair(output[1])

        handles.append(block.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(block.register_forward_hook(post_hook, with_kwargs=True))
        if index in captures:

            def attention_post(
                _module,
                _args,
                _kwargs,
                output,
                *,
                layer_index=index,
            ):
                call_number = execution_counts[layer_index]
                if call_number > 2:
                    return
                if not isinstance(output, (tuple, list)) or len(output) < 2:
                    raise RuntimeError("Qwen attention output lost branch/cache tuple")
                record = captures[layer_index][call_number - 1]
                record["attention_output"] = output[0].detach().clone()
                record["attention_present_cache"] = _clone_pair(output[1])

            handles.append(
                block.attn.register_forward_hook(attention_post, with_kwargs=True)
            )

    try:
        # This is the exact model-side portion used by
        # _eval_frozen_text_generation_accuracy.  The trusted ROUGE reducer is
        # intentionally not invoked: it is downstream of the phase forward,
        # reads references, and has no bearing on L2 boundary capture.
        from kacobench.evaluation.checkpoint import ensure_generation_pad_token
        from kacobench.evaluation.l3.l3_eval import _eval_generate

        ensure_generation_pad_token(tokenizer)
        tokenizer.padding_side = "left"
        encoded = tokenizer([example["prompt"]], return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to("cuda")
        attention_mask = encoded["attention_mask"].to("cuda")
        with torch.inference_mode():
            _eval_generate(
                baseline,
                case_input,
                input_ids,
                attention_mask,
            )
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()

    if sorted(execution_counts) != list(range(len(model.transformer.h))):
        raise RuntimeError("final Qwen generation did not execute every decoder block")
    if any(execution_counts[index] < 2 for index in range(len(model.transformer.h))):
        raise RuntimeError(
            "final Qwen generation did not reach a first cached decode step"
        )
    expected_prefix = list(range(len(model.transformer.h))) * 2
    if execution_prefix != expected_prefix:
        raise RuntimeError("Qwen eligible-module execution order changed")

    return {"_captures": captures}


def _package_specs() -> list[dict[str, Any]]:
    specs = [
        {
            "package_id": "qwen18_t3_2_projected_rope_gqa_prefill_packed_qkv_mha_bf16_v2_panel_v1",
            "source_id": "T3-2:Qwen-Qwen-1_8B:projected_rope_gqa_prefill:packed_qkv_mha",
            "family": "pairwise_interaction",
            "case_id": "projected_rope_gqa_prefill",
            "input_id": "packed_qkv_mha",
            "operation": "projected_rope_packed_qkv_prefill",
            "kind": "projected",
            "phase": "prefill",
            "geometry": "medium",
        },
        {
            "package_id": "qwen18_t3_2_projected_rope_gqa_decode_cache_update_packed_qkv_mha_bf16_v2_panel_v1",
            "source_id": "T3-2:Qwen-Qwen-1_8B:projected_rope_gqa_decode_cache_update:packed_qkv_mha",
            "family": "pairwise_interaction",
            "case_id": "projected_rope_gqa_decode_cache_update",
            "input_id": "packed_qkv_mha",
            "operation": "projected_rope_packed_qkv_decode_cache_update",
            "kind": "projected",
            "phase": "decode",
            "geometry": "medium",
        },
    ]
    for geometry in GEOMETRIES:
        specs.extend(
            (
                {
                    "package_id": f"qwen18_t3_2_decoder_layer_prefill_{geometry}_bf16_v1_panel_v1",
                    "source_id": f"T3-2:Qwen-Qwen-1_8B:decoder_layer_prefill:{geometry}_prefill_geometry",
                    "family": "composite_blocks",
                    "case_id": "decoder_layer_prefill",
                    "input_id": f"{geometry}_prefill_geometry",
                    "operation": "qwen18_decoder_layer_prefill",
                    "kind": "composite",
                    "phase": "prefill",
                    "geometry": geometry,
                },
                {
                    "package_id": f"qwen18_t3_2_decoder_layer_decode_{geometry}_bf16_v1_panel_v1",
                    "source_id": f"T3-2:Qwen-Qwen-1_8B:decoder_layer_decode:{geometry}_context_decode",
                    "family": "composite_blocks",
                    "case_id": "decoder_layer_decode",
                    "input_id": f"{geometry}_context_decode",
                    "operation": "qwen18_decoder_layer_decode_cache_update",
                    "kind": "composite",
                    "phase": "decode",
                    "geometry": geometry,
                },
            )
        )
    return specs


PACKAGE_SPECS = _package_specs()


def _cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu().contiguous().clone()


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1).cpu()
    right = expected.detach().float().reshape(-1).cpu()
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": float(delta.abs().max()),
        "pass": bool(relative_l2 <= 0.08 and cosine >= 0.995),
    }


def _rope_activations(call: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    cos, sin = call["rope"]
    return {
        "hidden": _cpu(call["hidden"]),
        "rope_cos": _cpu(cos.squeeze(0).squeeze(1)),
        "rope_sin": _cpu(sin.squeeze(0).squeeze(1)),
    }


def _projected_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    block = model.transformer.h[layer_index]
    values = _weights(block)
    return {
        "norm_weight": _cpu(values["norm1_weight"]),
        "packed_qkv_weight": _cpu(values["packed_qkv_weight"]),
        "packed_qkv_bias": _cpu(values["packed_qkv_bias"]),
        "o_weight": _cpu(values["attention_out_weight"]),
    }


def _composite_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    return {
        name: _cpu(value)
        for name, value in _weights(model.transformer.h[layer_index]).items()
    }


def _states(call: Mapping[str, Any], *, phase: str) -> dict[str, torch.Tensor] | None:
    if phase == "prefill":
        return None
    prior = call["prior_cache"]
    if prior is None:
        raise RuntimeError("Qwen decode boundary lacks a real prior cache")
    key, value = _official_cache_for_oracle(prior)
    return {"prior_k": _cpu(key), "prior_v": _cpu(value)}


def _scalars(spec: Mapping[str, Any], model: Any, layer_index: int) -> dict[str, Any]:
    block = model.transformer.h[layer_index]
    result = {
        "heads": int(block.attn.num_heads),
        "attention_scale": float(block.attn.head_dim**-0.5),
        "norm_eps": float(block.ln_1.eps),
        "operation": spec["operation"],
    }
    if spec["kind"] == "projected":
        result["kv_heads"] = int(block.attn.num_heads)
    return result


def _case_input(
    spec: Mapping[str, Any],
    *,
    weights: Mapping[str, torch.Tensor],
    activations: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None,
    scalars: Mapping[str, Any],
) -> dict[str, Any]:
    result = {**weights, **activations, **scalars}
    if states:
        result.update(states)
    return result


def _official_expected(
    spec: Mapping[str, Any], call: Mapping[str, Any]
) -> torch.Tensor:
    if spec["kind"] == "projected":
        output = call["attention_output"]
    else:
        output = call["output_hidden"]
    if spec["phase"] == "prefill":
        return output
    present = call[
        "attention_present_cache" if spec["kind"] == "projected" else "present_cache"
    ]
    if present is None:
        raise RuntimeError("Qwen decode boundary lacks an updated cache")
    key, value = _official_cache_for_oracle(present)
    return torch.cat((output.reshape(-1), key.reshape(-1), value.reshape(-1)))


def _input_binding(spec: Mapping[str, Any]) -> dict[str, str]:
    if spec["kind"] == "projected":
        names = ("norm_weight", "packed_qkv_weight", "packed_qkv_bias", "o_weight")
    else:
        names = (
            "norm1_weight",
            "packed_qkv_weight",
            "packed_qkv_bias",
            "attention_out_weight",
            "norm2_weight",
            "w1_weight",
            "w2_weight",
            "ffn_out_weight",
        )
    binding = {name: f"weights.{name}" for name in names}
    binding.update(
        {
            "hidden": "activations.hidden",
            "rope_cos": "activations.rope_cos",
            "rope_sin": "activations.rope_sin",
        }
    )
    if spec["phase"] == "decode":
        binding.update({"prior_k": "states.prior_k", "prior_v": "states.prior_v"})
    scalar_names = ["heads", "attention_scale", "norm_eps", "operation"]
    if spec["kind"] == "projected":
        scalar_names.append("kv_heads")
    binding.update({name: f"semantic_scalars.{name}" for name in scalar_names})
    return binding


def _write_package(
    *,
    spec: Mapping[str, Any],
    package: Path,
    model: Any,
    captures: Mapping[str, Mapping[str, Any]],
) -> None:
    geometry = str(spec["geometry"])
    phase = str(spec["phase"])
    call_index = 0 if phase == "prefill" else 1
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    states_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if phase == "decode" else None
    )
    precision_contexts: dict[str, dict[str, Any]] = {}
    for role, layer_index in zip(DEPTH_ROLES, LAYERS, strict=True):
        call = captures[geometry]["_captures"][layer_index][call_index]
        weights = (
            _projected_weights(model, layer_index)
            if spec["kind"] == "projected"
            else _composite_weights(model, layer_index)
        )
        activations = _rope_activations(call)
        states = _states(call, phase=phase)
        scalars = _scalars(spec, model, layer_index)
        ci = _case_input(
            spec,
            weights=weights,
            activations=activations,
            states=states,
            scalars=scalars,
        )
        predicted = (
            pairwise_output({"operation": spec["operation"]}, ci, torch.bfloat16)
            if spec["kind"] == "projected"
            else qwen18_decoder_layer_output(
                {"operation": spec["operation"]},
                ci,
                torch.bfloat16,
            )
        )
        expected = _official_expected(spec, call)
        parity = _similarity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"T3-2 {spec['case_id']}/{spec['input_id']}/{role} parity failed: {parity}"
            )
        weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        if states_by_depth is not None:
            assert states is not None
            states_by_depth[role] = states
        precision_roles: dict[str, Mapping[str, torch.Tensor]] = {
            "weights": weights,
            "activations": activations,
        }
        if states:
            precision_roles["states"] = states
        precision = build_phase_precision_context(
            precision_roles,
            slot=SLOT,
            checkpoint=CHECKPOINT,
            revision=REVISION,
            workload=WORKLOAD,
            phase=f"joint.{phase}",
            autocast_enabled=False,
            autocast_device_type="cuda",
            autocast_dtype=None,
        )
        precision["activation_directions"] = {
            "boundary_inputs": {
                "tensor_dtypes": {
                    name: _dtype(value) for name, value in activations.items()
                },
            },
        }
        precision_contexts[role] = precision

    write_package(
        package,
        package_id=spec["package_id"],
        source_id=spec["source_id"],
        family=spec["family"],
        case_id=spec["case_id"],
        input_id=spec["input_id"],
        operation=spec["operation"],
        semantic_scalars=_scalars(spec, model, LAYERS[0]),
        weights=weights_by_depth,
        activations=activations_by_depth,
        states=states_by_depth,
        precision_contexts=precision_contexts,
        input_binding=_input_binding(spec),
    )


def materialize(
    *,
    meta: Path,
    repo_root: Path,
    data_root: Path,
    checkpoint_cache: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T3-2 review materialization requires CUDA")
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)

    from kacobench.evaluation.checkpoint import ModelRecipe
    from kacobench.evaluation.l3.frozen_text_generation import (
        load_eval_examples_from_meta,
    )
    from kacobench.evaluation.l3.l3_eval import l3_eval_spec_for
    from scripts.l2_inputs.qwen18_common import bucket_geometry_distribution

    case_meta = json.loads(meta.read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(case_meta["model_recipe"])
    spec = l3_eval_spec_for(case_meta)
    tokenizer = spec.load_helper(recipe, allow_download=False)
    case_input = spec.build_case_input(
        case_meta,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    model = case_input["module"]
    if len(model.transformer.h) != EXPECTED_LAYERS:
        raise RuntimeError("T3-2 final Qwen layer count changed")
    baseline = spec.make_baseline_fn(
        case_input=case_input, ref_dtype=case_input["_dtype"]
    )
    examples = load_eval_examples_from_meta(case_meta, max_examples=None)[
        "frozen_text_generation"
    ]
    geometry_rows = []
    for row_index, example in enumerate(examples):
        geometry_rows.append(
            {
                "row_index": row_index,
                "token_count": len(tokenizer(example["prompt"]).input_ids),
            }
        )
    buckets = bucket_geometry_distribution(geometry_rows)
    from kacobench.inputs.l2.materialized_l2 import materialization_row_offset

    selected_rows = {
        name: selected[1 + materialization_row_offset()]
        for name, selected in buckets.items()
    }
    captures = {}
    for geometry in GEOMETRIES:
        selected = selected_rows[geometry]
        captures[geometry] = _capture_one_final_l3_forward(
            model=model,
            baseline=baseline,
            case_input=case_input,
            tokenizer=tokenizer,
            example=examples[int(selected["row_index"])],
        )

    for package_spec in PACKAGE_SPECS:
        _write_package(
            spec=package_spec,
            package=asset_root / package_spec["package_id"],
            model=model,
            captures=captures,
        )


def main() -> int:
    return run_capture_cli(
        materialize,
        meta=None,
        repo_root=ROOT,
        data_root=None,
        checkpoint_cache=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
