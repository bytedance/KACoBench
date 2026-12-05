#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek-VL L2 inputs from one OCRBench forward.

The final L3 loader, workload builder, tensor preparation and generation
baseline own all model execution.  This tool only attaches read-only hooks to
that exact execution and serializes the already-frozen L2 boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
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

from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output
from kacobench.evaluation.l2.operator_bindings import L1L2_ORACLES
from kacobench.inputs.l2.materialized_l2 import (
    build_phase_precision_context,
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_manifest import write_package
from scripts.l2_inputs.capture_utils import cpu_clone as _cpu, run_capture_cli


SLOT = "V1"
CHECKPOINT = "deepseek-ai/deepseek-vl-1.3b-base"
REVISION = "3729510359afff41411fc11fa4f487fd5b5a610c"
SOURCE_REVISION = "681bffb4519856ad27cc17531aacde31ddf6f1a7"
WORKLOAD = "OCRBench v1 frozen 200-row multimodal greedy generation"
EXPECTED_LAYERS = 24
SELECTED_LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))
DEPTH_ROLES = selected_depth_roles(EXPECTED_LAYERS)
META = ROOT / "cases/l3/multimodal/deepseek_vl_ocrbench/full/meta.json"
EXPLICIT_CASTS = (
    {
        "location": "language decoder input RMSNorm",
        "input_dtype": "bfloat16",
        "compute_dtype": "float32",
        "output_dtype": "bfloat16",
        "reason": "official legacy LlamaRMSNorm computes variance in FP32",
    },
    {
        "location": "language attention rotary frequency construction",
        "input_dtype": "float32",
        "compute_dtype": "float32",
        "output_dtype": "bfloat16",
        "reason": "official legacy LlamaRotaryEmbedding disables autocast and returns cos/sin in the value dtype",
    },
)


@dataclass(frozen=True)
class PanelSpec:
    package_id: str
    source_id: str
    case_id: str
    input_id: str
    operation: str
    capture_role: str
    granularity: str
    has_weights: bool
    has_states: bool


SPECS = (
    PanelSpec(
        "deepseek_vl_v1_multi_head_prefill_bf16_v1_panel_v1",
        "V1:deepseek-ai-deepseek-vl-1.3b-base:multi_head_prefill",
        "multi_head_prefill",
        "causal_sequence",
        "full_self_attention",
        "prefill",
        "mechanism_core",
        False,
        False,
    ),
    PanelSpec(
        "deepseek_vl_v1_multi_head_decode_short_bf16_v1_panel_v1",
        "V1:deepseek-ai-deepseek-vl-1.3b-base:multi_head_decode_short",
        "multi_head_decode",
        "short_kv",
        "decode_attention",
        "short_decode",
        "mechanism_core",
        False,
        False,
    ),
    PanelSpec(
        "deepseek_vl_v1_multi_head_decode_long_bf16_v1_panel_v1",
        "V1:deepseek-ai-deepseek-vl-1.3b-base:multi_head_decode_long",
        "multi_head_decode",
        "long_kv",
        "decode_attention",
        "long_decode",
        "mechanism_core",
        False,
        False,
    ),
    PanelSpec(
        "deepseek_vl_v1_projected_rope_gqa_prefill_separate_qkv_mha_bf16_v1_panel_v1",
        "V1:deepseek-ai-deepseek-vl-1.3b-base:projected_rope_gqa_prefill:separate_qkv_mha",
        "projected_rope_gqa_prefill",
        "separate_qkv_mha",
        "projected_rope_separate_qkv_prefill",
        "prefill",
        "architecture_module",
        True,
        False,
    ),
    PanelSpec(
        "deepseek_vl_v1_projected_rope_gqa_decode_cache_update_separate_qkv_mha_bf16_v1_panel_v1",
        "V1:deepseek-ai-deepseek-vl-1.3b-base:projected_rope_gqa_decode_cache_update:separate_qkv_mha",
        "projected_rope_gqa_decode_cache_update",
        "separate_qkv_mha",
        "projected_rope_separate_qkv_decode_cache_update",
        "short_decode",
        "architecture_module",
        True,
        True,
    ),
)


def _freeze_selected_call(row: Mapping[str, Any]) -> dict[str, Any]:
    required = (
        "raw_hidden",
        "rope_cos",
        "rope_sin",
        "q",
        "k",
        "v",
        "official_context",
        "official_branch",
    )
    missing = [name for name in required if not isinstance(row.get(name), torch.Tensor)]
    if missing:
        raise RuntimeError(
            f"V1 selected attention call lacks direct-hook tensors: {missing}"
        )
    q = row["q"]
    k = row["k"]
    v = row["v"]
    prior_length = int(row["prior_cache_length"] or 0)
    if int(q.shape[-2]) not in (1, int(row["raw_hidden"].shape[1])):
        raise RuntimeError("V1 selected query geometry changed")
    if int(k.shape[-2]) != prior_length + int(q.shape[-2]):
        raise RuntimeError("V1 selected K cache append geometry changed")
    if k.shape != v.shape:
        raise RuntimeError("V1 selected K/V geometry differs")
    return {
        "call_index": int(row["call_index"]),
        "raw_hidden": _cpu(row["raw_hidden"]),
        "rope_cos": _cpu(row["rope_cos"]),
        "rope_sin": _cpu(row["rope_sin"]),
        "q": _cpu(q),
        "k": _cpu(k),
        "v": _cpu(v),
        "prior_k": _cpu(k[:, :, :prior_length, :]),
        "prior_v": _cpu(v[:, :, :prior_length, :]),
        "official_context": _cpu(row["official_context"]),
        "official_branch": _cpu(row["official_branch"]),
    }


def _capture_final_forward(
    model: Any,
    case_input: dict[str, Any],
) -> dict[int, dict[str, dict[str, Any]]]:
    """Run the final L3 baseline once and return the selected tensors."""
    from kacobench.evaluation.l3.deepseek_ocrbench_formal import (
        deepseek_ocrbench_baseline,
    )

    layers = model.language_model.model.layers
    if len(layers) != EXPECTED_LAYERS:
        raise RuntimeError(f"final V1 language layer count changed: {len(layers)}")
    if type(layers[0].self_attn).__name__ != "LlamaSdpaAttention":
        raise RuntimeError(
            "final V1 legacy attention implementation changed: "
            + type(layers[0].self_attn).__name__
        )
    parameter_dtypes = sorted(
        {str(value.dtype).removeprefix("torch.") for value in model.parameters()}
    )
    if parameter_dtypes != ["bfloat16"]:
        raise RuntimeError(f"final V1 parameter precision changed: {parameter_dtypes}")

    active_layer: list[int] = []
    active_rows: dict[int, dict[str, Any]] = {}
    pending_raw_hidden: dict[int, torch.Tensor] = {}
    calls: dict[int, list[dict[str, Any]]] = {
        index: [] for index in range(EXPECTED_LAYERS)
    }
    selected_captures: dict[int, dict[str, dict[str, Any]]] = {
        index: {} for index in SELECTED_LAYERS
    }
    handles = []

    for index in SELECTED_LAYERS:
        layer = layers[index]

        def layer_pre(
            _module: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            *,
            layer_index: int = index,
        ) -> None:
            hidden = kwargs.get("hidden_states")
            if hidden is None:
                hidden = args[0]
            if layer_index in pending_raw_hidden:
                raise RuntimeError("V1 decoder-layer input was not consumed")
            pending_raw_hidden[layer_index] = hidden

        def rotary_out(
            _module: Any,
            _args: tuple[Any, ...],
            _kwargs: dict[str, Any],
            output: Any,
            *,
            layer_index: int = index,
        ) -> None:
            if active_layer != [layer_index] or layer_index not in active_rows:
                raise RuntimeError("V1 rotary hook association changed")
            cos, sin = output
            active_rows[layer_index]["rope_cos"] = cos
            active_rows[layer_index]["rope_sin"] = sin

        handles.append(layer.register_forward_pre_hook(layer_pre, with_kwargs=True))
        handles.append(
            layer.self_attn.rotary_emb.register_forward_hook(
                rotary_out,
                with_kwargs=True,
            )
        )

    def attention_pre(
        _module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any], *, layer: int
    ) -> None:
        if active_layer:
            raise RuntimeError("nested V1 attention execution is unsupported")
        active_layer.append(layer)
        cache = kwargs.get("past_key_value")
        prior_length = None
        if cache is not None:
            try:
                prior_length = int(cache.get_seq_length(layer))
            except TypeError:
                prior_length = int(cache.get_seq_length())
        row: dict[str, Any] = {
            "call_index": len(calls[layer]),
            "prior_cache_length": prior_length,
        }
        if layer in selected_captures:
            raw_hidden = pending_raw_hidden.pop(layer, None)
            if raw_hidden is None:
                raise RuntimeError(f"V1 layer {layer} raw input hook did not execute")
            row["raw_hidden"] = raw_hidden
            position_embeddings = kwargs.get("position_embeddings")
            if position_embeddings is not None:
                if not (
                    isinstance(position_embeddings, (tuple, list))
                    and len(position_embeddings) == 2
                    and all(
                        isinstance(value, torch.Tensor) for value in position_embeddings
                    )
                ):
                    raise RuntimeError(
                        "V1 external position_embeddings contract changed"
                    )
                row["rope_cos"], row["rope_sin"] = position_embeddings
            active_rows[layer] = row
        calls[layer].append(row)

    def attention_out(
        _module: Any,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        output: Any,
        *,
        layer: int,
    ) -> None:
        if active_layer != [layer]:
            raise RuntimeError("V1 attention hook association changed")
        branch = output[0] if isinstance(output, tuple) else output
        if layer in selected_captures:
            row = active_rows.pop(layer)
            row["official_branch"] = branch
            frozen = _freeze_selected_call(row)
            call_index = int(row["call_index"])
            if call_index == 0:
                selected_captures[layer]["prefill"] = frozen
            elif call_index == 1:
                selected_captures[layer]["short_decode"] = frozen
                selected_captures[layer]["long_decode"] = frozen
            else:
                selected_captures[layer]["long_decode"] = frozen
        active_layer.pop()

    for index, layer in enumerate(layers):
        handles.append(
            layer.self_attn.register_forward_pre_hook(
                lambda module, args, kwargs, layer_index=index: attention_pre(
                    module,
                    args,
                    kwargs,
                    layer=layer_index,
                ),
                with_kwargs=True,
            )
        )
        handles.append(
            layer.self_attn.register_forward_hook(
                lambda module, args, kwargs, output, layer_index=index: attention_out(
                    module,
                    args,
                    kwargs,
                    output,
                    layer=layer_index,
                ),
                with_kwargs=True,
            )
        )

    original_sdpa = F.scaled_dot_product_attention

    def traced_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        # The same final L3 forward first executes the SigLIP vision tower,
        # which also uses SDPA.  It is outside the five V1 language bindings;
        # pass it through unchanged and observe only calls nested under a
        # language self-attention hook.
        if not active_layer:
            return original_sdpa(query, key, value, *args, **kwargs)
        if len(active_layer) != 1:
            raise RuntimeError(
                "V1 SDPA call is not associated with one attention module"
            )
        row = calls[active_layer[0]][-1]
        output = original_sdpa(query, key, value, *args, **kwargs)
        if active_layer[0] in selected_captures:
            row["q"] = query
            row["k"] = key
            row["v"] = value
            row["official_context"] = output
        return output

    F.scaled_dot_product_attention = traced_sdpa
    try:
        with torch.inference_mode():
            deepseek_ocrbench_baseline(case_input)
    finally:
        F.scaled_dot_product_attention = original_sdpa
        for handle in handles:
            handle.remove()
    if active_layer:
        raise RuntimeError("V1 attention hook stack was not cleared")
    if pending_raw_hidden or active_rows:
        raise RuntimeError("V1 selected hook state was not cleared")
    counts = {index: len(rows) for index, rows in calls.items()}
    if len(set(counts.values())) != 1 or not next(iter(counts.values())):
        raise RuntimeError(f"final V1 attention census is inconsistent: {counts}")
    for layer_index, phases in selected_captures.items():
        if set(phases) != {"prefill", "short_decode", "long_decode"}:
            raise RuntimeError(
                f"V1 layer {layer_index} capture phases differ: {sorted(phases)}"
            )
        if phases["short_decode"]["call_index"] != 1:
            raise RuntimeError("V1 short decode is not the first legal cached step")
        if phases["long_decode"]["call_index"] != counts[layer_index] - 1:
            raise RuntimeError(
                "V1 long decode is not the last executed generation step"
            )

    return selected_captures


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    if left.shape != right.shape:
        raise RuntimeError(
            f"V1 official parity shape differs: {tuple(left.shape)} != {tuple(right.shape)}"
        )
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    max_abs = float(delta.abs().max())
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": max_abs,
        "pass": bool(relative_l2 <= 0.08 and cosine >= 0.995),
    }


def _weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    layer = model.language_model.model.layers[layer_index]
    attention = layer.self_attn
    projections = (
        attention.q_proj,
        attention.k_proj,
        attention.v_proj,
        attention.o_proj,
    )
    if any(module.bias is not None for module in projections):
        raise RuntimeError("final V1 language projections gained bias")
    return {
        "norm_weight": _cpu(layer.input_layernorm.weight),
        "q_weight": _cpu(attention.q_proj.weight),
        "k_weight": _cpu(attention.k_proj.weight),
        "v_weight": _cpu(attention.v_proj.weight),
        "o_weight": _cpu(attention.o_proj.weight),
    }


def _scalars(model: Any, layer_index: int, operation: str) -> dict[str, Any]:
    attention = model.language_model.model.layers[layer_index].self_attn
    return {
        "heads": int(attention.num_heads),
        "kv_heads": int(attention.num_key_value_heads),
        "attention_scale": float(attention.head_dim**-0.5),
        "norm_eps": float(model.language_model.config.rms_norm_eps),
        "operation": operation,
    }


def _core_scalars(operation: str) -> dict[str, Any]:
    return {
        "dropout_p": 0.0,
        "dropout_seed": 0,
        "heads": 16,
        "kv_append_len": 0,
        "kv_heads": 16,
        "operation": operation,
        "training_forward": False,
        "window_size": 0,
    }


def _build_package(
    spec: PanelSpec,
    *,
    package: Path,
    model: Any,
    captures: Mapping[int, Mapping[str, Mapping[str, Any]]],
) -> None:
    weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if spec.has_weights else None
    )
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    states_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if spec.has_states else None
    )
    precision_by_depth: dict[str, dict[str, Any]] = {}
    for role, layer_index in zip(DEPTH_ROLES, SELECTED_LAYERS, strict=True):
        capture = captures[layer_index][spec.capture_role]
        if spec.granularity == "mechanism_core":
            weights = None
            activations = {name: capture[name] for name in ("q", "k", "v")}
            states = None
            scalars = _core_scalars(spec.operation)
            actual = {
                **{name: value.to("cuda") for name, value in activations.items()},
                **scalars,
            }
            predicted = L1L2_ORACLES["attention_kv_reference"](
                {"operation": spec.operation},
                actual,
                torch.bfloat16,
            )
            expected = capture["official_context"].to("cuda")
            branch_parity = _similarity(predicted, expected)
            cache_parity = None
        else:
            weights = _weights(model, layer_index)
            activations = {
                "hidden": capture["raw_hidden"],
                "rope_cos": capture["rope_cos"],
                "rope_sin": capture["rope_sin"],
            }
            states = (
                {"prior_k": capture["prior_k"], "prior_v": capture["prior_v"]}
                if spec.has_states
                else None
            )
            scalars = _scalars(model, layer_index, spec.operation)
            actual = {
                **{name: value.to("cuda") for name, value in weights.items()},
                **{name: value.to("cuda") for name, value in activations.items()},
                **scalars,
            }
            if states is not None:
                actual.update(
                    {name: value.to("cuda") for name, value in states.items()}
                )
            predicted = pairwise_output(
                {"operation": spec.operation},
                actual,
                torch.bfloat16,
            )
            branch = capture["official_branch"].to("cuda")
            branch_size = branch.numel()
            branch_parity = _similarity(predicted[:branch_size], branch.reshape(-1))
            cache_parity = None
            if spec.has_states:
                expected_cache = torch.cat(
                    (
                        capture["k"].to("cuda").reshape(-1),
                        capture["v"].to("cuda").reshape(-1),
                    )
                )
                cache_parity = _similarity(predicted[branch_size:], expected_cache)
        if not branch_parity["pass"] or (
            cache_parity is not None and not cache_parity["pass"]
        ):
            raise RuntimeError(
                f"V1 {spec.case_id}/{spec.input_id}/{role} official parity failed: "
                f"branch={branch_parity}, cache={cache_parity}"
            )
        if weights_by_depth is not None:
            assert weights is not None
            weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        if states_by_depth is not None:
            assert states is not None
            states_by_depth[role] = states
        role_maps: dict[str, Mapping[str, torch.Tensor]] = {"activations": activations}
        if weights is not None:
            role_maps["weights"] = weights
        if states is not None:
            role_maps["states"] = states
        phase_name = (
            "multimodal_generate.prefill"
            if spec.capture_role == "prefill"
            else "multimodal_generate.decode"
        )
        precision_by_depth[role] = precision = build_phase_precision_context(
            role_maps,
            slot=SLOT,
            checkpoint=CHECKPOINT,
            revision=REVISION,
            workload=WORKLOAD,
            phase=phase_name,
            autocast_enabled=False,
            autocast_device_type="cuda",
            autocast_dtype=None,
            explicit_casts=EXPLICIT_CASTS if spec.has_weights else (),
        )
        precision["activation_directions"] = {
            "boundary_inputs": {
                "tensor_dtypes": {
                    name: str(value.dtype).removeprefix("torch.")
                    for name, value in sorted(activations.items())
                }
            }
        }

    semantic_scalars = (
        _core_scalars(spec.operation)
        if spec.granularity == "mechanism_core"
        else _scalars(model, SELECTED_LAYERS[0], spec.operation)
    )
    write_package(
        package,
        package_id=spec.package_id,
        source_id=spec.source_id,
        family="pairwise_interaction",
        case_id=spec.case_id,
        input_id=spec.input_id,
        operation=spec.operation,
        semantic_scalars=semantic_scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        states=states_by_depth,
        precision_contexts=precision_by_depth,
    )


def conform(
    *,
    data_root: Path,
    checkpoint_dir: Path,
    source_dir: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("V1 L2 panel capture requires CUDA")
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    from kacobench import asset_paths

    asset_paths.pin_hf_snapshot(checkpoint_dir, CHECKPOINT, REVISION)
    asset_paths.pin_source_cache(source_dir, f"DeepSeek-VL-{SOURCE_REVISION}")
    from kacobench.evaluation.l3.deepseek_ocrbench_formal import (
        build_deepseek_ocrbench_case_input,
        load_deepseek_ocrbench_examples,
        load_deepseek_ocrbench_helper,
        prepare_deepseek_ocrbench_tensors,
    )

    meta = json.loads(META.read_text(encoding="utf-8"))
    helper = load_deepseek_ocrbench_helper(meta["model_recipe"], allow_download=False)
    case_input = build_deepseek_ocrbench_case_input(
        meta,
        ROOT,
        device="cuda",
        allow_download=False,
    )
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    examples = load_deepseek_ocrbench_examples(
        meta, max_examples=2, allow_download=False
    )
    _row_selection_index, example = select_materialization_item(examples["OCRBench_v1"])
    case_input.update(
        prepare_deepseek_ocrbench_tensors(
            example,
            helper,
            case_input,
            device="cuda",
        )
    )
    captures = _capture_final_forward(case_input["module"], case_input)

    for spec in SPECS:
        _build_package(
            spec,
            package=asset_root / spec.package_id,
            model=case_input["module"],
            captures=captures,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        data_root=None,
        checkpoint_dir=None,
        source_dir=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
