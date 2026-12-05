#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare Mistral-7B L2 inputs from GSM8K prefill and cached decode.

Hooks observe every attention module; the existing purpose-specific layer
selection determines which captured tensors are written to the two packages.
"""

from __future__ import annotations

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

from scripts.l2_inputs.capture_manifest import (  # noqa: E402
    load_capture_template,
    write_package,
)
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402


LAYERS = tuple(selected_eligible_ranks(32))
DEPTH_ROLES = selected_depth_roles(32)
LAYER_COUNT = 32
SPECS = {
    "prefill": {
        "package_id": "mistral7b_t4_2_projected_rope_gqa_prefill_separate_qkv_gqa_bf16_v1_panel_v1",
        "case_id": "projected_rope_gqa_prefill",
        "input_id": "separate_qkv_gqa",
        "operation": "projected_rope_separate_qkv_prefill",
        "states": False,
    },
    "decode": {
        "package_id": "mistral7b_t4_2_projected_rope_gqa_decode_cache_update_separate_qkv_gqa_bf16_v1_panel_v1",
        "case_id": "projected_rope_gqa_decode_cache_update",
        "input_id": "separate_qkv_gqa",
        "operation": "projected_rope_separate_qkv_decode_cache_update",
        "states": True,
    },
}


def _cache_pair(
    cache: Any, layer: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if cache is None:
        return None, None
    layers = getattr(cache, "layers", None)
    if not isinstance(layers, (list, tuple)):
        raise RuntimeError(
            f"Mistral official cache type changed: {type(cache).__name__}"
        )
    entry = layers[layer]
    return getattr(entry, "keys", None), getattr(entry, "values", None)


def _weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    layer = model.model.layers[layer_index]
    attention = layer.self_attn
    if any(
        p.bias is not None
        for p in (
            attention.q_proj,
            attention.k_proj,
            attention.v_proj,
            attention.o_proj,
        )
    ):
        raise RuntimeError("final Mistral projections gained bias")
    return {
        "norm_weight": layer.input_layernorm.weight.detach(),
        "q_weight": attention.q_proj.weight.detach(),
        "k_weight": attention.k_proj.weight.detach(),
        "v_weight": attention.v_proj.weight.detach(),
        "o_weight": attention.o_proj.weight.detach(),
    }


def _scalars(model: Any, layer_index: int, operation: str) -> dict[str, Any]:
    attention = model.model.layers[layer_index].self_attn
    return {
        "heads": int(attention.config.num_attention_heads),
        "kv_heads": int(attention.config.num_key_value_heads),
        "attention_scale": float(attention.scaling),
        "norm_eps": float(attention.config.rms_norm_eps),
        "operation": operation,
    }


def _capture_final_phases(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[dict[int, dict[str, list[Any]]], Any]:
    from kacobench.evaluation.l3.transformer_phase_protocol import (
        official_decode_step,
        official_prefill,
    )

    if len(model.model.layers) != LAYER_COUNT:
        raise RuntimeError(
            f"final Mistral layer count changed: {len(model.model.layers)}"
        )
    parameter_dtypes = sorted(
        {str(value.dtype).removeprefix("torch.") for value in model.parameters()}
    )
    if parameter_dtypes != ["bfloat16"]:
        raise RuntimeError(
            f"final Mistral parameter precision changed: {parameter_dtypes}"
        )
    captures: dict[int, dict[str, list[Any]]] = {
        index: {"hidden": [], "cache_prior": [], "rope": [], "branch": []}
        for index in LAYERS
    }
    execution_order: list[int] = []
    handles = []
    for index, layer in enumerate(model.model.layers):
        handles.append(
            layer.self_attn.register_forward_pre_hook(
                lambda _module, _args, layer_index=index: execution_order.append(
                    layer_index
                )
            )
        )
    for index in LAYERS:
        layer = model.model.layers[index]

        def layer_pre(_module, args, kwargs, *, layer_index=index):
            hidden = kwargs.get("hidden_states") if kwargs else None
            if hidden is None:
                hidden = args[0]
            captures[layer_index]["hidden"].append(hidden.detach().clone())

        def attention_pre(_module, _args, kwargs, *, layer_index=index):
            captures[layer_index]["cache_prior"].append(
                _cache_pair(kwargs.get("past_key_values"), layer_index)
            )
            cos, sin = kwargs["position_embeddings"]
            captures[layer_index]["rope"].append(
                (cos.detach().clone(), sin.detach().clone())
            )

        def attention_out(_module, _args, output, *, layer_index=index):
            branch = output[0] if isinstance(output, tuple) else output
            captures[layer_index]["branch"].append(branch.detach().clone())

        handles.extend(
            (
                layer.register_forward_pre_hook(layer_pre, with_kwargs=True),
                layer.self_attn.register_forward_pre_hook(
                    attention_pre, with_kwargs=True
                ),
                layer.self_attn.register_forward_hook(attention_out),
            )
        )
    entered_autocast = bool(torch.is_autocast_enabled())
    try:
        prefill = official_prefill(model, input_ids, attention_mask=attention_mask)
        token = prefill.logits[:, -1:, :].argmax(dim=-1).to(torch.int64)
        decode_mask = torch.cat(
            (attention_mask, torch.ones_like(token, dtype=attention_mask.dtype)),
            dim=1,
        )
        decode = official_decode_step(
            model, token, prefill.state, attention_mask=decode_mask
        )
    finally:
        for handle in handles:
            handle.remove()
    if entered_autocast:
        raise RuntimeError(
            "final Mistral phase unexpectedly entered with autocast enabled"
        )
    expected_order = list(range(LAYER_COUNT)) * 2
    if execution_order != expected_order:
        raise RuntimeError(
            f"final Mistral eligible execution order changed: {execution_order}"
        )
    for index, values in captures.items():
        if any(len(values[name]) != 2 for name in values):
            raise RuntimeError(
                f"Mistral layer {index} did not execute exactly once per phase"
            )
        before_k, before_v = values["cache_prior"][1]
        expected_k, expected_v = prefill.state.payload[index]
        if before_k is None or before_v is None:
            raise RuntimeError(f"Mistral layer {index} decode cache is absent")
        if not torch.equal(before_k, expected_k) or not torch.equal(
            before_v, expected_v
        ):
            raise RuntimeError(
                f"Mistral layer {index} decode cache differs from final prefill"
            )
        floating = [
            *values["hidden"],
            *values["branch"],
            *(item for pair in values["rope"] for item in pair),
            before_k,
            before_v,
            *decode.state.payload[index],
        ]
        if any(value.dtype != torch.bfloat16 for value in floating):
            raise RuntimeError(
                f"Mistral layer {index} boundary/cache precision changed"
            )
    return captures, decode


def _phase_tensors(
    phase: str,
    capture: Mapping[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, torch.Tensor]:
    phase_index = 0 if phase == "prefill" else 1
    cos, sin = capture["rope"][phase_index]
    activations = {
        "hidden": capture["hidden"][phase_index],
        "rope_cos": cos,
        "rope_sin": sin,
    }
    branch = capture["branch"][phase_index]
    if phase == "prefill":
        return activations, None, branch
    prior_k, prior_v = capture["cache_prior"][1]
    assert prior_k is not None and prior_v is not None
    return activations, {"prior_k": prior_k, "prior_v": prior_v}, branch


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left, right = (
        actual.detach().float().reshape(-1),
        expected.detach().float().reshape(-1),
    )
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    max_abs = float((left - right).abs().max())
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": max_abs,
        "pass": bool(relative_l2 <= 0.08 and cosine >= 0.995),
    }


def _refresh_package(
    package: Path,
    *,
    phase: str,
    model: Any,
    captures: Mapping[int, Mapping[str, Any]],
    decode: Any,
) -> None:
    spec = SPECS[phase]
    template = load_capture_template(ROOT, str(spec["package_id"]))
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    states_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if spec["states"] else None
    )
    semantic_scalars = None
    for role, layer_index in zip(DEPTH_ROLES, LAYERS, strict=True):
        weights = _weights(model, layer_index)
        scalars = _scalars(model, layer_index, str(spec["operation"]))
        if semantic_scalars is None:
            semantic_scalars = scalars
        elif semantic_scalars != scalars:
            raise RuntimeError("T4-2 per-depth semantic scalars changed")
        activations, states, branch = _phase_tensors(phase, captures[layer_index])
        weights_by_depth[role] = {
            name: value.detach().cpu().contiguous() for name, value in weights.items()
        }
        activations_by_depth[role] = {
            name: value.detach().cpu().contiguous()
            for name, value in activations.items()
        }
        if states_by_depth is not None:
            assert states is not None
            states_by_depth[role] = {
                name: value.detach().cpu().contiguous()
                for name, value in states.items()
            }
        actual: dict[str, Any] = {**weights, **activations, **scalars}
        if states is not None:
            actual.update(states)
        with torch.no_grad():
            predicted = pairwise_output(
                {"operation": spec["operation"]}, actual, torch.bfloat16
            )
        branch_size = branch.numel()
        branch_parity = _similarity(predicted[:branch_size], branch.reshape(-1))
        cache_parity = None
        if phase == "decode":
            updated_k, updated_v = decode.state.payload[layer_index]
            expected_cache = torch.cat((updated_k.reshape(-1), updated_v.reshape(-1)))
            cache_parity = _similarity(predicted[branch_size:], expected_cache)
        if not branch_parity["pass"] or (
            cache_parity is not None and not cache_parity["pass"]
        ):
            raise RuntimeError(
                f"T4-2 {phase}/{role} official parity failed: "
                f"branch={branch_parity}, cache={cache_parity}"
            )

    assert semantic_scalars is not None
    write_package(
        package,
        package_id=str(spec["package_id"]),
        source_id=template["source_id"],
        family=template["family"],
        case_id=str(spec["case_id"]),
        input_id=str(spec["input_id"]),
        operation=str(spec["operation"]),
        semantic_scalars=semantic_scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        states=states_by_depth,
        precision_contexts={
            role: template["precision_context"] for role in DEPTH_ROLES
        },
    )


def conform(
    *,
    meta: Path,
    data_root: Path,
    checkpoint_cache: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T4-2 L2 panel capture requires CUDA")
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    from kacobench.evaluation.checkpoint import (
        ModelRecipe,
        ensure_generation_pad_token,
        load_language_model,
        load_tokenizer,
    )
    from kacobench.evaluation.l3.frozen_text_generation import prepare_from_meta

    case_meta = json.loads(meta.read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(case_meta["model_recipe"])
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    prepared = prepare_from_meta(case_meta, data_root, max_examples=2)
    _, public = select_materialization_item(prepared.public)
    model = load_language_model(recipe, device="cuda", allow_download=False)
    tokenizer = load_tokenizer(
        recipe,
        allow_download=False,
        trust_remote_code=bool(recipe.trust_remote_code),
    )
    ensure_generation_pad_token(tokenizer)
    encoded = tokenizer(public.prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to("cuda").contiguous()
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    attention_mask = attention_mask.to("cuda").contiguous()
    captures, decode = _capture_final_phases(model, input_ids, attention_mask)
    for phase, spec in SPECS.items():
        _refresh_package(
            asset_root / str(spec["package_id"]),
            phase=phase,
            model=model,
            captures=captures,
            decode=decode,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        meta=ROOT
        / "cases/l3/text/mistral_gsm8k_prefill/gsm8k_test_full_1319/meta.json",
        data_root=None,
        checkpoint_cache=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
