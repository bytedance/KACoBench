#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare Qwen-1.8B attention-core and FFN L2 inputs.

Short, medium and long each execute the final L3 workload path exactly once.
Hooks observe post-RoPE SDPA inputs and the Qwen MLP boundary.  The script does
not call the model directly and does not alter case contracts.
Projected-attention and full-layer packages use the separate
prepare_qwen18_decoder.py entry point.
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

from scripts.l2_inputs.capture_manifest import (  # noqa: E402
    load_capture_template,
    write_package,
)
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_depth_roles,
    selected_eligible_ranks,
)
from kacobench.evaluation.l2.operator_bindings import L1L2_ORACLES  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    dtype_name as _dtype,
    run_capture_cli,
)


SLOT = "T3-2"
CHECKPOINT = "Qwen/Qwen-1_8B"
REVISION = "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
WORKLOAD = "CNN/DailyMail 3.0.0 test stratified 512 greedy summarization"
EXPECTED_LAYERS = 24
SELECTED_LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))
DEPTH_ROLES = selected_depth_roles(EXPECTED_LAYERS)
GEOMETRIES = ("short", "medium", "long")

PACKAGE_SPECS = {
    "prefill": {
        "package_id": "qwen18_multi_head_prefill_bf16_v1_panel_v1",
        "case_id": "multi_head_prefill",
        "input_id": "causal_sequence",
        "operation": "full_self_attention",
        "geometry": "medium",
        "phase": "prefill",
        "kind": "attention_core",
    },
    "decode_short": {
        "package_id": "qwen18_multi_head_decode_short_bf16_v1_panel_v1",
        "case_id": "multi_head_decode",
        "input_id": "short_kv",
        "operation": "decode_attention",
        "geometry": "short",
        "phase": "decode",
        "kind": "attention_core",
    },
    "decode_long": {
        "package_id": "qwen18_multi_head_decode_long_bf16_v1_panel_v1",
        "case_id": "multi_head_decode",
        "input_id": "long_kv",
        "operation": "decode_attention",
        "geometry": "long",
        "phase": "decode",
        "kind": "attention_core",
    },
    "swiglu": {
        "package_id": "qwen18_t3_2_swiglu_feed_forward_separate_gate_up_bf16_v1_panel_v1",
        "case_id": "swiglu_feed_forward",
        "input_id": "separate_gate_up",
        "operation": "swiglu_feed_forward_separate_gate_up",
        "geometry": "medium",
        "phase": "prefill",
        "kind": "swiglu",
    },
}


def _cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu().contiguous().clone()


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left, right = (
        actual.detach().float().reshape(-1),
        expected.detach().float().reshape(-1),
    )
    if left.shape != right.shape:
        raise RuntimeError(
            f"T3-2 parity shape differs: {tuple(left.shape)} != {tuple(right.shape)}"
        )
    delta = left - right
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": float(delta.abs().max()),
        "pass": bool(relative_l2 <= 0.08 and cosine >= 0.995),
    }


def select_panel_rows(
    examples: list[Mapping[str, Any]],
    tokenizer: Any,
) -> dict[str, dict[str, Any]]:
    """Apply the frozen geometry policy and collapse its data-observation axis."""
    from scripts.l2_inputs.qwen18_common import bucket_geometry_distribution

    rows = []
    for row_index, example in enumerate(examples):
        token_count = len(tokenizer(example["prompt"]).input_ids)
        rows.append(
            {
                "row_index": row_index,
                "token_count": token_count,
            }
        )
    buckets = bucket_geometry_distribution(rows)
    from kacobench.inputs.l2.materialized_l2 import materialization_row_offset

    return {
        name: selected[1 + materialization_row_offset()]
        for name, selected in buckets.items()
    }


def _swiglu_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    mlp = model.transformer.h[layer_index].mlp
    if any(module.bias is not None for module in (mlp.w1, mlp.w2, mlp.c_proj)):
        raise RuntimeError("final Qwen SwiGLU projections gained bias")
    # Official Qwen computes w1(x) * SiLU(w2(x)); the generic L2 contract is
    # SiLU(gate(x)) * up(x).
    return {
        "gate_weight": _cpu(mlp.w2.weight),
        "up_weight": _cpu(mlp.w1.weight),
        "out_weight": _cpu(mlp.c_proj.weight),
    }


def _capture_geometry(
    *,
    geometry: str,
    model: Any,
    baseline: Any,
    case_input: dict[str, Any],
    tokenizer: Any,
    example: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute one final L3 generation and observe its first two phase calls."""
    from kacobench.evaluation.checkpoint import ensure_generation_pad_token
    from kacobench.evaluation.l3.l3_eval import _eval_generate

    attention: dict[int, dict[str, dict[str, torch.Tensor]]] = {
        index: {} for index in SELECTED_LAYERS
    }
    mlp: dict[int, dict[str, torch.Tensor]] = {}
    mlp_counts: Counter[int] = Counter()
    handles = []
    for index in SELECTED_LAYERS:
        module = model.transformer.h[index].mlp

        def mlp_pre(_module, args, kwargs, *, layer_index=index):
            mlp_counts[layer_index] += 1
            if geometry == "medium" and mlp_counts[layer_index] == 1:
                value = kwargs.get("hidden_states") if kwargs else None
                if value is None:
                    value = args[0]
                mlp[layer_index] = {"x": _cpu(value)}

        def mlp_post(_module, _args, _kwargs, output, *, layer_index=index):
            if geometry == "medium" and mlp_counts[layer_index] == 1:
                mlp[layer_index]["official_output"] = _cpu(output)

        handles.append(module.register_forward_pre_hook(mlp_pre, with_kwargs=True))
        handles.append(module.register_forward_hook(mlp_post, with_kwargs=True))

    original_sdpa = F.scaled_dot_product_attention
    modeling_module = sys.modules.get(type(model).__module__)
    original_flash = (
        None
        if modeling_module is None
        else getattr(modeling_module, "flash_attn_func", None)
    )
    call_index = 0
    phase_counts: Counter[int] = Counter()

    def record_attention(q, k, v, output):
        nonlocal call_index
        layer_index = call_index % EXPECTED_LAYERS
        phase_index = call_index // EXPECTED_LAYERS
        phase_counts[phase_index] += 1
        if layer_index in attention and phase_index in (0, 1):
            phase = "prefill" if phase_index == 0 else "decode"
            attention[layer_index][phase] = {
                "q": _cpu(q),
                "k": _cpu(k),
                "v": _cpu(v),
                "official_context": _cpu(output),
            }
        call_index += 1

    def traced_sdpa(q, k, v, *args, **kwargs):
        output = original_sdpa(q, k, v, *args, **kwargs)
        record_attention(q, k, v, output)
        return output

    def traced_flash(q, k, v, *args, **kwargs):
        if original_flash is None:  # pragma: no cover - installed backend invariant
            raise RuntimeError("Qwen flash-attn wrapper has no original function")
        output = original_flash(q, k, v, *args, **kwargs)
        # Qwen's FlashSelfAttention boundary is [B,S,H,D], while the L2
        # attention-core ABI and PyTorch SDPA use [B,H,S,D].
        record_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            output.transpose(1, 2),
        )
        return output

    ensure_generation_pad_token(tokenizer)
    tokenizer.padding_side = "left"
    encoded = tokenizer([example["prompt"]], return_tensors="pt", padding=True)
    ids = encoded["input_ids"].to("cuda")
    mask = encoded["attention_mask"].to("cuda")
    entered_autocast = bool(torch.is_autocast_enabled())
    F.scaled_dot_product_attention = traced_sdpa
    if modeling_module is not None and original_flash is not None:
        modeling_module.flash_attn_func = traced_flash
    try:
        with torch.inference_mode():
            _eval_generate(baseline, case_input, ids, mask)
        torch.cuda.synchronize()
    finally:
        F.scaled_dot_product_attention = original_sdpa
        if modeling_module is not None and original_flash is not None:
            modeling_module.flash_attn_func = original_flash
        for handle in handles:
            handle.remove()
    if entered_autocast:
        raise RuntimeError("final T3-2 forward unexpectedly entered under autocast")
    if call_index % EXPECTED_LAYERS or call_index < 2 * EXPECTED_LAYERS:
        raise RuntimeError(f"final Qwen SDPA execution count changed: {call_index}")
    if any(count != EXPECTED_LAYERS for count in phase_counts.values()):
        raise RuntimeError(
            f"final Qwen SDPA cycles are incomplete: {dict(phase_counts)}"
        )
    for layer_index in SELECTED_LAYERS:
        if set(attention[layer_index]) != {"prefill", "decode"}:
            raise RuntimeError(
                f"Qwen layer {layer_index} lacks prefill/first-decode attention"
            )
    if geometry == "medium" and set(mlp) != set(SELECTED_LAYERS):
        raise RuntimeError("Qwen medium forward lacks selected prefill MLP boundaries")
    return {"attention": attention, "mlp": mlp}


def _refresh_package(
    *,
    spec: Mapping[str, Any],
    package: Path,
    model: Any,
    captures: Mapping[str, Mapping[str, Any]],
) -> None:
    template = load_capture_template(ROOT, str(spec["package_id"]))
    geometry = str(spec["geometry"])
    phase = str(spec["phase"])
    run = captures[geometry]
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if spec["kind"] == "swiglu" else None
    )
    precision_contexts: dict[str, dict[str, Any]] = {}
    semantic_scalars = {"operation": str(spec["operation"])}
    for role, layer_index in zip(DEPTH_ROLES, SELECTED_LAYERS, strict=True):
        if spec["kind"] == "attention_core":
            capture = run["attention"][layer_index][phase]
            activations = {name: capture[name] for name in ("q", "k", "v")}
            scalars = dict(semantic_scalars)
            actual = {
                **{name: value.to("cuda") for name, value in activations.items()},
                **scalars,
            }
            predicted = L1L2_ORACLES["attention_kv_reference"](
                {"operation": spec["operation"]},
                actual,
                torch.bfloat16,
            )
            expected = capture["official_context"].to("cuda")
        else:
            capture = run["mlp"][layer_index]
            activations = {"x": capture["x"]}
            weights = _swiglu_weights(model, layer_index)
            assert weights_by_depth is not None
            weights_by_depth[role] = weights
            actual = {
                **{name: value.to("cuda") for name, value in activations.items()},
                **{name: value.to("cuda") for name, value in weights.items()},
                "operation": spec["operation"],
            }
            predicted = positionwise_output(
                {"operation": spec["operation"]},
                actual,
                torch.bfloat16,
            )
            expected = capture["official_output"].to("cuda")
        parity = _similarity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"T3-2 {spec['case_id']}/{spec['input_id']}/{role} parity failed: {parity}"
            )
        activations_by_depth[role] = activations
        precision_roles: dict[str, Mapping[str, torch.Tensor]] = {
            "activations": activations
        }
        if weights_by_depth is not None:
            precision_roles["weights"] = weights_by_depth[role]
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
        package_id=str(spec["package_id"]),
        source_id=template["source_id"],
        family=template["family"],
        case_id=str(spec["case_id"]),
        input_id=str(spec["input_id"]),
        operation=str(spec["operation"]),
        semantic_scalars=semantic_scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def conform(
    *,
    meta: Path,
    repo_root: Path,
    data_root: Path,
    checkpoint_cache: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T3-2 L2 panel capture requires CUDA")
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    from kacobench.evaluation.checkpoint import ModelRecipe
    from kacobench.evaluation.l3.frozen_text_generation import (
        load_eval_examples_from_meta,
    )
    from kacobench.evaluation.l3.l3_eval import l3_eval_spec_for

    case_meta = json.loads(meta.read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(case_meta["model_recipe"])
    spec = l3_eval_spec_for(case_meta)
    tokenizer = spec.load_helper(recipe, allow_download=False)
    case_input = spec.build_case_input(
        case_meta, repo_root, device="cuda", allow_download=False
    )
    model = case_input["module"]
    if len(model.transformer.h) != EXPECTED_LAYERS:
        raise RuntimeError("T3-2 final Qwen layer count changed")
    parameter_dtypes = sorted({_dtype(value) for value in model.parameters()})
    if parameter_dtypes != ["bfloat16"]:
        raise RuntimeError(
            f"T3-2 final parameter precision changed: {parameter_dtypes}"
        )
    baseline = spec.make_baseline_fn(
        case_input=case_input, ref_dtype=case_input["_dtype"]
    )
    examples = load_eval_examples_from_meta(case_meta, max_examples=None)[
        "frozen_text_generation"
    ]
    selected_rows = select_panel_rows(examples, tokenizer)
    captures = {}
    for geometry in GEOMETRIES:
        row = selected_rows[geometry]
        captures[geometry] = _capture_geometry(
            geometry=geometry,
            model=model,
            baseline=baseline,
            case_input=case_input,
            tokenizer=tokenizer,
            example=examples[int(row["row_index"])],
        )

    for package_spec in PACKAGE_SPECS.values():
        _refresh_package(
            spec=package_spec,
            package=asset_root / str(package_spec["package_id"]),
            model=model,
            captures=captures,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        meta=None,
        repo_root=ROOT,
        data_root=None,
        checkpoint_cache=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
