#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare four BGE L2 packages from one reranker forward.

Reuse the L3 model, tokenizer, data loader and reference function. Capture the
selected encoder layers and compare each panel operator with its live output
before writing the weights and activations to a new asset root.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_manifest import (  # noqa: E402
    load_capture_template,
    write_package,
)
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.gelu_encoder_ffn_common import (  # noqa: E402
    bert_encoder_weight_roles,
    bert_ffn_weight_roles,
    padding_additive_bias,
)
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    run_capture_cli,
    similarity as _similarity,
)

SLOT = "T6"
PHASE = "forward"
WORKLOAD = "BEIR TREC-COVID frozen reranking inference"
CHECKPOINT = "BAAI/bge-reranker-large"
REVISION = "55611d7bca2a7133960a6d3b71e083071bbfc312"
EXPECTED_LAYERS = 24
SELECTED_LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))
DEPTH_ROLES = selected_depth_roles(EXPECTED_LAYERS)
HEADS = 16


@dataclass(frozen=True)
class PanelSpec:
    package_id: str
    case_id: str
    input_id: str
    output_key: str
    tensor_builder: Callable[
        [Any, Mapping[str, torch.Tensor], torch.Tensor], dict[str, Any]
    ]
    operator: Callable[[Mapping[str, Any]], torch.Tensor]


def _module_tensors(
    layer: Any,
    capture: Mapping[str, torch.Tensor],
    additive_bias: torch.Tensor,
) -> dict[str, Any]:
    attention = layer.attention
    return {
        "q_weight": attention.self.query.weight.detach().clone(),
        "q_bias": attention.self.query.bias.detach().clone(),
        "k_weight": attention.self.key.weight.detach().clone(),
        "k_bias": attention.self.key.bias.detach().clone(),
        "v_weight": attention.self.value.weight.detach().clone(),
        "v_bias": attention.self.value.bias.detach().clone(),
        "out_weight": attention.output.dense.weight.detach().clone(),
        "out_bias": attention.output.dense.bias.detach().clone(),
        "hidden": capture["hidden"],
        "additive_bias": additive_bias,
    }


def _core_tensors(
    _layer: Any,
    capture: Mapping[str, torch.Tensor],
    additive_bias: torch.Tensor,
) -> dict[str, Any]:
    return {
        "q": capture["q"],
        "k": capture["k"],
        "v": capture["v"],
        "additive_bias": additive_bias,
    }


def _ffn_tensors(
    layer: Any,
    capture: Mapping[str, torch.Tensor],
    _additive_bias: torch.Tensor,
) -> dict[str, Any]:
    return {**bert_ffn_weight_roles(layer)["weights"], "x": capture["ffn_x"]}


def _encoder_tensors(
    layer: Any,
    capture: Mapping[str, torch.Tensor],
    additive_bias: torch.Tensor,
) -> dict[str, Any]:
    return {
        **bert_encoder_weight_roles(layer)["weights"],
        "x": capture["hidden"],
        "additive_bias": additive_bias,
    }


def _pairwise(meta: Mapping[str, Any]) -> torch.Tensor:
    return pairwise_output(
        {"operation": str(meta["operation"])}, dict(meta), torch.float32
    )


def _positionwise(meta: Mapping[str, Any]) -> torch.Tensor:
    return positionwise_output(
        {"operation": str(meta["operation"])}, dict(meta), torch.float32
    )


def _structural(meta: Mapping[str, Any]) -> torch.Tensor:
    return structural_output(
        {"operation": str(meta["operation"])}, dict(meta), torch.float32
    )


SPECS = (
    PanelSpec(
        "bge_t6_core_bidirectional_self_attention_plain_encode_fp32_v1_panel_v1",
        "bidirectional_self_attention",
        "plain_encode",
        "official_context",
        _core_tensors,
        _pairwise,
    ),
    PanelSpec(
        "bge_t6_module_bidirectional_mha_postnorm_source_fp32_v1_panel_v1",
        "bidirectional_mha",
        "postnorm_source",
        "official_branch",
        _module_tensors,
        _pairwise,
    ),
    PanelSpec(
        "bge_t6_gelu_feed_forward_exact_gelu_fp32_v1_panel_v1",
        "gelu_feed_forward",
        "exact_gelu",
        "ffn_out",
        _ffn_tensors,
        _positionwise,
    ),
    PanelSpec(
        "bge_t6_postnorm_gelu_encoder_masked_batched_fp32_v1_panel_v1",
        "postnorm_gelu_encoder_layer",
        "masked_batched_separate_qkv",
        "layer_out",
        _encoder_tensors,
        _structural,
    ),
)


def _capture_once(
    case_input: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
) -> dict[int, dict[str, torch.Tensor]]:
    """Attach all four boundary hook sets and call the final reference once."""
    from kacobench.evaluation.l3.retrieval_rerank import crossencoder_rerank_reference

    model = case_input["module"]
    layers = model.roberta.encoder.layer
    if len(layers) != EXPECTED_LAYERS:
        raise RuntimeError(f"final BGE eligible layer count changed: {len(layers)}")
    parameter_dtypes = sorted(
        {str(value.dtype).removeprefix("torch.") for value in model.parameters()}
    )
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(f"final BGE parameter precision changed: {parameter_dtypes}")

    execution_order: list[int] = []
    captures = {index: {} for index in SELECTED_LAYERS}
    handles = []
    for layer_index, layer in enumerate(layers):
        handles.append(
            layer.register_forward_pre_hook(
                lambda _module, _args, index=layer_index: execution_order.append(index)
            )
        )
    for layer_index in SELECTED_LAYERS:
        layer = layers[layer_index]
        self_attention = layer.attention.self

        def layer_pre(_module, args, kwargs, *, index=layer_index):
            hidden = args[0] if args else kwargs.get("hidden_states")
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"T6 layer {index} input hook missed hidden states")
            captures[index]["hidden"] = hidden.detach().clone()

        def self_pre(_module, args, kwargs, *, index=layer_index):
            mask = kwargs.get("attention_mask") if kwargs else None
            if mask is None and len(args) > 1:
                mask = args[1]
            if not isinstance(mask, torch.Tensor):
                raise RuntimeError(
                    f"T6 layer {index} self-attention hook missed its mask"
                )
            captures[index]["runtime_attention_mask"] = mask.detach().clone()

        def projection_out(_module, _args, output, *, index=layer_index, name="q"):
            batch, sequence, hidden = output.shape
            captures[index][name] = (
                output.view(batch, sequence, HEADS, hidden // HEADS)
                .transpose(1, 2)
                .detach()
                .clone()
            )

        def self_out(_module, _args, _kwargs, output, *, index=layer_index):
            context = output[0] if isinstance(output, tuple) else output
            batch, sequence, hidden = context.shape
            captures[index]["official_context"] = (
                context.view(batch, sequence, HEADS, hidden // HEADS)
                .transpose(1, 2)
                .detach()
                .clone()
            )

        def branch_out(_module, _args, output, *, index=layer_index):
            captures[index]["official_branch"] = output.detach().clone()

        def ffn_pre(_module, args, kwargs, *, index=layer_index):
            hidden = args[0] if args else kwargs.get("hidden_states")
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"T6 layer {index} FFN hook missed hidden states")
            captures[index]["ffn_x"] = hidden.detach().clone()

        def ffn_out(_module, _args, output, *, index=layer_index):
            captures[index]["ffn_out"] = output.detach().clone()

        def layer_out(_module, _args, _kwargs, output, *, index=layer_index):
            value = output[0] if isinstance(output, tuple) else output
            captures[index]["layer_out"] = value.detach().clone()

        handles.extend(
            (
                layer.register_forward_pre_hook(layer_pre, with_kwargs=True),
                self_attention.register_forward_pre_hook(self_pre, with_kwargs=True),
                self_attention.query.register_forward_hook(
                    lambda m, a, o, index=layer_index: projection_out(
                        m, a, o, index=index, name="q"
                    )
                ),
                self_attention.key.register_forward_hook(
                    lambda m, a, o, index=layer_index: projection_out(
                        m, a, o, index=index, name="k"
                    )
                ),
                self_attention.value.register_forward_hook(
                    lambda m, a, o, index=layer_index: projection_out(
                        m, a, o, index=index, name="v"
                    )
                ),
                self_attention.register_forward_hook(self_out, with_kwargs=True),
                layer.attention.output.dense.register_forward_hook(branch_out),
                layer.intermediate.register_forward_pre_hook(ffn_pre, with_kwargs=True),
                layer.output.dense.register_forward_hook(ffn_out),
                layer.register_forward_hook(layer_out, with_kwargs=True),
            )
        )

    actual = dict(case_input)
    actual.update(tensors)
    autocast_enabled = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            scores = crossencoder_rerank_reference(actual)
    finally:
        for handle in handles:
            handle.remove()
    if autocast_enabled:
        raise RuntimeError(
            "final BGE execution unexpectedly entered with autocast enabled"
        )
    if execution_order != list(range(EXPECTED_LAYERS)):
        raise RuntimeError(
            f"final BGE layer execution order changed: {execution_order}"
        )
    if not bool(torch.isfinite(scores).all()):
        raise RuntimeError("final BGE reference returned non-finite scores")
    required = {
        "hidden",
        "runtime_attention_mask",
        "q",
        "k",
        "v",
        "official_context",
        "official_branch",
        "ffn_x",
        "ffn_out",
        "layer_out",
    }
    for index, captured in captures.items():
        if set(captured) != required:
            raise RuntimeError(
                f"T6 layer {index} joint capture incomplete: {sorted(captured)}"
            )
        if any(
            value.is_floating_point() and value.dtype != torch.float32
            for value in captured.values()
        ):
            raise RuntimeError(f"T6 layer {index} boundary precision is not FP32")
    return captures


def _validate_runtime_mask(
    runtime_mask: torch.Tensor,
    additive_bias: torch.Tensor,
) -> None:
    target_visible = additive_bias == 0
    observed = runtime_mask
    if observed.dtype == torch.bool:
        observed_visible = observed
    elif observed.is_floating_point():
        observed_visible = observed == 0
    else:
        observed_visible = observed.to(torch.bool)
    try:
        observed_visible = torch.broadcast_to(observed_visible, target_visible.shape)
    except RuntimeError as exc:
        raise RuntimeError(
            f"final BGE runtime mask {tuple(observed.shape)} is not broadcast-compatible "
            f"with panel bias {tuple(additive_bias.shape)}"
        ) from exc
    if not torch.equal(observed_visible, target_visible):
        raise RuntimeError(
            "final BGE runtime visibility differs from the panel additive bias"
        )


def _semantic_scalars(spec: PanelSpec) -> dict[str, Any]:
    if spec.case_id == "bidirectional_self_attention":
        return {"operation": spec.case_id}
    if spec.case_id == "bidirectional_mha":
        return {"heads": HEADS, "operation": spec.case_id}
    if spec.case_id == "gelu_feed_forward":
        return {"activation_variant": "exact", "operation": spec.case_id}
    return {
        "heads": HEADS,
        "norm_eps": 1e-5,
        "operation": "postnorm_gelu_encoder_layer_separate_qkv_all_bias",
    }


def _split_roles(
    spec: PanelSpec, values: Mapping[str, Any]
) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor]]:
    activation_names = {
        "bidirectional_self_attention": {"q", "k", "v", "additive_bias"},
        "bidirectional_mha": {"hidden", "additive_bias"},
        "gelu_feed_forward": {"x"},
        "postnorm_gelu_encoder_layer": {"x", "additive_bias"},
    }[spec.case_id]
    activations = {
        name: value.detach().to("cpu").contiguous()
        for name, value in values.items()
        if name in activation_names
    }
    weights = {
        name: value.detach().to("cpu").contiguous()
        for name, value in values.items()
        if name not in activation_names
    }
    return (weights or None), activations


def _build_direct_package(
    package: Path,
    *,
    repo_root: Path,
    spec: PanelSpec,
    case_input: Mapping[str, Any],
    captures: Mapping[int, Mapping[str, torch.Tensor]],
    compact_bias: torch.Tensor,
    additive_bias: torch.Tensor,
) -> None:
    template = load_capture_template(repo_root, spec.package_id)
    weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    precision_contexts: dict[str, Any] = {}
    scalars = _semantic_scalars(spec)
    for role, layer_index in zip(DEPTH_ROLES, SELECTED_LAYERS, strict=True):
        layer = case_input["module"].roberta.encoder.layer[layer_index]
        captured = captures[layer_index]
        panel_bias = (
            compact_bias
            if spec.case_id == "postnorm_gelu_encoder_layer"
            else additive_bias
        )
        combined = spec.tensor_builder(layer, captured, panel_bias)
        weights, activations = _split_roles(spec, combined)
        activations_by_depth[role] = activations
        if weights is None:
            weights_by_depth = None
        else:
            assert weights_by_depth is not None
            weights_by_depth[role] = weights
        predicted_input = {**combined, **scalars}
        predicted = spec.operator(
            {
                name: value.to("cuda") if isinstance(value, torch.Tensor) else value
                for name, value in predicted_input.items()
            }
        )
        parity = _similarity(predicted, captured[spec.output_key])
        if not parity["pass"]:
            raise RuntimeError(
                f"T6 {spec.case_id}/{role} official parity failed: {parity}"
            )
        role_maps: dict[str, Mapping[str, torch.Tensor]] = {"activations": activations}
        if weights is not None:
            role_maps["weights"] = weights
        precision = build_phase_precision_context(
            role_maps,
            slot=SLOT,
            checkpoint=CHECKPOINT,
            revision=REVISION,
            workload=WORKLOAD,
            phase=PHASE,
            autocast_enabled=False,
            autocast_device_type="cuda",
            autocast_dtype=None,
            explicit_casts=(),
        )
        precision["activation_directions"] = {
            "boundary_inputs": {
                "tensor_dtypes": {
                    name: str(value.dtype).removeprefix("torch.")
                    for name, value in sorted(activations.items())
                },
            },
        }
        precision_contexts[role] = precision
    write_package(
        package,
        package_id=spec.package_id,
        source_id=template["source_id"],
        family=template["family"],
        case_id=spec.case_id,
        input_id=spec.input_id,
        operation=str(scalars["operation"]),
        semantic_scalars=scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def conform(
    *,
    repo_root: Path,
    meta: Path,
    checkpoint_cache: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T6 L2 panel capture requires CUDA")
    os.environ["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache)
    from kacobench.evaluation.checkpoint import ModelRecipe
    from kacobench.evaluation.l3.retrieval_rerank import (
        RERANK_TASK,
        _pair_batch,
        build_crossencoder_rerank_task_input,
        load_crossencoder_rerank_examples,
        load_crossencoder_rerank_helper,
    )

    meta_record = json.loads(meta.read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(dict(meta_record["model_recipe"]))
    case_input = build_crossencoder_rerank_task_input(
        meta_record,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    helper = load_crossencoder_rerank_helper(recipe, allow_download=False)
    by_task = load_crossencoder_rerank_examples(meta_record, max_examples=None)
    panels = by_task.get(RERANK_TASK)
    if not isinstance(panels, list) or len(panels) != 1:
        raise RuntimeError("final T6 loader did not return one frozen reranking panel")
    panel = panels[0]
    batch_size = int(case_input["batch_size"])
    from kacobench.inputs.l2.materialized_l2 import materialization_row_offset

    batch_start = materialization_row_offset() * batch_size
    pairs = panel.pairs[batch_start : batch_start + batch_size]
    if len(pairs) != 32:
        raise RuntimeError("final T6 first reranking batch no longer contains 32 pairs")
    tensors = _pair_batch(
        helper,
        pairs,
        max_length=int(case_input["max_length"]),
        device="cuda",
    )
    captures = _capture_once(case_input, tensors)
    compact_bias = padding_additive_bias(
        tensors["attention_mask"],
        device="cuda",
        dtype=torch.float32,
    )
    sequence = int(tensors["input_ids"].shape[1])
    additive_bias = compact_bias.expand(-1, -1, sequence, -1).contiguous()
    for index in SELECTED_LAYERS:
        _validate_runtime_mask(captures[index]["runtime_attention_mask"], additive_bias)

    for spec in SPECS:
        _build_direct_package(
            asset_root / spec.package_id,
            repo_root=repo_root,
            spec=spec,
            case_input=case_input,
            captures=captures,
            compact_bias=compact_bias,
            additive_bias=additive_bias,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        repo_root=ROOT,
        meta=ROOT / "cases/l3/text/bge_trec_covid_reranking/full/meta.json",
        checkpoint_cache=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
