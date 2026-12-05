#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare four DNABERT L2 packages from one reference forward."""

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

from scripts.l2_inputs.capture_manifest import (
    load_capture_template,
    write_package,
)
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output
from kacobench.evaluation.l2.frozen_l2_structures import structural_output
from scripts.l2_inputs.dnabert_capture_helpers import (
    select_observations,
    attention_weights,
)
from scripts.l2_inputs.gelu_encoder_ffn_common import (
    bert_encoder_weight_roles,
    bert_ffn_weight_roles,
)
from kacobench.inputs.l2.materialized_l2 import (
    selected_depth_roles,
    selected_eligible_ranks,
)
from scripts.l2_inputs.capture_utils import run_capture_cli

LAYERS = tuple(selected_eligible_ranks(12))
ROLES = selected_depth_roles(12)
HEADS = 12

SPECS = (
    {
        "package_id": "dnabert_core_bidirectional_self_attention_plain_encode_fp32_v2_panel_v1",
        "case_id": "bidirectional_self_attention",
        "input_id": "plain_encode",
        "operation": "bidirectional_self_attention",
        "kind": "core",
    },
    {
        "package_id": "dnabert_module_bidirectional_mha_postnorm_source_fp32_v2_panel_v1",
        "case_id": "bidirectional_mha",
        "input_id": "postnorm_source",
        "operation": "bidirectional_mha",
        "kind": "attention",
    },
    {
        "package_id": "dnabert_b1_gelu_feed_forward_exact_gelu_panel_v1",
        "case_id": "gelu_feed_forward",
        "input_id": "exact_gelu",
        "operation": "gelu_feed_forward",
        "kind": "ffn",
    },
    {
        "package_id": "dnabert_b1_postnorm_gelu_encoder_single_sequence_fp32_v1_panel_v1",
        "case_id": "postnorm_gelu_encoder_layer",
        "input_id": "single_sequence_separate_qkv",
        "operation": "postnorm_gelu_encoder_layer_separate_qkv_all_bias",
        "kind": "encoder",
    },
)


def _capture(
    case_input: Mapping[str, Any],
    token_ids: list[int],
) -> dict[int, dict[str, torch.Tensor]]:
    from kacobench.evaluation.l3.frozen_sequence_knn_formal import (
        frozen_sequence_embedding_baseline,
    )

    model = case_input["module"]
    captures = {index: {} for index in LAYERS}
    handles = []
    for index in LAYERS:
        layer = model.bert.encoder.layer[index]
        attention = layer.attention.self
        handles.append(
            layer.register_forward_pre_hook(
                lambda _m, args, i=index: captures[i].update(
                    encoder_input=args[0].detach().clone()
                )
            )
        )
        handles.append(
            layer.register_forward_hook(
                lambda _m, _a, out, i=index: captures[i].update(
                    encoder_output=(out[0] if isinstance(out, tuple) else out)
                    .detach()
                    .clone()
                )
            )
        )
        handles.append(
            attention.register_forward_pre_hook(
                lambda _m, args, i=index: captures[i].update(
                    hidden=args[0].detach().clone()
                )
            )
        )
        for name in ("query", "key", "value"):

            def projection_hook(_m, _a, out, *, i=index, n=name):
                batch, sequence, hidden = out.shape
                captures[i][n[0]] = (
                    out.view(batch, sequence, HEADS, hidden // HEADS)
                    .transpose(1, 2)
                    .detach()
                    .clone()
                )

            handles.append(
                getattr(attention, name).register_forward_hook(projection_hook)
            )

        def attention_out(_m, _a, out, *, i=index):
            value = out[0] if isinstance(out, tuple) else out
            batch, sequence, hidden = value.shape
            captures[i]["official_context"] = (
                value.view(batch, sequence, HEADS, hidden // HEADS)
                .transpose(1, 2)
                .detach()
                .clone()
            )

        handles.append(attention.register_forward_hook(attention_out))
        handles.append(
            layer.attention.output.dense.register_forward_hook(
                lambda _m, _a, out, i=index: captures[i].update(
                    official_branch=out.detach().clone()
                )
            )
        )
        handles.append(
            layer.intermediate.register_forward_pre_hook(
                lambda _m, args, i=index: captures[i].update(
                    ffn_x=args[0].detach().clone()
                )
            )
        )
        handles.append(
            layer.output.dense.register_forward_hook(
                lambda _m, _a, out, i=index: captures[i].update(
                    ffn_out=out.detach().clone()
                )
            )
        )
    ids = torch.tensor([token_ids], device="cuda", dtype=torch.long)
    mask = torch.ones_like(ids)
    invocation = dict(case_input)
    invocation.update({"input_ids": ids, "attention_mask": mask})
    try:
        with torch.inference_mode():
            output = frozen_sequence_embedding_baseline(invocation)
    finally:
        for handle in handles:
            handle.remove()
    if not torch.isfinite(output).all():
        raise RuntimeError("B1 final forward produced non-finite logits")
    bias = torch.zeros(1, 1, 1, ids.shape[1], device="cuda", dtype=torch.float32)
    for values in captures.values():
        values["additive_bias"] = bias.clone()
    return captures


def _roles(
    spec: Mapping[str, Any],
    model: Any,
    layer_index: int,
    captured: Mapping[str, torch.Tensor],
):
    kind = spec["kind"]
    layer = model.bert.encoder.layer[layer_index]
    if kind == "core":
        return (
            None,
            {
                name: captured[name].detach().cpu().contiguous()
                for name in ("q", "k", "v", "additive_bias")
            },
            {"operation": spec["operation"]},
            captured["official_context"],
        )
    if kind == "attention":
        weights = attention_weights(model, layer_index)["weights"]
        activations = {
            "hidden": captured["hidden"],
            "additive_bias": captured["additive_bias"],
        }
        return (
            weights,
            {k: v.detach().cpu().contiguous() for k, v in activations.items()},
            {"heads": HEADS, "operation": spec["operation"]},
            captured["official_branch"],
        )
    if kind == "ffn":
        weights = bert_ffn_weight_roles(layer)["weights"]
        return (
            weights,
            {"x": captured["ffn_x"].detach().cpu().contiguous()},
            {"activation_variant": "exact", "operation": spec["operation"]},
            captured["ffn_out"],
        )
    weights = bert_encoder_weight_roles(layer)["weights"]
    activations = {
        "x": captured["encoder_input"],
        "additive_bias": captured["additive_bias"],
    }
    return (
        weights,
        {k: v.detach().cpu().contiguous() for k, v in activations.items()},
        {"heads": HEADS, "norm_eps": 1e-12, "operation": spec["operation"]},
        captured["encoder_output"],
    )


def _predict(spec: Mapping[str, Any], values: Mapping[str, Any]) -> torch.Tensor:
    case = spec["case_id"]
    meta = {"operation": spec["operation"]}
    if case in {"bidirectional_self_attention", "bidirectional_mha"}:
        return pairwise_output(meta, dict(values), torch.float32)
    if case == "gelu_feed_forward":
        return positionwise_output(meta, dict(values), torch.float32)
    return structural_output(meta, dict(values), torch.float32)


def materialize(
    *,
    repo_root: Path,
    checkpoint: Path,
    input_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("B1 direct panel materialization requires CUDA")
    from kacobench.evaluation.l3.frozen_sequence_knn_formal import (
        build_frozen_sequence_knn_case_input,
        load_frozen_sequence_knn_helper,
    )

    meta = json.loads(
        (
            repo_root / "cases/l3/biology/dnabert_human_enhancers/full/meta.json"
        ).read_text(encoding="utf-8")
    )
    from kacobench import asset_paths

    previous_cache = os.environ.get(asset_paths.CHECKPOINT_ENV)
    try:
        asset_paths.pin_hf_snapshot(
            checkpoint,
            meta["model_recipe"]["model"],
            meta["model_recipe"]["revision"],
        )
        tokenizer = load_frozen_sequence_knn_helper(
            meta["model_recipe"],
            allow_download=False,
        )
        rows = select_observations(input_root, tokenizer)
        if not rows:
            raise RuntimeError("B1 final workload returned no rows")
        from kacobench.inputs.l2.materialized_l2 import select_materialization_item

        _row_selection_index, token_ids = select_materialization_item(rows)
        case_input = build_frozen_sequence_knn_case_input(
            meta,
            repo_root,
            device="cuda",
            allow_download=False,
        )
    finally:
        if previous_cache is None:
            os.environ.pop(asset_paths.CHECKPOINT_ENV, None)
        else:
            os.environ[asset_paths.CHECKPOINT_ENV] = previous_cache
    model = case_input["module"]
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("B1 final checkpoint parameter precision changed")
    captures = _capture(case_input, token_ids)
    for spec in SPECS:
        template = load_capture_template(repo_root, spec["package_id"])
        weights_by_depth: dict[str, dict[str, torch.Tensor]] | None = {}
        activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
        semantic_scalars = None
        for role, layer_index in zip(ROLES, LAYERS, strict=True):
            weights, activations, scalars, expected = _roles(
                spec, model, layer_index, captures[layer_index]
            )
            semantic_scalars = scalars
            activations_by_depth[role] = activations
            if weights is None:
                weights_by_depth = None
            else:
                assert weights_by_depth is not None
                weights_by_depth[role] = {
                    name: value.detach().cpu().contiguous()
                    for name, value in weights.items()
                }
            runtime = {**activations, **scalars}
            if weights is not None:
                runtime.update(weights)
            predicted = _predict(
                spec,
                {
                    name: value.to("cuda") if isinstance(value, torch.Tensor) else value
                    for name, value in runtime.items()
                },
            )
            left, right = (
                predicted.float().reshape(-1),
                expected.float().reshape(-1),
            )
            relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
            cosine = float(F.cosine_similarity(left, right, dim=0))
            if relative_l2 > 1e-5 or cosine < 0.99999:
                raise RuntimeError(f"B1 {spec['case_id']}/{role} parity failed")
        assert semantic_scalars is not None
        write_package(
            asset_root / spec["package_id"],
            package_id=spec["package_id"],
            source_id=template["source_id"],
            family=template["family"],
            case_id=spec["case_id"],
            input_id=spec["input_id"],
            operation=spec["operation"],
            semantic_scalars=semantic_scalars,
            weights=weights_by_depth,
            activations=activations_by_depth,
            precision_contexts={role: template["precision_context"] for role in ROLES},
        )


def main() -> int:
    return run_capture_cli(
        materialize,
        repo_root=ROOT,
        checkpoint=None,
        input_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
