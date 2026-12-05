#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare five DeepSeek-OCR L2 packages from one OCR forward."""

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

from kacobench.evaluation.checkpoint import ModelRecipe  # noqa: E402
from kacobench.evaluation.l3.deepseek_document_formal import (  # noqa: E402
    TASK,
    load_deepseek_document_examples,
    prepare_deepseek_document_tensors,
)
from kacobench.evaluation.l3.l3_eval import l3_eval_spec_for  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    materialization_row_offset,
    selected_depth_roles,
    selected_eligible_ranks,
)
from kacobench.evaluation.l2.oracles.moe import _moe_dispatch_output  # noqa: E402
from kacobench.evaluation.l2.oracles.moe_shared import (  # noqa: E402
    _shared_expert_moe_path_output,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_clone as _cpu,
    dtype_name as _dtype,
    run_capture_cli,
)


SLOT = "M1-1"
CHECKPOINT = "deepseek-ai/DeepSeek-OCR"
REVISION = "9f30c71f441d010e5429c532364a86705536c53a"
WORKLOAD = "olmOCR-Bench frozen 21-page document generation panel"
PHASE = "document_generate"
ROUTER_CASTS = (
    {
        "location": "DeepseekV2MoEGate hidden input before router Linear",
        "input_dtype": "bfloat16",
        "compute_dtype": "float32",
        "output_dtype": "float32",
        "reason": "official gate explicitly casts hidden states to FP32 before F.linear",
    },
    {
        "location": "DeepseekV2MoEGate router weight before router Linear",
        "input_dtype": "bfloat16",
        "compute_dtype": "float32",
        "output_dtype": "float32",
        "reason": "official gate explicitly casts the checkpoint router weight to FP32",
    },
    {
        "location": "DeepseekV2MoEGate scoring softmax",
        "input_dtype": "bfloat16",
        "compute_dtype": "float32",
        "output_dtype": "float32",
        "reason": "official gate requests a FP32 softmax after the autocast BF16 router Linear",
    },
)
SHARED_ROUTER_BIAS_CAST = {
    "location": "shared-case ABI zero router bias before score addition",
    "input_dtype": "float32",
    "compute_dtype": "bfloat16",
    "output_dtype": "bfloat16",
    "reason": "the active checkpoint has no router bias; its exact-zero ABI placeholder must not promote autocast BF16 logits",
}


SPECS = {
    "attention_global": {
        "family": "pairwise_interaction",
        "case_id": "decomposed_2d_relative_position_attention",
        "input_id": "compact_grid",
        "operation": "decomposed_2d_relative_position_attention",
        "package_id": "deepseek_ocr_m1_1_decomposed_2d_relative_position_attention_compact_grid_bf16_autocast_v1_panel_v1",
        "source_id": "M1-1:DeepSeek-OCR:decomposed_2d_relative_position_attention:compact_grid",
    },
    "attention_window": {
        "family": "pairwise_interaction",
        "case_id": "decomposed_2d_relative_position_attention",
        "input_id": "windowed_nondivisible_grid",
        "operation": "decomposed_2d_relative_position_attention",
        "package_id": "deepseek_ocr_m1_1_decomposed_2d_relative_position_attention_windowed_nondivisible_grid_bf16_autocast_v1_panel_v1",
        "source_id": "M1-1:DeepSeek-OCR:decomposed_2d_relative_position_attention:windowed_nondivisible_grid",
    },
    "compression": {
        "family": "regular_neighborhood_mixing",
        "case_id": "two_stage_stride2_feature_compression",
        "input_id": "compact_grid",
        "operation": "two_stage_stride2_feature_compression",
        "package_id": "deepseek_ocr_m1_1_two_stage_stride2_feature_compression_compact_grid_bf16_autocast_v1_panel_v1",
        "source_id": "M1-1:DeepSeek-OCR:two_stage_stride2_feature_compression:compact_grid",
    },
    "routed": {
        "family": "conditional_routing",
        "case_id": "routed_expert_mixture",
        "input_id": "top6_nonrenormalized",
        "operation": "moe_path",
        "package_id": "deepseek_ocr_m1_1_routed_expert_mixture_top6_nonrenormalized_mixed_v1_panel_v1",
        "source_id": "M1-1:DeepSeek-OCR:routed_expert_mixture:top6_nonrenormalized",
    },
    "shared": {
        "family": "conditional_routing",
        "case_id": "routed_expert_mixture_with_shared_branch",
        "input_id": "top6_nonrenormalized_packed_shared",
        "operation": "shared_expert_moe_path",
        "package_id": "deepseek_ocr_m1_1_routed_expert_mixture_with_shared_branch_top6_nonrenormalized_packed_shared_mixed_v1_panel_v1",
        "source_id": "M1-1:DeepSeek-OCR:routed_expert_mixture_with_shared_branch:top6_nonrenormalized_packed_shared",
    },
}


def _panel_row_id(meta: Mapping[str, Any], data_root: Path, row_index: int) -> str:
    asset = meta["eval"]["dataset_asset"]
    binding = asset["input"]
    input_path = data_root / asset["dataset_key"] / binding["relative_path"]
    rows = [
        json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()
    ]
    if len(rows) != int(binding["rows"]) or not 0 <= row_index < len(rows):
        raise RuntimeError("M1-1 frozen input panel row count/index differs")
    return rows[row_index]["sample_id"]


def _selection(paths: list[str]) -> dict[str, Any]:
    ranks = selected_eligible_ranks(len(paths))
    names = selected_depth_roles(len(paths))
    return {
        "execution_order": paths,
        "selected": [
            {"depth_role": role, "module_path": paths[rank]}
            for role, rank in zip(names, ranks, strict=True)
        ],
    }


def _capture_final_forward(
    *,
    case_dir: Path,
    data_root: Path,
    row_index: int,
    device: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("M1-1 final-forward census requires CUDA")
    os.environ["KACO_DATASET_CACHE"] = str(data_root)
    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    recipe = ModelRecipe.from_mapping(meta["model_recipe"])
    if (
        meta.get("slot"),
        recipe.model,
        recipe.revision,
        recipe.dtype,
        (meta.get("parameters") or {}).get("phase"),
    ) != (SLOT, CHECKPOINT, REVISION, "bfloat16", "document_generate"):
        raise RuntimeError("M1-1 final L3 identity, precision or phase changed")

    row_id = _panel_row_id(meta, data_root, row_index)
    spec = l3_eval_spec_for(meta)
    helper = spec.load_helper(recipe, allow_download=False)
    case_input = spec.build_case_input(
        meta, case_dir, device=device, allow_download=False
    )
    examples = load_deepseek_document_examples(
        meta,
        max_examples=row_index + 1,
        allow_download=False,
    )[TASK]
    example = examples[row_index]
    if str(example["sample_id"]) != row_id:
        raise RuntimeError("M1-1 loader row identity differs from frozen panel")
    current = dict(case_input)
    current.update(
        prepare_deepseek_document_tensors(
            example,
            helper,
            case_input,
            device=device,
        )
    )
    baseline = spec.make_baseline_fn(
        case_input=case_input, ref_dtype=case_input["_dtype"]
    )
    wrapper = case_input["module"]
    checkpoint_model = wrapper.model
    if sorted({_dtype(value) for value in checkpoint_model.parameters()}) != [
        "bfloat16"
    ]:
        raise RuntimeError("M1-1 final checkpoint parameter dtype changed")

    sam = checkpoint_model.model.sam_model
    blocks = list(sam.blocks)
    global_paths = [
        f"model.sam_model.blocks.{i}.attn"
        for i, block in enumerate(blocks)
        if block.window_size == 0
    ]
    window_paths = [
        f"model.sam_model.blocks.{i}.attn"
        for i, block in enumerate(blocks)
        if block.window_size > 0
    ]
    moe_modules = [
        (i, layer.mlp)
        for i, layer in enumerate(checkpoint_model.model.layers)
        if type(layer.mlp).__name__ == "DeepseekV2MoE"
    ]
    moe_paths = [f"model.layers.{i}.mlp" for i, _ in moe_modules]
    expected_selections = {
        "global": _selection(global_paths),
        "window": _selection(window_paths),
        "moe": _selection(moe_paths),
        "compression": _selection(["model.sam_model.net_2 -> model.sam_model.net_3"]),
    }
    selected_paths = {
        kind: {row["module_path"] for row in value["selected"]}
        for kind, value in expected_selections.items()
    }

    executed: dict[str, list[str]] = {
        "global": [],
        "window": [],
        "moe": [],
        "compression": [],
    }
    attention_capture: dict[str, dict[str, Any]] = {}
    moe_capture: dict[str, dict[str, Any]] = {}
    compression: dict[str, Any] = {}
    call_counts: dict[str, int] = {}
    handles = []

    for index, block in enumerate(blocks):
        path = f"model.sam_model.blocks.{index}.attn"
        kind = "global" if block.window_size == 0 else "window"

        def block_pre(_module, args, *, p=path, k=kind):
            executed[k].append(p)
            if p in selected_paths[k]:
                attention_capture[p] = {
                    "block_input": args[0].detach().cpu().contiguous(),
                    "window_size": int(_module.window_size),
                }

        def norm_post(_module, _args, output, *, p=path, k=kind):
            if p in selected_paths[k]:
                attention_capture[p]["post_norm_grid"] = (
                    output.detach().cpu().contiguous()
                )

        def attn_post(_module, _args, output, *, p=path, k=kind):
            if p in selected_paths[k]:
                attention_capture[p]["attention_output_raw"] = (
                    output.detach().cpu().contiguous()
                )

        handles.append(block.register_forward_pre_hook(block_pre))
        handles.append(block.norm1.register_forward_hook(norm_post))
        handles.append(block.attn.register_forward_hook(attn_post))

    for layer_index, module in moe_modules:
        path = f"model.layers.{layer_index}.mlp"
        call_counts[path] = 0

        def moe_pre(_module, args, *, p=path):
            call_counts[p] += 1
            if call_counts[p] == 1:
                executed["moe"].append(p)
                if p in selected_paths["moe"]:
                    moe_capture[p] = {"input": args[0].detach().cpu().contiguous()}

        def gate_post(_module, _args, output, *, p=path):
            if call_counts[p] == 1 and p in selected_paths["moe"]:
                indices, weights, _aux = output
                moe_capture[p]["topk_indices"] = indices.detach().cpu().contiguous()
                moe_capture[p]["topk_weights"] = weights.detach().cpu().contiguous()

        def shared_post(_module, _args, output, *, p=path):
            if call_counts[p] == 1 and p in selected_paths["moe"]:
                moe_capture[p]["shared_output"] = output.detach().cpu().contiguous()

        def moe_post(_module, _args, output, *, p=path):
            if call_counts[p] == 1 and p in selected_paths["moe"]:
                full = output.detach().cpu().contiguous()
                moe_capture[p]["full_output"] = full
                moe_capture[p]["routed_output"] = (
                    full.float() - moe_capture[p]["shared_output"].float()
                ).to(full.dtype)

        handles.append(module.register_forward_pre_hook(moe_pre))
        handles.append(module.gate.register_forward_hook(gate_post))
        handles.append(module.shared_experts.register_forward_hook(shared_post))
        handles.append(module.register_forward_hook(moe_post))

    def net2_pre(_module, args):
        executed["compression"].append("model.sam_model.net_2 -> model.sam_model.net_3")
        compression["input"] = args[0].detach().cpu().contiguous()

    def net2_post(_module, _args, output):
        compression["intermediate"] = output.detach().cpu().contiguous()

    def net3_post(_module, _args, output):
        compression["output"] = output.detach().cpu().contiguous()

    handles.append(sam.net_2.register_forward_pre_hook(net2_pre))
    handles.append(sam.net_2.register_forward_hook(net2_post))
    handles.append(sam.net_3.register_forward_hook(net3_post))

    autocast_before = bool(torch.is_autocast_enabled())
    try:
        with torch.inference_mode():
            output = baseline(current)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    if not isinstance(output, torch.Tensor) or output.dtype is not torch.uint8:
        raise RuntimeError("M1-1 final baseline carrier changed")
    if autocast_before:
        raise RuntimeError("M1-1 final phase unexpectedly entered under autocast")
    for kind in ("global", "window", "moe", "compression"):
        expected = expected_selections[kind]["execution_order"]
        if executed[kind] != expected:
            raise RuntimeError(
                f"M1-1 {kind} direct execution census differs: {executed[kind]}"
            )

    for kind in ("global", "window"):
        for selected in expected_selections[kind]["selected"]:
            path = selected["module_path"]
            index = int(path.split(".")[3])
            capture = attention_capture[path]
            grid = capture["post_norm_grid"]
            raw_output = capture["attention_output_raw"]
            if kind == "window":
                height, width = grid.shape[1:3]
                window = int(blocks[index].window_size)
                pad_hw = (
                    height + (window - height % window) % window,
                    width + (window - width % window) % window,
                )
                source_module = sys.modules[type(blocks[index]).__module__]
                restored = (
                    source_module.window_unpartition(
                        raw_output.to(device),
                        window,
                        pad_hw,
                        (height, width),
                    )
                    .detach()
                    .cpu()
                    .contiguous()
                )
            else:
                restored = raw_output
            capture["restored_output"] = restored.detach().cpu().contiguous()
    return {
        "model": checkpoint_model,
        "eligible_census": expected_selections,
        "attention": attention_capture,
        "moe": moe_capture,
        "compression": compression,
    }


def _metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1).to(left.device)
    if left.shape != right.shape:
        raise RuntimeError(
            f"official parity shape changed: {left.shape} != {right.shape}"
        )
    delta = left - right
    rel = float(delta.norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    maximum = float(delta.abs().max())
    return {
        "relative_l2": rel,
        "cosine": cosine,
        "max_abs": maximum,
        "pass": bool(rel <= 2e-2 and cosine >= 0.999),
    }


def _precision(
    *,
    weights: Mapping[str, torch.Tensor],
    activations: Mapping[str, torch.Tensor],
    autocast: bool,
    explicit_casts: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    value = build_phase_precision_context(
        {"weights": weights, "activations": activations},
        slot=SLOT,
        checkpoint=CHECKPOINT,
        revision=REVISION,
        workload=WORKLOAD,
        phase=PHASE,
        autocast_enabled=autocast,
        autocast_device_type="cuda",
        autocast_dtype="bfloat16" if autocast else None,
        explicit_casts=explicit_casts,
    )
    value["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: _dtype(tensor) for name, tensor in sorted(activations.items())
            }
        }
    }
    return value


def _write_package(
    asset_root: Path,
    spec: Mapping[str, Any],
    *,
    weights: Mapping[str, Mapping[str, torch.Tensor]],
    activations: Mapping[str, Mapping[str, torch.Tensor]],
    scalars: Mapping[str, Any],
    precision: Mapping[str, Mapping[str, Any]],
) -> None:
    write_package(
        asset_root / spec["package_id"],
        package_id=spec["package_id"],
        source_id=spec["source_id"],
        family=spec["family"],
        case_id=spec["case_id"],
        input_id=spec["input_id"],
        operation=spec["operation"],
        semantic_scalars=scalars,
        weights=weights,
        activations=activations,
        precision_contexts=precision,
    )


def _attention_package(
    *, asset_root: Path, kind: str, bundle: Mapping[str, Any]
) -> None:
    spec = SPECS[f"attention_{kind}"]
    selected = bundle["eligible_census"][kind]["selected"]
    model = bundle["model"]
    modules = dict(model.named_modules())
    weights_by_depth, activations_by_depth, precision_by_depth = {}, {}, {}
    for row in selected:
        role, path = row["depth_role"], row["module_path"]
        module = modules[path]
        capture = bundle["attention"][path]
        grid = _cpu(capture["post_norm_grid"])
        weights = {
            "qkv_weight": _cpu(module.qkv.weight),
            "qkv_bias": _cpu(module.qkv.bias),
            "out_weight": _cpu(module.proj.weight),
            "out_bias": _cpu(module.proj.bias),
            "rel_height": _cpu(module.rel_pos_h),
            "rel_width": _cpu(module.rel_pos_w),
        }
        activations = {"hidden": grid.reshape(grid.shape[0], -1, grid.shape[-1])}
        scalars = {
            "height": int(grid.shape[1]),
            "width": int(grid.shape[2]),
            "window_size": int(capture["window_size"]),
            "heads": int(module.num_heads),
            "operation": spec["operation"],
        }
        actual = {
            **{k: v.cuda() for k, v in weights.items()},
            **{k: v.cuda() for k, v in activations.items()},
            **scalars,
        }
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted = pairwise_output(
                {"operation": spec["operation"]}, actual, torch.float32
            )
        expected = capture["restored_output"].cuda().reshape_as(predicted)
        metrics = _metrics(predicted, expected)
        if not metrics["pass"]:
            raise RuntimeError(
                f"M1-1 {kind} attention parity failed at {path}: {metrics}"
            )
        weights_by_depth[role], activations_by_depth[role] = weights, activations
        precision_by_depth[role] = _precision(
            weights=weights, activations=activations, autocast=True
        )
    scalars = {
        "height": 32,
        "width": 32,
        "window_size": 0 if kind == "global" else 14,
        "heads": int(modules[selected[0]["module_path"]].num_heads),
        "operation": spec["operation"],
    }
    _write_package(
        asset_root,
        spec,
        weights=weights_by_depth,
        activations=activations_by_depth,
        scalars=scalars,
        precision=precision_by_depth,
    )


def _compression_package(*, asset_root: Path, bundle: Mapping[str, Any]) -> None:
    spec = SPECS["compression"]
    model = bundle["model"]
    sam = model.model.sam_model
    capture = bundle["compression"]
    role = selected_depth_roles(1)[0]
    weights = {
        "first_weight": _cpu(sam.net_2.weight),
        "second_weight": _cpu(sam.net_3.weight),
    }
    activations = {"x": _cpu(capture["input"])}
    scalars = {"operation": spec["operation"]}
    actual = {
        **{k: v.cuda() for k, v in weights.items()},
        "x": activations["x"].cuda(),
        **scalars,
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = structural_output(
            {"operation": spec["operation"]}, actual, torch.float32
        )
    metrics = _metrics(predicted, capture["output"].cuda())
    if not metrics["pass"]:
        raise RuntimeError(f"M1-1 compression parity failed: {metrics}")
    precision = _precision(weights=weights, activations=activations, autocast=True)
    _write_package(
        asset_root,
        spec,
        weights={role: weights},
        activations={role: activations},
        scalars=scalars,
        precision={role: precision},
    )


def _moe_weights(module: Any, *, shared: bool) -> dict[str, torch.Tensor]:
    result = {
        "router": _cpu(module.gate.weight),
        "routed_gate" if shared else "gate": torch.stack(
            [_cpu(expert.gate_proj.weight) for expert in module.experts]
        ),
        "routed_up" if shared else "up": torch.stack(
            [_cpu(expert.up_proj.weight) for expert in module.experts]
        ),
        "routed_down" if shared else "down": torch.stack(
            [_cpu(expert.down_proj.weight) for expert in module.experts]
        ),
    }
    if shared:
        result.update(
            {
                "router_bias": torch.zeros(len(module.experts), dtype=torch.float32),
                "shared_gate": _cpu(module.shared_experts.gate_proj.weight),
                "shared_up": _cpu(module.shared_experts.up_proj.weight),
                "shared_down": _cpu(module.shared_experts.down_proj.weight),
            }
        )
    return result


def _moe_package(*, asset_root: Path, shared: bool, bundle: Mapping[str, Any]) -> None:
    spec = SPECS["shared" if shared else "routed"]
    selected = bundle["eligible_census"]["moe"]["selected"]
    modules = dict(bundle["model"].named_modules())
    weights_by_depth, activations_by_depth, precision_by_depth = {}, {}, {}
    for row in selected:
        role, path = row["depth_role"], row["module_path"]
        module, capture = modules[path], bundle["moe"][path]
        weights = _moe_weights(module, shared=shared)
        x = _cpu(capture["input"]).reshape(-1, capture["input"].shape[-1])
        activations = {"x": x}
        scalars = {
            "top_k": int(module.num_experts_per_tok),
            "normalize_topk_prob": bool(module.gate.norm_topk_prob),
            "routed_scaling_factor": float(module.gate.routed_scaling_factor),
            "operation": spec["operation"],
        }
        actual = {**{k: v.cuda() for k, v in weights.items()}, "x": x.cuda(), **scalars}
        if shared:
            actual["use_shared_expert_gate"] = False
            predicted = _shared_expert_moe_path_output(actual, dtype=torch.bfloat16)
            expected = capture["full_output"].cuda().reshape_as(predicted)
        else:
            predicted = _moe_dispatch_output(actual, dtype=torch.bfloat16)
            expected = capture["routed_output"].cuda().reshape_as(predicted)
        metrics = _metrics(predicted, expected)
        if not metrics["pass"]:
            raise RuntimeError(
                f"M1-1 {'shared' if shared else 'routed'} MoE parity failed at {path}: {metrics}"
            )
        weights_by_depth[role], activations_by_depth[role] = weights, activations
        precision_by_depth[role] = _precision(
            weights=weights,
            activations=activations,
            autocast=True,
            explicit_casts=ROUTER_CASTS
            + ((SHARED_ROUTER_BIAS_CAST,) if shared else ()),
        )
    scalars = {"top_k": 6, "operation": spec["operation"]}
    if shared:
        scalars.update(
            {
                "normalize_topk_prob": False,
                "routed_scaling_factor": 1.0,
                "operation": spec["operation"],
            }
        )
        scalars["use_shared_expert_gate"] = False
    _write_package(
        asset_root,
        spec,
        weights=weights_by_depth,
        activations=activations_by_depth,
        scalars=scalars,
        precision=precision_by_depth,
    )


def materialize(
    *,
    case: Path,
    data_root: Path,
    checkpoint_dir: Path,
    source_dir: Path,
    asset_root: Path,
) -> None:
    from kacobench import asset_paths
    from kacobench.evaluation.l3.deepseek_document_formal import (
        MODEL_ID as OCR_MODEL_ID,
        MODEL_REVISION as OCR_MODEL_REVISION,
    )

    asset_paths.pin_hf_snapshot(checkpoint_dir, OCR_MODEL_ID, OCR_MODEL_REVISION)
    asset_paths.pin_source_cache(source_dir, "kaco-olmocr-f7cfe4c")
    bundle = _capture_final_forward(
        case_dir=case,
        data_root=data_root,
        row_index=materialization_row_offset(),
        device="cuda:0",
    )
    _attention_package(asset_root=asset_root, kind="global", bundle=bundle)
    _attention_package(asset_root=asset_root, kind="window", bundle=bundle)
    _compression_package(asset_root=asset_root, bundle=bundle)
    _moe_package(asset_root=asset_root, shared=False, bundle=bundle)
    _moe_package(asset_root=asset_root, shared=True, bundle=bundle)


def main() -> int:
    return run_capture_cli(
        materialize,
        case=None,
        data_root=None,
        checkpoint_dir=None,
        source_dir=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
