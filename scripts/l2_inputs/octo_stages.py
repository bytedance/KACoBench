#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Capture Octo activations in JAX and package them as PyTorch L2 inputs.

``capture`` runs in the frozen Octo/JAX environment.  It imports the final L3
loader, workload projection and forward wrapper and adds read-only Flax method
interceptors.  ``package`` runs in the normal PyTorch environment and only
assembles/validates panel-v1 payloads from that capture.  No model computation
is reconstructed by this tool.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SLOT = "R1"
CHECKPOINT = "rail-berkeley/octo-base"
REVISION = "39d6c88fdbbcf6f841481a7d732f68c612d04609"
WORKLOAD = "Octo v0.1.0 BridgeData debug action-chunk fidelity scoring panel"
PHASE = "policy_action_chunk"
PANEL_PURPOSE = os.environ.get("KACO_L2_PANEL_PURPOSE", "grader")
if PANEL_PURPOSE not in {"grader", "self_check"}:
    raise ValueError(f"unsupported L2 panel purpose: {PANEL_PURPOSE!r}")


def _selected_ranks(count: int) -> list[int]:
    if count < 1:
        raise ValueError("eligible module count must be positive")
    if PANEL_PURPOSE == "self_check":
        return [min(1, count - 1)]
    return sorted({0, count // 2, count - 1})


ROW_INDEX = 1 if PANEL_PURPOSE == "self_check" else 0
SEED_INDEX = 0
EXPECTED_COUNT = 64
ATTENTION_PACKAGE_ID = (
    "octo_r1_group_structured_causal_attention_"
    "task_observation_action_mask_fp32_v1_panel_v1"
)
STEM_PACKAGE_ID = (
    "octo_r1_weight_standardized_conv_groupnorm_relu_compact_stem_fp32_v1_panel_v1"
)
DEPTH_ROLES = (
    ("self_check",) if PANEL_PURPOSE == "self_check" else ("shallow", "middle", "deep")
)
ATTENTION_LAYERS = tuple(_selected_ranks(12))
STEM_RANKS = tuple(_selected_ranks(8))
CAPTURE_SCHEMA = "kaco_l2_octo_r1_final_l3_direct_hook_capture_v1"


def _npz_key(kind: str, role: str, name: str) -> str:
    return f"{kind}__{role}__{name}"


def _capture(args: argparse.Namespace) -> int:
    import flax.linen as nn
    from flax.traverse_util import flatten_dict
    import jax

    from kacobench.evaluation.l3.octo_action_fidelity import (
        load_public_panel,
        load_trusted_panel,
        model_inputs,
        public_row,
    )
    from kacobench.sandbox.octo_candidate_worker_main import (
        _forward_function,
        _load_model,
    )

    meta = json.loads(args.case_meta.read_text(encoding="utf-8"))
    recipe = meta.get("model_recipe") or {}
    if (
        meta.get("slot") != SLOT
        or meta.get("runner") != "octo_action_fidelity_reference"
        or recipe.get("model") != CHECKPOINT
        or recipe.get("revision") != REVISION
        or recipe.get("dtype") != "fp32"
        or (meta.get("parameters") or {}).get("phase") != PHASE
    ):
        raise RuntimeError("R1 final L3 case identity differs")
    formal_panel = ((meta.get("eval") or {}).get("protocol") or {}).get(
        "formal_panel"
    ) or {}
    for path, identity, role in (
        (args.input, formal_panel.get("input") or {}, "input"),
        (args.reference, formal_panel.get("reference") or {}, "reference"),
    ):
        from kacobench.evaluation.l3.octo_action_fidelity import verify_panel_member

        verify_panel_member(path, identity, expected_count=EXPECTED_COUNT)
    checkpoint_weight = args.checkpoint_dir / "300000/default/checkpoint"
    if not checkpoint_weight.is_file():
        raise FileNotFoundError(f"R1 checkpoint weight is absent: {checkpoint_weight}")

    public = load_public_panel(args.input, expected_count=EXPECTED_COUNT)
    trusted = load_trusted_panel(args.reference, expected_count=EXPECTED_COUNT)
    row = public_row(public, ROW_INDEX)
    observation, task = model_inputs(row)
    model = _load_model(args.checkpoint_dir, args.candidate_source)

    arrays: dict[tuple[str, str], np.ndarray] = {}
    encoder_order: list[str] = []
    stem_order: list[str] = []

    def save_array(path: str, role: str, value: Any) -> None:
        key = (path, role)
        if key in arrays:
            raise RuntimeError(f"duplicate direct-hook tensor {key}")
        arrays[key] = np.ascontiguousarray(np.asarray(value))

    def record_path(target: list[str], path: str, _value: Any) -> None:
        if path in target:
            raise RuntimeError(f"duplicate direct-hook execution path {path}")
        target.append(path)

    def callback(path: str, role: str, value: Any) -> None:
        jax.debug.callback(lambda x: save_array(path, role, x), value, ordered=True)

    def callback_path(target: list[str], path: str) -> None:
        jax.debug.callback(
            lambda x: record_path(target, path, x),
            np.asarray(0, dtype=np.int32),
            ordered=True,
        )

    selected_attention = set(ATTENTION_LAYERS)

    def interceptor(next_fun, method_args, method_kwargs, context):
        module = context.module
        path = module.scope.path_text
        name = type(module).__name__
        output = next_fun(*method_args, **method_kwargs)
        if context.method_name != "__call__":
            return output

        if name == "Encoder1DBlock":
            callback_path(encoder_order, path)
        elif name == "StdConv":
            callback_path(stem_order, path)
            callback(path, "input", method_args[0])
        elif name == "GroupNorm" and "/SmallStem16_0/" in path:
            callback(path, "output", output)
        elif name == "DenseGeneral":
            match = re.search(r"/encoderblock_(\d+)/.*?/(query|key|value|out)$", path)
            if match and int(match.group(1)) in selected_attention:
                projection = match.group(2)
                callback(
                    path,
                    "input" if projection == "out" else "output",
                    (method_args[0] if projection == "out" else output),
                )
        elif name == "Transformer":
            callback(path, "attention_mask", method_args[1])
        return output

    # This is the exact final L3 forward wrapper.  The interceptor adds only
    # ordered host copies; it does not replace any Octo module or operation.
    with nn.intercept_methods(interceptor):
        action = _forward_function(model)(
            observation, task, int(trusted.seeds[ROW_INDEX, SEED_INDEX])
        )
    action_array = np.ascontiguousarray(np.asarray(action))
    expected_action = np.ascontiguousarray(trusted.actions[ROW_INDEX, SEED_INDEX])
    if not np.array_equal(action_array, expected_action):
        rmse = float(
            np.sqrt(
                np.mean(
                    np.square(
                        action_array.astype(np.float64)
                        - expected_action.astype(np.float64)
                    )
                )
            )
        )
        raise RuntimeError(
            f"captured final L3 action differs from frozen reference: rmse={rmse}"
        )

    expected_encoder = [
        f"/octo_transformer/BlockTransformer_0/Transformer_0/encoderblock_{index}"
        for index in range(12)
    ]
    if encoder_order != expected_encoder:
        raise RuntimeError(f"R1 direct encoder census differs: {encoder_order}")
    if len(stem_order) != 8:
        raise RuntimeError(f"R1 direct SmallStem census differs: {stem_order}")

    transformer_path = "/octo_transformer/BlockTransformer_0/Transformer_0"
    attention_mask = arrays[(transformer_path, "attention_mask")]
    if attention_mask.shape != (1, 1, 658, 658) or attention_mask.dtype != np.bool_:
        raise RuntimeError(
            f"R1 final attention mask differs: {attention_mask.shape}/{attention_mask.dtype}"
        )

    flat_params = {
        "/" + "/".join(path): np.ascontiguousarray(np.asarray(value))
        for path, value in flatten_dict(model.params).items()
    }
    payload: dict[str, np.ndarray] = {"final_l3_attention_mask": attention_mask}

    for role, layer in zip(DEPTH_ROLES, ATTENTION_LAYERS):
        base = (
            f"/octo_transformer/BlockTransformer_0/Transformer_0/encoderblock_{layer}/"
            "MultiHeadDotProductAttention_0"
        )
        q = arrays[(base + "/query", "output")]
        k = arrays[(base + "/key", "output")]
        v = arrays[(base + "/value", "output")]
        context = arrays[(base + "/out", "input")]
        for name, value in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("official_context", context),
        ):
            if value.shape != (1, 658, 12, 64) or value.dtype != np.float32:
                raise RuntimeError(
                    f"R1 attention {name} differs at layer {layer}: {value.shape}/{value.dtype}"
                )
            payload[_npz_key("attention", role, name)] = value

    for role, rank in zip(DEPTH_ROLES, STEM_RANKS):
        conv_path = stem_order[rank]
        match = re.search(r"/(StdConv_(\d+))$", conv_path)
        if match is None:
            raise RuntimeError(f"R1 SmallStem path differs: {conv_path}")
        local_layer = int(match.group(2))
        parent = conv_path.rsplit("/", 1)[0]
        gn_path = parent + f"/GroupNorm_{local_layer}"
        x = arrays[(conv_path, "input")]
        official_output = np.maximum(arrays[(gn_path, "output")], 0.0)
        kernel_key = conv_path + "/kernel"
        conv_bias_key = conv_path + "/bias"
        scale_key = gn_path + "/scale"
        bias_key = gn_path + "/bias"
        missing = [
            key
            for key in (kernel_key, conv_bias_key, scale_key, bias_key)
            if key not in flat_params
        ]
        if missing:
            raise RuntimeError(f"R1 checkpoint parameter path differs: {missing}")
        payload[_npz_key("stem", role, "x_nhwc")] = x
        payload[_npz_key("stem", role, "raw_kernel_hwio")] = flat_params[kernel_key]
        payload[_npz_key("stem", role, "conv_bias")] = flat_params[conv_bias_key]
        payload[_npz_key("stem", role, "groupnorm_scale")] = flat_params[scale_key]
        payload[_npz_key("stem", role, "groupnorm_bias")] = flat_params[bias_key]
        payload[_npz_key("stem", role, "official_output_nhwc")] = official_output

    args.capture_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.capture_npz, **payload)
    # The JAX interpreter imports nothing from ``scripts``; write JSON inline.
    args.capture_json.write_text(
        json.dumps(
            {"schema": CAPTURE_SCHEMA, "status": "FINAL_L3_DIRECT_HOOK_CAPTURE_PASS"}
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def _similarity(actual: Any, expected: Any) -> dict[str, Any]:
    import torch

    if tuple(actual.shape) != tuple(expected.shape):
        return {
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "relative_l2": None,
            "cosine": None,
            "max_abs": None,
            "pass": False,
        }
    a = actual.detach().float().reshape(-1)
    b = expected.detach().float().reshape(-1)
    diff = a - b
    rel = float(
        torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(b).clamp_min(1e-12)
    )
    cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    max_abs = float(diff.abs().max())
    passed = bool(
        math.isfinite(rel)
        and math.isfinite(cosine)
        and rel <= 5e-4
        and cosine >= 0.999999
    )
    return {"relative_l2": rel, "cosine": cosine, "max_abs": max_abs, "pass": passed}


def _package(args: argparse.Namespace) -> int:
    import torch

    from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output
    from kacobench.evaluation.l2.frozen_l2_structures import structural_output
    from kacobench.inputs.l2.materialized_l2 import build_phase_precision_context
    from scripts.l2_inputs.capture_manifest import write_package

    capture = json.loads(args.capture_json.read_text(encoding="utf-8"))
    if (
        capture.get("schema") != CAPTURE_SCHEMA
        or capture.get("status") != "FINAL_L3_DIRECT_HOOK_CAPTURE_PASS"
    ):
        raise RuntimeError("R1 capture manifest is not a passed final-L3 capture")
    with np.load(args.capture_npz, allow_pickle=False) as archive:
        data = {name: np.ascontiguousarray(archive[name]) for name in archive.files}

    attention_activations: dict[str, dict[str, torch.Tensor]] = {}
    attention_precision: dict[str, Any] = {}
    bool_mask = torch.from_numpy(data["final_l3_attention_mask"])
    additive_bias = torch.where(
        bool_mask,
        torch.zeros((), dtype=torch.float32),
        torch.full((), float("-inf"), dtype=torch.float32),
    )
    for role in DEPTH_ROLES:
        q = (
            torch.from_numpy(data[_npz_key("attention", role, "q")])
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        k = (
            torch.from_numpy(data[_npz_key("attention", role, "k")])
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        v = (
            torch.from_numpy(data[_npz_key("attention", role, "v")])
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        official = (
            torch.from_numpy(data[_npz_key("attention", role, "official_context")])
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        activations = {"q": q, "k": k, "v": v, "additive_bias": additive_bias}
        predicted = pairwise_output(
            {"operation": "group_structured_causal_attention"},
            {**activations, "operation": "group_structured_causal_attention"},
            torch.float32,
        )
        parity = _similarity(predicted, official)
        if not parity["pass"]:
            raise RuntimeError(
                f"R1 attention direct source parity failed for {role}: {parity}"
            )
        precision = build_phase_precision_context(
            {"activations": activations},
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
                "tensor_dtypes": {name: "float32" for name in activations}
            }
        }
        attention_activations[role] = activations
        attention_precision[role] = precision

    write_package(
        args.asset_root / ATTENTION_PACKAGE_ID,
        package_id=ATTENTION_PACKAGE_ID,
        source_id="R1:Octo-Base:group_structured_causal_attention:legacy_left",
        family="pairwise_interaction",
        case_id="group_structured_causal_attention",
        input_id="task_observation_action_mask",
        operation="group_structured_causal_attention",
        semantic_scalars={"operation": "group_structured_causal_attention"},
        activations=attention_activations,
        precision_contexts=attention_precision,
        input_binding={
            "q": "activations.q",
            "k": "activations.k",
            "v": "activations.v",
            "additive_bias": "activations.additive_bias",
            "operation": "semantic_scalars.operation",
        },
    )

    # Materialize the SmallStem boundary from the same final-L3 forward.  Raw
    # checkpoint kernels remain in weights.pt: weight standardization is part of
    # the timed L2 computation, exactly as in Octo's StdConv implementation.
    stem_weights: dict[str, dict[str, torch.Tensor]] = {}
    stem_activations: dict[str, dict[str, torch.Tensor]] = {}
    stem_precision: dict[str, Any] = {}
    for role in DEPTH_ROLES:
        x = (
            torch.from_numpy(data[_npz_key("stem", role, "x_nhwc")])
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        raw = (
            torch.from_numpy(data[_npz_key("stem", role, "raw_kernel_hwio")])
            .permute(3, 2, 0, 1)
            .contiguous()
        )
        scale = torch.from_numpy(data[_npz_key("stem", role, "groupnorm_scale")])
        bias = torch.from_numpy(data[_npz_key("stem", role, "groupnorm_bias")])
        conv_bias = torch.from_numpy(data[_npz_key("stem", role, "conv_bias")])
        official = (
            torch.from_numpy(data[_npz_key("stem", role, "official_output_nhwc")])
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        current = structural_output(
            {"operation": "weight_standardized_conv_groupnorm_relu"},
            {
                "x": x,
                "raw_weight": raw,
                "conv_bias": conv_bias,
                "groupnorm_weight": scale,
                "groupnorm_bias": bias,
                "groups": 32,
                "stride": 2,
                "standardize_eps": 1e-5,
                "standardize_formula": "std_plus_eps",
                "norm_eps": 1e-6,
                "operation": "weight_standardized_conv_groupnorm_relu",
            },
            torch.float32,
        )
        parity = _similarity(current, official)
        # JAX and PyTorch convolution reductions are not bitwise identical.  The
        # direct contract check is governed by relative error here; cosine can
        # lose a few 1e-5 on sparse post-ReLU tensors despite sub-1e-6 relative
        # error.
        parity["pass"] = bool(
            parity["relative_l2"] is not None
            and parity["relative_l2"] <= 5e-6
            and parity["max_abs"] is not None
            and parity["max_abs"] <= 1e-4
        )
        if not parity["pass"]:
            raise RuntimeError(
                f"R1 SmallStem direct source parity failed for {role}: {parity}"
            )
        weights = {
            "raw_weight": raw,
            "conv_bias": conv_bias,
            "groupnorm_weight": scale,
            "groupnorm_bias": bias,
        }
        activations = {"x": x}
        precision = build_phase_precision_context(
            {"weights": weights, "activations": activations},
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
            "boundary_inputs": {"tensor_dtypes": {"x": "float32"}}
        }
        stem_weights[role] = weights
        stem_activations[role] = activations
        stem_precision[role] = precision

    write_package(
        args.asset_root / STEM_PACKAGE_ID,
        package_id=STEM_PACKAGE_ID,
        source_id="R1:Octo-Base:weight_standardized_conv_groupnorm_relu:compact_stem",
        family="regular_neighborhood_mixing",
        case_id="weight_standardized_conv_groupnorm_relu",
        input_id="compact_stem",
        operation="weight_standardized_conv_groupnorm_relu",
        semantic_scalars={
            "groups": 32,
            "stride": 2,
            "standardize_eps": 1e-5,
            "standardize_formula": "std_plus_eps",
            "norm_eps": 1e-6,
            "operation": "weight_standardized_conv_groupnorm_relu",
        },
        weights=stem_weights,
        activations=stem_activations,
        precision_contexts=stem_precision,
        input_binding={
            "x": "activations.x",
            "raw_weight": "weights.raw_weight",
            "conv_bias": "weights.conv_bias",
            "groupnorm_weight": "weights.groupnorm_weight",
            "groupnorm_bias": "weights.groupnorm_bias",
            "groups": "semantic_scalars.groups",
            "stride": "semantic_scalars.stride",
            "standardize_eps": "semantic_scalars.standardize_eps",
            "standardize_formula": "semantic_scalars.standardize_formula",
            "norm_eps": "semantic_scalars.norm_eps",
            "operation": "semantic_scalars.operation",
        },
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument(
        "--case-meta",
        type=Path,
        default=ROOT / "cases/l3/robotics/octo_bridge_action_fidelity/full/meta.json",
    )
    capture.add_argument("--checkpoint-dir", type=Path, required=True)
    capture.add_argument("--candidate-source", type=Path, required=True)
    capture.add_argument("--input", type=Path, required=True)
    capture.add_argument("--reference", type=Path, required=True)
    capture.add_argument("--capture-npz", type=Path, required=True)
    capture.add_argument("--capture-json", type=Path, required=True)
    package = sub.add_parser("package")
    package.add_argument("--capture-npz", type=Path, required=True)
    package.add_argument("--capture-json", type=Path, required=True)
    package.add_argument("--asset-root", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.mode == "capture":
        return _capture(args)
    return _package(args)


if __name__ == "__main__":
    raise SystemExit(main())
