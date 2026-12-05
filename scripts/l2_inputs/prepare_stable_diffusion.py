#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare two Stable Diffusion L2 packages from one generation.

One official SD-v1.4 generation over the frozen common COCO row captures
all six selected ResnetBlock2D boundaries.  Each logical input/source produces
one package whose shallow/middle/deep roles are modules, not extra dataset
observations.  The V5 capture, skip resolver and parity equations live in
``stable_diffusion_capture_helpers``.

The latent seed is execution-control state used to replay the selected trajectory;
preparation does not read scoring targets or expose the seed through handoff.
Fusion captures decoder and encoder-skip activations from the same U-Net invocation
and denoising stage. Concatenation uses aligned features without resizing the skip.
The boundary retains checkpoint GroupNorm, convolution/projection biases, SiLU,
optional shortcut and output scale; inference dropout is an identity operation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    SELF_CHECK_PANEL_PURPOSE,
    build_phase_precision_context,
    materialization_panel_purpose,
    select_materialization_item,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402
from scripts.l2_inputs.stable_diffusion_capture_helpers import (  # noqa: E402
    CHECKPOINT_ID,
    REVISION,
    SLOT,
    MSFF,
    PHASE,
    TCRC,
    WORKLOAD,
    activation_roles,
    assert_source_faithful,
    eligible_resnet_paths,
    fp16,
    hidden_latent,
    input_binding,
    load_pipeline,
    read_execution_control_panel,
    resnet_weight_roles,
    run_capture,
    semantic_scalars,
    similarity,
    skip_policy_of,
)

FORMAL_SELECTED_SAMPLE_ID = "coco_t2i_e1786c38160aa2acf9f5ee8e5d032de6"

GROUPS = (
    {
        "family": "composite_blocks",
        "case_id": "time_conditioned_residual_conv",
        "input_id": "latent_feature_map",
        "operation": TCRC,
        "fusion_only": False,
        "self_check_module": "down_blocks.0.resnets.1",
        "source_id": f"{SLOT}:CompVis-stable-diffusion-v1-4:{TCRC}",
        "package_id": "stable_diffusion_v5_time_conditioned_residual_conv_latent_feature_map_panel_v1",
        "expected": (
            ("shallow", 0, "down_blocks.0.resnets.0"),
            ("middle", 11, "up_blocks.0.resnets.1"),
            ("deep", 21, "up_blocks.3.resnets.2"),
        ),
    },
    {
        "family": "composite_blocks",
        "case_id": "multiscale_skip_feature_fusion",
        "input_id": "two_scale_features",
        "operation": MSFF,
        "fusion_only": True,
        "self_check_module": "up_blocks.0.resnets.1",
        "source_id": f"{SLOT}:CompVis-stable-diffusion-v1-4:{MSFF}",
        "package_id": "stable_diffusion_v5_multiscale_skip_feature_fusion_two_scale_features_panel_v1",
        "expected": (
            ("shallow", 0, "up_blocks.0.resnets.0"),
            ("middle", 6, "up_blocks.2.resnets.0"),
            ("deep", 11, "up_blocks.3.resnets.2"),
        ),
    },
)


def selected_depths(group: Mapping[str, Any]) -> list[dict[str, Any]]:
    if materialization_panel_purpose() == SELF_CHECK_PANEL_PURPOSE:
        return [
            {
                "role": "self_check",
                "execution_rank": 1,
                "module_path": group["self_check_module"],
            }
        ]
    return [
        {"role": role, "execution_rank": rank, "module_path": module_path}
        for role, rank, module_path in group["expected"]
    ]


def _weights(module: Any) -> dict[str, torch.Tensor]:
    values = dict(resnet_weight_roles(module)["weights"])
    policy = skip_policy_of(module)
    if policy == "identity":
        # Rank-preserving ABI sentinels.  They are not checkpoint parameters and
        # the frozen operator's identity branch never reads them.
        values["skip_weight"] = torch.empty((0, 0, 0, 0), dtype=torch.float16)
        values["skip_bias"] = torch.empty((0,), dtype=torch.float16)
    if values["skip_weight"].ndim != 4 or values["skip_bias"].ndim != 1:
        raise ValueError("V5 shortcut ABI ranks differ")
    return values


def _depth_scalars(module: Any) -> dict[str, Any]:
    values = semantic_scalars(module, TCRC)
    values.pop("operation")
    return values


def _boundary_input_dtypes(operation: str) -> dict[str, str]:
    if operation == MSFF:
        return {
            "condition": "float16",
            "decoder_feature": "float16",
            "encoder_skip": "float16",
        }
    return {"condition": "float16", "x": "float16"}


def _parity(
    operation: str,
    weights: Mapping[str, torch.Tensor],
    activations: Mapping[str, torch.Tensor],
    scalars: Mapping[str, Any],
    expected: torch.Tensor,
) -> dict[str, Any]:
    ci: dict[str, Any] = {
        name: value.cuda() for name, value in {**weights, **activations}.items()
    }
    ci.update(scalars)
    ci["operation"] = operation
    with torch.inference_mode():
        actual = structural_output({"operation": operation}, ci, torch.float16)
    return similarity(actual, expected.cuda())


def build_group_package(
    group: Mapping[str, Any],
    *,
    pipeline: Any,
    capture: Mapping[str, Any],
    asset_root: Path,
    selected: list[Mapping[str, Any]],
) -> None:
    eligible = eligible_resnet_paths(
        pipeline.unet, fusion_only=bool(group["fusion_only"])
    )
    live = tuple(
        (row["role"], int(row["execution_rank"]), eligible[int(row["execution_rank"])])
        for row in selected
    )
    expected_live = tuple(
        (row["role"], int(row["execution_rank"]), row["module_path"])
        for row in selected
    )
    if live != expected_live:
        raise RuntimeError(
            f"live V5 eligible order differs for {group['case_id']}: {live!r}"
        )

    resnets = capture["resnet_by_path"]
    step = 0
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    depth_scalars: dict[str, dict[str, Any]] = {}
    precision_contexts: dict[str, Any] = {}
    for selected_row in selected:
        role = selected_row["role"]
        path = selected_row["module_path"]
        module = resnets[path]
        assert_source_faithful(module)
        weights = _weights(module)
        activations = activation_roles(capture, group["operation"], path, step)[
            "activations"
        ]
        scalars = _depth_scalars(module)
        expected = fp16(capture["captures"][path][step]["output"])
        parity = _parity(group["operation"], weights, activations, scalars, expected)
        if parity.get("pass") is not True:
            raise RuntimeError(
                f"V5 {group['case_id']} {role} official parity failed: {parity}"
            )
        precision = build_phase_precision_context(
            {"weights": weights},
            {"activations": activations},
            slot=SLOT,
            checkpoint=CHECKPOINT_ID,
            revision=REVISION,
            workload=WORKLOAD,
            phase=PHASE,
        )
        precision["activation_directions"] = {
            "boundary_inputs": {
                "tensor_dtypes": _boundary_input_dtypes(group["operation"])
            }
        }
        weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        depth_scalars[role] = scalars
        precision_contexts[role] = precision

    write_package(
        asset_root / group["package_id"],
        package_id=group["package_id"],
        source_id=group["source_id"],
        family=group["family"],
        case_id=group["case_id"],
        input_id=group["input_id"],
        operation=group["operation"],
        semantic_scalars={"operation": group["operation"]},
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
        depth_semantic_scalars=depth_scalars,
        input_binding=input_binding(group["operation"]),
    )


def recapture(
    *,
    checkpoint: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("V5 panel capture requires CUDA; refusing proxy capture")
    if checkpoint.name != REVISION or not (checkpoint / "model_index.json").is_file():
        raise ValueError("V5 checkpoint snapshot identity differs")

    frozen_rows = read_execution_control_panel(data_root, count=3)
    grader_row = next(
        row for row in frozen_rows if row["sample_id"] == FORMAL_SELECTED_SAMPLE_ID
    )
    _, panel_row = select_materialization_item(
        frozen_rows,
        grader_index=frozen_rows.index(grader_row),
    )
    pipeline = load_pipeline(checkpoint)
    selected_by_case = {group["case_id"]: selected_depths(group) for group in GROUPS}
    selected_paths = {
        row["module_path"]
        for group in GROUPS
        for row in selected_by_case[group["case_id"]]
    }
    fusion_paths = {
        row["module_path"]
        for group in GROUPS
        if group["fusion_only"]
        for row in selected_by_case[group["case_id"]]
    }
    capture = run_capture(
        pipeline,
        prompt=panel_row["prompt"],
        latent=hidden_latent(panel_row["seed"]),
        selected_paths=selected_paths,
        fusion_paths=fusion_paths,
    )

    for group in GROUPS:
        build_group_package(
            group,
            pipeline=pipeline,
            capture=capture,
            asset_root=asset_root,
            selected=selected_by_case[group["case_id"]],
        )


def main() -> int:
    return run_capture_cli(recapture, checkpoint=None, data_root=None, asset_root=None)


if __name__ == "__main__":
    raise SystemExit(main())
