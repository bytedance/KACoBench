#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare the InternImage DCNv3 L2 input from one reference forward."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.prepare_internimage import (  # noqa: E402
    DEPTH_ROLES,
    SLOT,
    _precision,
    _similarity,
    capture,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_clone as _cpu,
    run_capture_cli,
)
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import selected_eligible_ranks  # noqa: E402


PACKAGE_ID = "internimage_v3_projected_deformable_sampling_module_dynamic_offset_grid_fp32_v1_panel_v1"
SOURCE_ID = (
    f"{SLOT}:InternImage-T:projected_deformable_sampling_module:dynamic_offset_grid"
)
OPERATION = "projected_deformable_sampling_module"


def _weights(module: Any) -> dict[str, torch.Tensor]:
    norm = module.dw_conv[1][1]
    if module.center_feature_scale:
        raise RuntimeError(
            "active InternImage-T unexpectedly enables center feature scale"
        )
    return {
        "depthwise_weight": _cpu(module.dw_conv[0].weight),
        "depthwise_bias": _cpu(module.dw_conv[0].bias),
        "branch_norm_weight": _cpu(norm.weight),
        "branch_norm_bias": _cpu(norm.bias),
        "offset_weight": _cpu(module.offset.weight),
        "offset_bias": _cpu(module.offset.bias),
        "mask_weight": _cpu(module.mask.weight),
        "mask_bias": _cpu(module.mask.bias),
        "value_weight": _cpu(module.input_proj.weight),
        "value_bias": _cpu(module.input_proj.bias),
        "out_weight": _cpu(module.output_proj.weight),
        "out_bias": _cpu(module.output_proj.bias),
    }


def materialize(
    *,
    repo_root: Path,
    data_root: Path,
    checkpoint: Path,
    source_root: Path,
    asset_root: Path,
) -> None:
    _model, blocks, joint = capture(
        repo_root=repo_root,
        data_root=data_root,
        checkpoint=checkpoint,
        source_root=source_root,
    )
    captures = joint["dcn"]
    selected = tuple(selected_eligible_ranks(len(blocks)))
    weights_by_depth, activations_by_depth, precision_contexts = {}, {}, {}
    for role, rank in zip(DEPTH_ROLES, selected):
        _stage, _block_index, block = blocks[rank]
        module = block.dcn
        weights = _weights(module)
        activations = {"x": captures[rank]["x"]}
        scalars = {
            "points": int(module.kernel_size**2),
            "kernel_size": int(module.kernel_size),
            "groups": int(module.group),
            "stride": int(module.stride),
            "padding": int(module.pad),
            "dilation": int(module.dilation),
            "offset_scale": float(module.offset_scale),
            "norm_eps": float(module.dw_conv[1][1].eps),
            "operation": OPERATION,
        }
        actual = {
            **{name: tensor.cuda() for name, tensor in weights.items()},
            "x": activations["x"].cuda(),
            **scalars,
        }
        predicted = structural_output({"operation": OPERATION}, actual, torch.float32)
        expected = captures[rank]["official_output"].cuda()
        metrics = _similarity(predicted, expected)
        if not metrics["pass"]:
            raise RuntimeError(f"V3 DCNv3 parity failed at rank {rank}: {metrics}")
        weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        precision_contexts[role] = _precision(
            {"weights": weights, "activations": activations}
        )

    write_package(
        asset_root / PACKAGE_ID,
        package_id=PACKAGE_ID,
        source_id=SOURCE_ID,
        family="regular_neighborhood_mixing",
        case_id="projected_deformable_sampling_module",
        input_id="dynamic_offset_grid",
        operation=OPERATION,
        semantic_scalars={
            "points": 9,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "dilation": 1,
            "offset_scale": 1.0,
            "norm_eps": 1e-6,
            "operation": OPERATION,
        },
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
    )


def main() -> int:
    return run_capture_cli(
        materialize,
        repo_root=ROOT,
        data_root=None,
        checkpoint=None,
        source_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
