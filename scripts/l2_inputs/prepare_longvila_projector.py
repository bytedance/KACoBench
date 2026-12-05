#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare the LongVILA video-projector L2 input."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.prepare_longvila import (  # noqa: E402
    _capture_one_final_forward,
    _cpu,
    _pin_assets,
    _precision_context,
    _similarity,
)
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402
from kacobench import dispatch  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    materialization_row_offset,
    selected_depth_roles,
)


PACKAGE_ID = (
    "longvila_vd1_spatial_2x2_token_downsample_projector_odd_edge_grid_fp16_v1_panel_v1"
)
SOURCE_ID = (
    "VD1:LongVILA-1.5B-256f:spatial_2x2_token_downsample_projector:odd_edge_grid"
)
OPERATION = "spatial_2x2_token_downsample_projector"
ROLE = selected_depth_roles(1)[0]


def materialize(
    *,
    meta: Path,
    repo_root: Path,
    data_root: Path,
    asset_root: Path,
    checkpoint_dir: Path,
    source_root: Path,
) -> None:
    _pin_assets(checkpoint_dir, source_root)
    if not torch.cuda.is_available():
        raise SystemExit("VD1 projector materialization requires CUDA")
    model, captures = _capture_one_final_forward(
        meta_path=meta,
        repo_root=repo_root,
        data_root=data_root,
        row_index=materialization_row_offset(),
    )
    projector = model.mm_projector
    layers = projector.layers
    if len(layers) != 5:
        raise RuntimeError("VD1 projector component count changed")
    tokens = captures["projector"]["tokens"]
    official_output = captures["projector"]["official_output"]
    if tokens.ndim != 3 or official_output.ndim != 3:
        raise RuntimeError("VD1 projector tensor ranks changed")
    side = math.isqrt(int(tokens.shape[1]))
    if side * side != int(tokens.shape[1]):
        raise RuntimeError("VD1 projector input is no longer a square token grid")

    # The projector is applied independently to every frame. A single real
    # frame is an exact resource slice of the executed module, not a proxy.
    activations = {"tokens": _cpu(tokens[:1])}
    expected = _cpu(official_output[:1])
    weights = {
        "norm_weight": _cpu(layers[1].weight),
        "norm_bias": _cpu(layers[1].bias),
        "in_weight": _cpu(layers[2].weight),
        "in_bias": _cpu(layers[2].bias),
        "out_weight": _cpu(layers[4].weight),
        "out_bias": _cpu(layers[4].bias),
    }
    if sorted(
        {str(value.dtype) for value in (*weights.values(), *activations.values())}
    ) != ["torch.float16"]:
        raise RuntimeError("VD1 projector boundary is no longer uniformly FP16")
    scalars = {
        "height": side,
        "width": side,
        "norm_eps": float(layers[1].eps),
        "operation": OPERATION,
    }
    actual = {
        **{name: value.cuda() for name, value in weights.items()},
        **{name: value.cuda() for name, value in activations.items()},
        **scalars,
    }
    case_meta = json.loads(
        (
            repo_root / "cases/l2/regular_neighborhood_mixing/"
            "spatial_2x2_token_downsample_projector/odd_edge_grid/meta.json"
        ).read_text(encoding="utf-8")
    )
    predicted = dispatch.torch_ref(case_meta, actual)
    parity = _similarity(predicted, expected.cuda())
    if not parity["pass"]:
        raise RuntimeError(f"VD1 projector parity failed: {parity}")

    precision = _precision_context(
        phase="video_generate.projector",
        activations=activations,
        weights=weights,
        states=None,
    )
    write_package(
        asset_root / PACKAGE_ID,
        package_id=PACKAGE_ID,
        source_id=SOURCE_ID,
        family="regular_neighborhood_mixing",
        case_id="spatial_2x2_token_downsample_projector",
        input_id="odd_edge_grid",
        operation=OPERATION,
        semantic_scalars=scalars,
        weights={ROLE: weights},
        activations={ROLE: activations},
        precision_contexts={ROLE: precision},
    )


def main() -> int:
    return run_capture_cli(
        materialize,
        meta=ROOT / "cases/l3/video/longvila_msrvtt/full/meta.json",
        repo_root=ROOT,
        data_root=None,
        asset_root=None,
        checkpoint_dir=None,
        source_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
