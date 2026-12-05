#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare two ESM-1v L2 packages from the reference execution path.

The final L3 builder and evaluator own checkpoint discovery, ProteinGym loading,
assay grouping, token construction and the masked-marginal forward.  This
script attaches direct hooks, checks the layer execution order, and writes
fresh 0/16/32 panel tensors from that same real forward after an FP32 parity
replay of each depth.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402
from scripts.l2_inputs.esm1v_capture_helpers import (  # noqa: E402
    EXPECTED_LAYERS,
    GROUPS,
    SELECTED_LAYERS,
    SLOT,
    build_group_package,
)


META_PATH = (
    ROOT / "cases/l3/biology/esm1v_protein_fitness/proteingym_12_assay_full/meta.json"
)


def _capture_final_l3(
    case_input: Mapping[str, Any],
    group: list[dict[str, Any]],
    *,
    device: str,
) -> dict[int, dict[str, torch.Tensor]]:
    """Call the final L3 baseline once while hooks observe its real modules."""
    from kacobench.evaluation.l3.protein_formal import (
        _esm1v_batch,
        protein_dms_baseline,
    )

    model = case_input["module"]
    if len(model.layers) != EXPECTED_LAYERS:
        raise RuntimeError("final ESM-1v builder no longer exposes 33 encoder layers")
    execution_order: list[int] = []
    records: dict[int, dict[str, torch.Tensor]] = {
        index: {} for index in SELECTED_LAYERS
    }
    handles = []
    for layer_index, layer in enumerate(model.layers):
        handles.append(
            layer.register_forward_pre_hook(
                lambda _module, _args, index=layer_index: execution_order.append(index)
            )
        )
    for layer_index in SELECTED_LAYERS:
        layer = model.layers[layer_index]
        handles.extend(
            (
                layer.register_forward_pre_hook(
                    lambda _module, args, index=layer_index: records[index].__setitem__(
                        "hidden_tbc", args[0].detach().clone()
                    )
                ),
                layer.self_attn.register_forward_hook(
                    lambda _module, _args, output, index=layer_index: records[
                        index
                    ].__setitem__(
                        "attention_tbc",
                        (output[0] if isinstance(output, tuple) else output)
                        .detach()
                        .clone(),
                    )
                ),
                layer.register_forward_hook(
                    lambda _module, _args, output, index=layer_index: records[
                        index
                    ].__setitem__(
                        "layer_tbc",
                        (output[0] if isinstance(output, tuple) else output)
                        .detach()
                        .clone(),
                    )
                ),
            )
        )
    parameter_dtypes = sorted(
        {
            str(parameter.dtype).removeprefix("torch.")
            for parameter in model.parameters()
        }
    )
    if parameter_dtypes != ["float32"]:
        raise RuntimeError(f"final ESM parameter precision changed: {parameter_dtypes}")
    actual = dict(case_input)
    actual.update(_esm1v_batch(group, device=device))
    autocast_before = bool(torch.is_autocast_enabled())
    try:
        with torch.no_grad():
            scores = protein_dms_baseline(actual)
    finally:
        for handle in handles:
            handle.remove()
    if execution_order != list(range(EXPECTED_LAYERS)):
        raise RuntimeError(
            f"final ESM layer execution order changed: {execution_order}"
        )
    if not bool(torch.isfinite(scores).all()):
        raise RuntimeError(
            "final ESM masked-marginal forward returned non-finite scores"
        )
    required = {"hidden_tbc", "attention_tbc", "layer_tbc"}
    capture = {}
    for index, record in records.items():
        if set(record) != required:
            raise RuntimeError(f"final ESM capture is incomplete at layer {index}")
        if any(value.dtype != torch.float32 for value in record.values()):
            raise RuntimeError(f"final ESM boundary precision differs at layer {index}")
        capture[index] = {
            "hidden": record["hidden_tbc"].permute(1, 0, 2).contiguous(),
            "attention": record["attention_tbc"].permute(1, 0, 2).contiguous(),
            "layer": record["layer_tbc"].permute(1, 0, 2).contiguous(),
        }
    if autocast_before:
        raise RuntimeError(
            "final ESM workload unexpectedly entered with autocast enabled"
        )
    return capture


def conform(
    *,
    repo_root: Path,
    checkpoint: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("B2 L2 panel capture requires CUDA")
    from kacobench import asset_paths
    from kacobench.evaluation.l3.protein_dms_runtime.checkpoint import (
        CHECKPOINT_RELATIVE_PATH,
    )

    asset_paths.pin_checkpoint_cache(checkpoint, CHECKPOINT_RELATIVE_PATH)
    os.environ["KACO_DATASET_CACHE"] = str(data_root.parent)
    from kacobench.evaluation.l3.protein_formal import (
        ESM1V_TASK,
        _group_assays,
        build_protein_dms_case_input,
        load_protein_dms_examples,
    )

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta.get("slot") != SLOT or meta.get("reference_dtype") != "fp32":
        raise ValueError("final B2 meta identity/precision changed")
    case_input = build_protein_dms_case_input(
        meta,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    examples = load_protein_dms_examples(meta, max_examples=None, allow_download=False)
    groups = _group_assays(examples[ESM1V_TASK])
    if len(groups) != 12:
        raise RuntimeError("final ProteinGym workload no longer has 12 assays")
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    _row_selection_index, selected_group = select_materialization_item(groups)
    capture = _capture_final_l3(case_input, selected_group, device="cuda")
    for spec in GROUPS:
        build_group_package(
            spec,
            model=case_input["module"],
            capture=capture,
            asset_root=asset_root,
        )


def main() -> int:
    return run_capture_cli(
        conform,
        repo_root=ROOT,
        checkpoint=None,
        data_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
