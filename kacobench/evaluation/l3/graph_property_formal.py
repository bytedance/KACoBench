# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal shared Graphormer x PCQM4Mv2 L3 route.

The candidate boundary carries only the seven tensors consumed by Graphormer.  Molecule
identifiers and HOMO--LUMO references remain in the trusted evaluator.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from kacobench import asset_paths

FAMILY = "graph_property_regression"
TASK = "pcqm4mv2_valid_hash_panel_4096"
GRAPH_KEYS = (
    "attn_bias",
    "attn_edge_type",
    "spatial_pos",
    "in_degree",
    "out_degree",
    "x",
    "edge_input",
)
_PUBLIC_TIMING_SMILES = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
_PUBLIC_SHAPE_CHECK_SMILES = (
    "CC(=O)NC1=CC=C(C=C1)O",
    "CCCCCCCCCCCCCCCCCC",
    "CCCCCCCCCCCCCCCCCCCCCCCC",
)


def _checkpoint_path(meta: Mapping[str, Any]) -> Path:
    from kacobench.evaluation.l3.graphormer_runtime import checkpoint

    candidates: list[Path] = []
    cache = asset_paths.checkpoint_cache()
    candidates.append(cache / checkpoint.CHECKPOINT_RELATIVE_PATH)
    for path in candidates:
        path = path.resolve()
        if path.is_file():
            return checkpoint.validate_checkpoint(path).path
    raise ValueError(
        "exact Graphormer checkpoint is absent; prepare the frozen "
        "checkpoint_best_pcqm4mv2.pt under KACO_CHECKPOINT_CACHE"
    )


def _asset_root(meta: Mapping[str, Any]) -> Path:
    del meta
    from kacobench.evaluation.l3.graphormer_runtime import data

    try:
        cache = asset_paths.dataset_cache(required=True)
    except asset_paths.AssetRootUnset:
        raise ValueError(
            "KACO_DATASET_CACHE is required for the frozen PCQM4Mv2 panel"
        ) from None
    return cache / data.DATASET_KEY


def _preprocess(molecule_id: str, smiles: str, *, index: int = 0):
    from kacobench.evaluation.l3.graphormer_runtime.graph_preprocess import (
        preprocess_raw_graph,
        restore_rdkit_2021_features,
        smiles_to_raw_graph,
    )

    raw = restore_rdkit_2021_features(molecule_id, smiles, smiles_to_raw_graph(smiles))
    return preprocess_raw_graph(raw, index=index)


def graph_batch(examples: list[Mapping[str, Any]], *, device: str) -> dict[str, Any]:
    """Build the label-free official-preprocessing tensor batch off clock."""
    from kacobench.evaluation.l3.graphormer_runtime.graph_preprocess import (
        collate_graphs,
    )

    if not examples:
        raise ValueError("Graphormer requires a non-empty example batch")
    graphs = [
        _preprocess(str(ex.get("molecule_id", "synthetic")), str(ex["smiles"]), index=i)
        for i, ex in enumerate(examples)
    ]
    batch = collate_graphs(graphs, multi_hop_max_dist=5)
    return {key: batch[key].contiguous().to(device) for key in GRAPH_KEYS}


def _synthetic_prototype(*, device: str) -> dict[str, Any]:
    # Keep one non-degenerate public 15-atom/multihop geometry for speed timing.
    return graph_batch([{"smiles": _PUBLIC_TIMING_SMILES}], device=device)


def public_graph_property_shape_inputs(
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> list[dict[str, Any]]:
    """Return label-free public inputs with distinct graph sizes for self-check."""

    inputs = []
    for index, smiles in enumerate(_PUBLIC_SHAPE_CHECK_SMILES):
        tensors = graph_batch(
            [{"molecule_id": f"public_shape_{index}", "smiles": smiles}],
            device=device,
        )
        prepared = dict(case_input)
        prepared.update(tensors)
        inputs.append(prepared)
    return inputs


def build_graph_property_case_input(
    meta: dict[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    from kacobench.evaluation.l3.graphormer_runtime.graphormer_torch import load_model

    module = load_model(_checkpoint_path(meta), device=device)
    out = _synthetic_prototype(device=device)
    out.update({"module": module, "model_kind": "graphormer_pcqm4mv2", "batch_size": 1})
    return out


def load_graph_property_helper(_recipe: Any, *, allow_download: bool = True) -> None:
    del allow_download
    return None


def load_graph_property_examples(
    meta: dict[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    from kacobench.evaluation.l3.graphormer_runtime.data import ROW_COUNT, load_panel

    cap = ROW_COUNT if max_examples is None else int(max_examples)
    if not 1 <= cap <= ROW_COUNT:
        raise ValueError(f"max_examples must be in [1,{ROW_COUNT}]")
    panel = load_panel(_asset_root(meta), max_examples=cap)
    rows = []
    for inp, ref in zip(panel.inputs, panel.references, strict=True):
        if inp.molecule_id != ref.molecule_id:
            raise ValueError("Graphormer input/reference identifiers are misaligned")
        rows.append(
            {
                "molecule_id": inp.molecule_id,
                "smiles": inp.smiles,
                "homolumogap_ev": float(ref.homolumogap_ev),
            }
        )
    return {TASK: rows}


def graphormer_baseline(case_input: Mapping[str, Any]):
    batch = {key: case_input[key] for key in GRAPH_KEYS}
    output = case_input["module"](batch)
    return output[:, 0, :].reshape(-1)


def validate_graph_property_predictions(output: Any, expected_batch: int):
    import torch

    if type(output) is not torch.Tensor or output.layout is not torch.strided:
        raise ValueError("Graphormer prediction must be an exact dense torch.Tensor")
    if (
        not output.is_floating_point()
        or output.is_complex()
        or tuple(output.shape) != (expected_batch,)
    ):
        raise ValueError(
            f"Graphormer prediction must be finite [{expected_batch}] floating values"
        )
    values = output.detach().to("cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Graphormer prediction contains NaN/Inf")
    return values


def eval_graph_property_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, list[dict[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del helper, normalization_by_task
    import torch

    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError(f"Graphormer formal route accepts only non-empty {TASK}")
    absolute_errors: list[float] = []
    for example in by_task[TASK]:
        tensors = graph_batch([example], device=device)
        ci = dict(case_input)
        ci.update(tensors)
        with torch.no_grad():
            prediction = validate_graph_property_predictions(forward_fn(ci), 1)
        absolute_errors.append(
            abs(float(prediction[0]) - float(example["homolumogap_ev"]))
        )
    mae = math.fsum(absolute_errors) / len(absolute_errors)
    if not math.isfinite(mae) or mae < 0:
        raise ValueError("invalid Graphormer MAE")
    return mae, [{"task": TASK, "acc": mae, "mae_ev": mae, "n": len(absolute_errors)}]


def prepare_graph_property_timing(
    *,
    scored_by_task,
    helper,
    case_input,
    params,
    ref_dtype,
    baseline_fn,
    device,
    timed_input_seed=None,
    n_prompts=None,
):
    del helper, params, ref_dtype, baseline_fn, n_prompts
    examples = scored_by_task.get(TASK) or []
    if not examples:
        raise ValueError("Graphormer timing requires a frozen example")
    # Speed timing deliberately retains one fixed geometry. Self-check separately exercises
    # several public graph sizes, while the frozen PCQM4Mv2 rows remain the sole input to
    # downstream-quality evaluation.
    prototype = _synthetic_prototype(device=device)

    def input_for(index: int):
        import torch

        tensors = {key: value.clone() for key, value in prototype.items()}
        if timed_input_seed is not None:
            seed = (int(timed_input_seed) + 1 + int(index)) % (2**63 - 1)
            generator = torch.Generator(device=device).manual_seed(seed)
            x = tensors["x"]
            mask = x.ne(0)
            noise = torch.randint(0, 7, x.shape, generator=generator, device=device)
            tensors["x"] = torch.where(mask, ((x - 1 + noise) % 4608) + 1, x)
        ci = dict(case_input)
        ci.update(tensors)
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "forward"


def isolated_graph_property_accuracy(
    proxy, examples: list[dict[str, Any]], *, device: str
):
    absolute_errors: list[float] = []
    for example in examples:
        stat = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=graph_batch([example], device=device),
            rows=[{"expected_batch": 1}],
        )
        value = validate_graph_property_predictions(stat, 1)
        absolute_errors.append(abs(float(value[0]) - float(example["homolumogap_ev"])))
    mae = math.fsum(absolute_errors) / len(absolute_errors)
    if not math.isfinite(mae) or mae < 0:
        raise ValueError("invalid Graphormer MAE")
    return mae, [{"task": TASK, "acc": mae, "mae_ev": mae, "n": len(absolute_errors)}]
