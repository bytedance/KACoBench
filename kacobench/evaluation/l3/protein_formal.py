# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal L3 route for ESM-1v protein fitness scoring.

The evaluator loads case assets and joins trusted fitness values.
The contained worker receives only protein token and mutation tensors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from kacobench import asset_paths

_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"

ESM1V_FAMILY = "protein_dms"
ESM1V_TASK = "proteingym_single_mutation_12_assays"


def _esm1v_modules():
    from kacobench.evaluation.l3.protein_dms_runtime import (
        checkpoint,
        data,
        evaluate,
        runner,
    )

    return checkpoint, data, evaluate, runner


def _first_exact_file(candidates: list[Path], validator: Any, *, label: str) -> Path:
    for path in candidates:
        if path.is_file():
            return validator(path)
    raise ValueError(f"exact {label} is absent; prepare it under KACO_CHECKPOINT_CACHE")


def _esm1v_checkpoint(meta: Mapping[str, Any]) -> Path:
    checkpoint, _, _, _ = _esm1v_modules()
    candidates: list[Path] = []
    base = asset_paths.checkpoint_cache()
    candidates.extend(
        (
            base / checkpoint.CHECKPOINT_RELATIVE_PATH,
            base / checkpoint.CHECKPOINT_MEMBER,
        )
    )
    return _first_exact_file(
        candidates, checkpoint.validate_checkpoint, label="ESM-1v checkpoint"
    )


# ---------------------------------------------------------------------------
# ESM-1v x ProteinGym
# ---------------------------------------------------------------------------


def _esm1v_token_map() -> dict[str, int]:
    # Frozen fair-esm ESM-1b ABI from the case-local runner.  The first four are
    # special tokens and residues begin at index four in this exact order.
    _, _, _, runner = _esm1v_modules()
    tokens = runner.EXPECTED_ALPHABET_PREFIX
    return {residue: tokens.index(residue) for residue in _RESIDUES}


def _esm1v_batch(rows: list[Mapping[str, Any]], *, device: str) -> dict[str, Any]:
    import torch

    if not rows:
        raise ValueError("ESM-1v requires at least one mutation")
    sequence = str(rows[0]["wildtype_sequence"])
    assay_id = str(rows[0]["assay_id"])
    if any(
        str(row["assay_id"]) != assay_id or str(row["wildtype_sequence"]) != sequence
        for row in rows
    ):
        raise ValueError(
            "ESM-1v batches must contain exactly one assay/wild-type sequence"
        )
    token_map = _esm1v_token_map()
    ids = [0] + [token_map[residue] for residue in sequence] + [2]
    positions, wildtypes, mutants = [], [], []
    for row in rows:
        position = int(row["position"])
        wt, mutant = str(row["wildtype_residue"]), str(row["mutant_residue"])
        if (
            not 1 <= position <= len(sequence)
            or sequence[position - 1] != wt
            or wt == mutant
        ):
            raise ValueError("ESM-1v mutation does not match its wild-type sequence")
        positions.append(position)
        wildtypes.append(token_map[wt])
        mutants.append(token_map[mutant])
    return {
        "input_ids": torch.tensor([ids], dtype=torch.int64, device=device).contiguous(),
        "positions": torch.tensor(
            positions, dtype=torch.int64, device=device
        ).contiguous(),
        "wildtype_token_ids": torch.tensor(
            wildtypes, dtype=torch.int64, device=device
        ).contiguous(),
        "mutant_token_ids": torch.tensor(
            mutants, dtype=torch.int64, device=device
        ).contiguous(),
    }


def build_protein_dms_case_input(
    meta: dict[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    _, _, _, runtime = _esm1v_modules()
    runtime.require_runtime_dependencies()
    import torch

    dev = torch.device(device)
    model, _alphabet = runtime._load_model(_esm1v_checkpoint(meta), dev)
    prototype = _esm1v_batch(
        [
            {
                "assay_id": "prototype",
                "wildtype_sequence": "A",
                "position": 1,
                "wildtype_residue": "A",
                "mutant_residue": "C",
            }
        ],
        device=device,
    )
    prototype.update(
        {"module": model, "model_kind": "esm1v_wt_marginals", "vocab_size": 33}
    )
    return prototype


def load_protein_dms_helper(_recipe: Any, *, allow_download: bool = True) -> None:
    del allow_download
    return None


def load_protein_dms_examples(
    meta: dict[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    _, data, _, _ = _esm1v_modules()
    try:
        cache = asset_paths.dataset_cache(required=True)
    except asset_paths.AssetRootUnset:
        raise ValueError(
            "KACO_DATASET_CACHE is required for the frozen ProteinGym panel"
        ) from None
    root = cache / data.DATASET_KEY
    dataset = data.load_frozen_proteingym(root)
    rows = []
    for inp, ref in zip(dataset.inputs, dataset.references, strict=True):
        if inp.variant_id != ref.variant_id:
            raise ValueError("ProteinGym input/reference identifiers are misaligned")
        rows.append(
            {
                "variant_id": inp.variant_id,
                "assay_id": inp.assay_id,
                "wildtype_sequence": inp.wildtype_sequence,
                "wildtype_residue": inp.wildtype_residue,
                "position": inp.position,
                "mutant_residue": inp.mutant_residue,
                "dms_score": float(ref.dms_score),
            }
        )
    from kacobench.inputs.l3.public_panel import proteingym_public_ids

    per_assay = int(meta["eval"]["self_check_fixture"]["per_assay"])
    public_ids = proteingym_public_ids(rows, per_assay)
    rows = [row for row in rows if row["variant_id"] not in public_ids]
    cap = len(rows) if max_examples is None else int(max_examples)
    if not 1 <= cap <= len(rows):
        raise ValueError(f"max_examples must be in [1,{len(rows)}]")
    return {ESM1V_TASK: rows[:cap]}


def protein_dms_baseline(case_input: Mapping[str, Any]):
    import torch

    output = case_input["module"](case_input["input_ids"])
    logits = (
        output.get("logits")
        if type(output) is dict
        else getattr(output, "logits", None)
    )
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape[:2]) != tuple(
        case_input["input_ids"].shape
    ):
        raise ValueError("ESM-1v model output lacks aligned logits")
    log_probs = torch.log_softmax(logits.float(), dim=-1)[0]
    positions = case_input["positions"]
    return (
        log_probs[positions, case_input["mutant_token_ids"]]
        - log_probs[positions, case_input["wildtype_token_ids"]]
    )


def _finite_scores(output: Any, expected: int):
    import torch

    if (
        type(output) is not torch.Tensor
        or output.layout is not torch.strided
        or not output.is_floating_point()
        or output.is_complex()
        or tuple(output.shape) not in {(expected,), (expected, 1)}
    ):
        raise ValueError(
            f"ESM-1v output must be a dense floating [{expected}] score vector"
        )
    values = output.detach().reshape(-1).to("cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("ESM-1v scores contain NaN/Inf")
    return values


def _group_assays(examples: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    for row in examples:
        if not groups or groups[-1][0]["assay_id"] != row["assay_id"]:
            groups.append([])
        groups[-1].append(row)
    return groups


def _dms_metric(examples: list[dict[str, Any]], predicted: list[float]):
    _, data, evaluate, _ = _esm1v_modules()
    inputs = tuple(
        data.DMSWorkerInput(
            row["variant_id"],
            row["assay_id"],
            row["wildtype_sequence"],
            row["wildtype_residue"],
            int(row["position"]),
            row["mutant_residue"],
        )
        for row in examples
    )
    refs = tuple(
        data.DMSReference(row["variant_id"], float(row["dms_score"]))
        for row in examples
    )
    selection = data.FrozenDMSSelection(inputs, refs)
    preds = [
        evaluate.VariantPrediction(row["variant_id"], float(score))
        for row, score in zip(examples, predicted, strict=True)
    ]
    metrics = evaluate.score_macro_spearman(selection, preds)
    rho = float(metrics["macro_mean_spearman"])
    return rho, metrics


def eval_protein_dms_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, list[dict[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del helper, normalization_by_task
    if set(by_task) != {ESM1V_TASK} or len(by_task[ESM1V_TASK]) < 2:
        raise ValueError(
            "ESM-1v formal metric requires at least two frozen ProteinGym mutations"
        )
    import torch

    predictions: list[float] = []
    for group in _group_assays(by_task[ESM1V_TASK]):
        ci = dict(case_input)
        ci.update(_esm1v_batch(group, device=device))
        with torch.no_grad():
            values = _finite_scores(forward_fn(ci), len(group))
        predictions.extend(float(value) for value in values.tolist())
    quality, metrics = _dms_metric(by_task[ESM1V_TASK], predictions)
    return quality, [{"task": ESM1V_TASK, "acc": quality, **metrics}]


def isolated_protein_dms_accuracy(
    proxy: Any, examples: list[dict[str, Any]], *, device: str
):
    predictions: list[float] = []
    for group in _group_assays(examples):
        stat = proxy.run_accuracy(
            family=ESM1V_FAMILY,
            case_input_tensors=_esm1v_batch(group, device=device),
            rows=[{"expected_variants": len(group)}],
        )
        predictions.extend(
            float(value) for value in _finite_scores(stat, len(group)).tolist()
        )
    quality, metrics = _dms_metric(examples, predictions)
    return quality, [{"task": ESM1V_TASK, "acc": quality, **metrics}]


def prepare_protein_dms_timing(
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
    examples = scored_by_task.get(ESM1V_TASK) or []
    if not examples:
        raise ValueError("ESM-1v timing requires frozen ProteinGym rows")
    prototype = _esm1v_batch(_group_assays(examples)[0], device=device)

    def input_for(index: int):
        import torch

        tensors = {key: value.clone() for key, value in prototype.items()}
        if timed_input_seed is not None:
            seed = (int(timed_input_seed) + 1 + int(index)) % (2**63 - 1)
            generator = torch.Generator(device=device).manual_seed(seed)
            ids = tensors["input_ids"]
            if ids.shape[1] > 2:
                residues = torch.tensor(
                    sorted(_esm1v_token_map().values()), device=device
                )
                choice = torch.randint(
                    0,
                    len(residues),
                    ids[:, 1:-1].shape,
                    generator=generator,
                    device=device,
                )
                ids[:, 1:-1] = residues[choice]
        ci = dict(case_input)
        ci.update(tensors)
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "forward"


__all__ = [
    name
    for name in globals()
    if name.startswith(("build_", "load_", "eval_", "isolated_", "prepare_"))
]
