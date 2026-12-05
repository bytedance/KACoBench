# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal DNABERT embedding path for the frozen human-enhancer kNN task."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe
from kacobench.evaluation.l3.frozen_io import as_model_recipe, required_hf_snapshot


FAMILY = "frozen_sequence_knn"
TASK = "human_enhancer_classification"
MODEL_ID = "zhihan1996/DNA_bert_3"
MODEL_REVISION = "6531a531c2fba495bc9bf4ec6518f99ed0032fb1"
DATASET_KEY = "genomic_benchmarks_v1_human_enhancers_cohn"
DIMENSION = 768
K = 20
TEMPERATURE = 0.07


def _recipe(value: ModelRecipe | Mapping[str, Any]) -> ModelRecipe:
    recipe = as_model_recipe(value)
    if (recipe.model, recipe.revision) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("frozen sequence kNN requires the exact DNA_bert_3 revision")
    return recipe


def _snapshot(recipe: ModelRecipe) -> Path:
    path = required_hf_snapshot(
        MODEL_ID,
        recipe.revision,
        ValueError("set KACO_CHECKPOINT_CACHE"),
    )
    if not path.is_dir():
        raise ValueError("pinned DNA_bert_3 snapshot is absent")
    return path


def load_frozen_sequence_knn_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
) -> Any:
    del allow_download
    from transformers import BertTokenizer

    snapshot = _snapshot(_recipe(recipe))
    vocab = snapshot / "vocab.txt"
    if not vocab.is_file():
        raise ValueError("pinned DNA_bert_3 vocabulary is absent")
    tokenizer = BertTokenizer(str(vocab), do_lower_case=False)
    if tokenizer.do_lower_case or tokenizer.model_max_length < 500:
        raise ValueError("DNA_bert_3 tokenizer contract differs")
    return tokenizer


def build_frozen_sequence_knn_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    import torch
    from transformers import AutoModelForMaskedLM

    recipe = _recipe(meta.get("model_recipe") or {})
    snapshot = _snapshot(recipe)
    module = (
        AutoModelForMaskedLM.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
        .to(device)
        .eval()
    )
    sequence = ("ACGTGCAATGCC" * 42)[:500]
    tensors = sequence_input_tensors(
        {"sequence": sequence},
        load_frozen_sequence_knn_helper(recipe, allow_download=False),
        device=device,
    )
    return {
        **tensors,
        "module": module,
        "embedding_dim": DIMENSION,
        "batch_size": 1,
        "model_kind": "dnabert_cls_embedding",
        "_dtype": torch.float32,
    }


def frozen_sequence_embedding_baseline(case_input: Mapping[str, Any]) -> Any:
    output = case_input["module"](
        input_ids=case_input["input_ids"],
        attention_mask=case_input["attention_mask"],
        return_dict=True,
        output_hidden_states=True,
    )
    hidden_states = getattr(output, "hidden_states", None)
    if type(hidden_states) not in {tuple, list} or not hidden_states:
        raise ValueError("DNA_bert_3 masked-LM did not return hidden states")
    hidden = hidden_states[-1]
    return hidden[:, 0, :]


def make_frozen_sequence_knn_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return frozen_sequence_embedding_baseline


def _balanced_bank_indices(labels: Sequence[int]) -> list[int]:
    chosen, counts = [], {0: 0, 1: 0}
    for index, label in enumerate(labels):
        if label in counts and counts[label] < 10:
            chosen.append(index)
            counts[label] += 1
        if counts == {0: 10, 1: 10}:
            return chosen
    raise ValueError("frozen enhancer bank lacks both classes for k=20")


def load_frozen_sequence_knn_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    from kacobench.evaluation.l3.frozen_knn import _jsonl

    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != DATASET_KEY:
        raise ValueError("frozen enhancer dataset key differs")
    root = asset_paths.dataset_cache() / DATASET_KEY
    requested = None if max_examples is None else int(max_examples)
    if requested is not None and requested <= 0:
        raise ValueError("max_examples must be positive")
    rows: list[dict[str, Any]] = []
    for role, binding in (
        ("bank", asset["reference_bank"]),
        ("test", asset["scoring"]),
    ):
        public = _jsonl(
            root / binding["input"]["relative_path"],
            rows=binding["input"]["rows"],
        )
        trusted = _jsonl(
            root / binding["reference"]["relative_path"],
            rows=binding["reference"]["rows"],
        )
        labels = []
        for item, reference in zip(public, trusted, strict=True):
            sequence, sample_id, label = (
                item.get("sequence"),
                item.get("row_id"),
                reference.get("label"),
            )
            if (
                sample_id != reference.get("row_id")
                or type(sample_id) is not str
                or type(sequence) is not str
                or len(sequence) != 500
                or set(sequence) - set("ACGT")
                or type(label) is not int
                or isinstance(label, bool)
                or label not in {0, 1}
            ):
                raise ValueError("frozen enhancer input/reference schema differs")
            labels.append(label)
        if requested is None:
            selected = range(len(public))
        elif role == "bank":
            selected = _balanced_bank_indices(labels)
        else:
            selected = range(min(requested, len(public)))
        for index in selected:
            rows.append(
                {
                    "sample_id": public[index]["row_id"],
                    "role": role,
                    "sequence": public[index]["sequence"],
                    "label": labels[index],
                }
            )
    return {TASK: rows}


def sequence_input_tensors(
    example: Mapping[str, Any], tokenizer: Any, *, device: str
) -> dict[str, Any]:
    from kacobench.evaluation.l3.frozen_knn import dna_to_kmers

    encoded = tokenizer(
        dna_to_kmers(str(example["sequence"])),
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=512,
    )
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    if ids.shape != mask.shape or ids.shape[0] != 1 or not 1 <= ids.shape[1] <= 512:
        raise ValueError("DNA_bert_3 tokenized geometry differs")
    return {
        "input_ids": ids.to(
            device=device, dtype=__import__("torch").int64
        ).contiguous(),
        "attention_mask": mask.to(
            device=device, dtype=__import__("torch").int64
        ).contiguous(),
    }


def _embedding(output: Any) -> Any:
    import torch

    if (
        type(output) is not torch.Tensor
        or not output.is_floating_point()
        or output.layout is not torch.strided
        or tuple(output.shape) != (1, DIMENSION)
    ):
        raise ValueError("DNA_bert_3 output must be dense floating [1,768]")
    clean = output.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if (
        not bool(torch.isfinite(clean).all())
        or float(torch.linalg.vector_norm(clean)) <= 0
    ):
        raise ValueError("DNA_bert_3 embedding is non-finite or zero")
    return clean / torch.linalg.vector_norm(clean)


def _trusted_score(
    examples: Sequence[Mapping[str, Any]], embeddings: Sequence[Any]
) -> dict[str, Any]:
    from kacobench.evaluation.l3 import frozen_knn

    def split(role: str):
        selected = [
            (row, value)
            for row, value in zip(examples, embeddings, strict=True)
            if row["role"] == role
        ]
        state = frozen_knn.TrustedLabels(
            tuple(row["sample_id"] for row, _ in selected),
            tuple(int(row["label"]) for row, _ in selected),
        )
        carrier = json.dumps(
            [
                {"sample_id": row["sample_id"], "embedding": value.tolist()}
                for row, value in selected
            ],
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        return state, carrier

    bank_state, bank = split("bank")
    test_state, test = split("test")
    return frozen_knn.trusted_knn_mcc(
        bank_state, bank, test_state, test, k=K, temperature=TEMPERATURE
    )


def eval_frozen_sequence_knn_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError(f"frozen sequence kNN accepts only non-empty {TASK}")
    embeddings = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(sequence_input_tensors(example, helper, device=device))
        embeddings.append(_embedding(forward_fn(ci)))
    result = _trusted_score(by_task[TASK], embeddings)
    return float(result["score"]), [{"task": TASK, "acc": result["score"], **result}]


def isolated_frozen_sequence_knn_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    embeddings = []
    for example in examples:
        output = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=sequence_input_tensors(
                example, tokenizer, device=device
            ),
            rows=[{"expected_batch": 1, "embedding_dim": DIMENSION}],
        )
        embeddings.append(_embedding(output))
    result = _trusted_score(examples, embeddings)
    return float(result["score"]), [{"task": TASK, "acc": result["score"], **result}]


def prepare_frozen_sequence_knn_timing(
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
    del params, ref_dtype, baseline_fn, timed_input_seed, n_prompts
    examples = scored_by_task.get(TASK) or []
    if not examples:
        raise ValueError("frozen sequence timing requires a sequence")

    def input_for(index: int):
        ci = dict(case_input)
        ci.update(
            sequence_input_tensors(
                examples[int(index) % len(examples)], helper, device=device
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "embedding_forward"


__all__ = [
    "FAMILY",
    "TASK",
    "DIMENSION",
    "build_frozen_sequence_knn_case_input",
    "load_frozen_sequence_knn_helper",
    "load_frozen_sequence_knn_examples",
    "sequence_input_tensors",
    "frozen_sequence_embedding_baseline",
    "make_frozen_sequence_knn_baseline_fn",
    "eval_frozen_sequence_knn_accuracy",
    "isolated_frozen_sequence_knn_accuracy",
    "prepare_frozen_sequence_knn_timing",
]
