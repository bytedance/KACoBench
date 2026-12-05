# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal L3 runtime for TREC-COVID cross-encoder reranking.

Dataset decoding and gold reduction stay in the trusted evaluator. The worker
receives public query/document token tensors and returns one finite score per
pair; qrels, positive positions and source identifiers never enter its ABI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import (
    CHECKPOINT_CACHE_DIR,
    CheckpointMissing,
    ModelRecipe,
)
from kacobench.evaluation.l3.frozen_io import hf_snapshot_dir


RERANK_TASK = "trec_covid_reranking"
RERANK_MODEL_TASK = "crossencoder_rerank"
BGE_RERANK_MODEL_ID = "BAAI/bge-reranker-large"
BGE_RERANK_REVISION = "55611d7bca2a7133960a6d3b71e083071bbfc312"
RERANK_BATCH_SIZE = 32
RERANK_MAX_LENGTH = 512
RERANK_TOP_K = 100

_RERANK_DATASET_KEY = "beir_trec_covid_anserini_bm25_top100"
_RERANK_INPUT_NAME = "processed/trec_covid_rerank_inputs.jsonl"
_RERANK_REFERENCE_NAME = "processed/trec_covid_rerank_references.jsonl"


_BGE_RERANK_CHECKPOINT_MEMBERS = (
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
)


class RetrievalRuntimeError(RuntimeError):
    """A frozen runtime identity, payload or result is invalid."""


@dataclass(frozen=True)
class CrossEncoderPanel:
    """Evaluator-owned frozen rerank payload and trusted qrels state."""

    pairs: tuple[Any, ...]
    state: Any


def _snapshot_path(repo_id: str, revision: str) -> Path:
    return hf_snapshot_dir(Path(CHECKPOINT_CACHE_DIR), repo_id, revision)


def _strict_checkpoint_members(
    root: Path, expected: Sequence[str], *, label: str
) -> Path:
    if not root.is_dir():
        raise CheckpointMissing(f"{label} snapshot is missing: {root}")
    for relative in expected:
        path = root / relative
        if not path.is_file():
            raise CheckpointMissing(f"{label} member is missing: {path}")
        if path.stat().st_size == 0:
            raise CheckpointMissing(f"{label} member is empty: {path}")
    return root


def _rerank_members(model: str, revision: str) -> tuple[str, ...]:
    if (model, revision) == (BGE_RERANK_MODEL_ID, BGE_RERANK_REVISION):
        return _BGE_RERANK_CHECKPOINT_MEMBERS
    raise CheckpointMissing(
        f"unsupported exact reranker checkpoint: {model}@{revision}"
    )


def _load_rerank_snapshot(
    model: str = BGE_RERANK_MODEL_ID, revision: str = BGE_RERANK_REVISION
) -> Path:
    return _strict_checkpoint_members(
        _snapshot_path(model, revision),
        _rerank_members(model, revision),
        label="CrossEncoder",
    )


def load_crossencoder_rerank_helper(
    recipe: ModelRecipe, *, allow_download: bool = True
) -> Any:
    del allow_download
    _rerank_members(recipe.model, recipe.revision)
    if str(recipe.dtype).lower() not in {"fp32", "float32"}:
        raise CheckpointMissing("reranker formal route requires fp32")
    root = _load_rerank_snapshot(recipe.model, recipe.revision)
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, use_fast=True
        )
    except Exception as exc:
        raise CheckpointMissing(
            f"could not load exact CrossEncoder tokenizer: {exc}"
        ) from exc
    if not getattr(tokenizer, "is_fast", False):
        raise CheckpointMissing("CrossEncoder route requires the frozen fast tokenizer")
    return tokenizer


def _load_crossencoder_model(
    *,
    device: str,
    model: str = BGE_RERANK_MODEL_ID,
    revision: str = BGE_RERANK_REVISION,
) -> Any:
    root = _load_rerank_snapshot(model, revision)
    try:
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(
            root, local_files_only=True, use_safetensors=True
        )
    except Exception as exc:
        raise CheckpointMissing(
            f"could not load exact CrossEncoder model: {exc}"
        ) from exc
    if int(getattr(model.config, "num_labels", 0)) != 1:
        raise CheckpointMissing("CrossEncoder checkpoint must expose one scalar logit")
    return model.to(device).eval()


def build_crossencoder_rerank_task_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
    model_loader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    del root, allow_download
    params = meta.get("parameters") or {}
    model_config = params.get("model_config") or {}
    recipe = ModelRecipe.from_mapping(dict(meta.get("model_recipe") or {}))
    _rerank_members(recipe.model, recipe.revision)
    if (
        str(recipe.dtype).lower() not in {"fp32", "float32"}
        or str(meta.get("reference_dtype", "")).lower() != "fp32"
    ):
        raise RetrievalRuntimeError("crossencoder rerank requires fp32")
    import torch

    model = (
        model_loader(device=device)
        if model_loader is not None
        else _load_crossencoder_model(
            device=device, model=recipe.model, revision=recipe.revision
        )
    )
    batch_size = int(params.get("batch_size", RERANK_BATCH_SIZE))
    max_length = int(params.get("max_length", RERANK_MAX_LENGTH))
    return {
        "input_ids": torch.zeros(
            (batch_size, max_length), dtype=torch.long, device=device
        ),
        "attention_mask": torch.ones(
            (batch_size, max_length), dtype=torch.long, device=device
        ),
        "token_type_ids": torch.zeros(
            (batch_size, max_length), dtype=torch.long, device=device
        ),
        "module": model,
        "batch_size": batch_size,
        "max_length": max_length,
        "model_kind": RERANK_MODEL_TASK,
        "model_config": {
            "task": RERANK_MODEL_TASK,
            "vocab_size": int(model_config.get("vocab_size", 30_522)),
        },
        "_dtype": torch.float32,
    }


def crossencoder_rerank_reference(case_input: Mapping[str, Any]) -> Any:
    output = case_input["module"](
        input_ids=case_input["input_ids"],
        attention_mask=case_input["attention_mask"],
        token_type_ids=case_input["token_type_ids"],
    ).logits
    return output.reshape(-1).float()


def _baseline_factory(
    fn: Callable[[Mapping[str, Any]], Any],
) -> Callable[..., Callable]:
    def factory(
        *, case_input: Mapping[str, Any], ref_dtype: Any | None = None
    ) -> Callable:
        del case_input, ref_dtype
        return fn

    return factory


make_crossencoder_rerank_baseline_fn = _baseline_factory(crossencoder_rerank_reference)


def _data_root() -> Path:
    try:
        cache = asset_paths.dataset_cache(required=True)
    except asset_paths.AssetRootUnset:
        raise RetrievalRuntimeError(
            "KACO_DATASET_CACHE is required for the frozen TREC-COVID rerank panel"
        ) from None
    return cache / _RERANK_DATASET_KEY


def _reject_constant(value: str) -> None:
    raise RetrievalRuntimeError(f"non-finite JSON constant is forbidden: {value}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RetrievalRuntimeError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _jsonl(raw: bytes, *, label: str, rows: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, line in enumerate(raw.splitlines()):
        if not line or len(line) > 200_000:
            raise RetrievalRuntimeError(f"{label} row {index} violates the line bound")
        try:
            value = json.loads(
                line.decode("utf-8", errors="strict"),
                object_pairs_hook=_no_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise RetrievalRuntimeError(f"invalid {label} row {index}: {exc}") from exc
        if type(value) is not dict:
            raise RetrievalRuntimeError(f"{label} row {index} must be an exact object")
        result.append(value)
    if len(result) != rows:
        raise RetrievalRuntimeError(f"{label} rows {len(result)} != frozen {rows}")
    return result


def load_crossencoder_rerank_examples(
    meta: Mapping[str, Any], *, max_examples: int | None = None
) -> dict[str, list[Any]]:
    from kacobench.evaluation.l3 import crossencoder_rerank as core

    recipe = ModelRecipe.from_mapping(dict(meta.get("model_recipe") or {}))
    _rerank_members(recipe.model, recipe.revision)
    root = _data_root()
    inputs = _jsonl(
        (root / _RERANK_INPUT_NAME).read_bytes(),
        label="TREC-COVID worker inputs",
        rows=5_000,
    )
    references = _jsonl(
        (root / _RERANK_REFERENCE_NAME).read_bytes(),
        label="TREC-COVID evaluator references",
        rows=5_000,
    )
    from kacobench.inputs.l3.public_panel import BGE_PUBLIC_QUERY_COUNT

    public_count = BGE_PUBLIC_QUERY_COUNT
    available = 50 - public_count
    cap = (
        max_examples
        if max_examples is not None
        else int((meta.get("eval") or {}).get("max_examples", available))
    )
    if type(cap) is not int or isinstance(cap, bool) or not 1 <= cap <= available:
        raise RetrievalRuntimeError(
            f"CrossEncoder max_examples must be an exact int in [1,{available}]"
        )
    start_row = public_count * RERANK_TOP_K
    selected_rows = cap * RERANK_TOP_K
    queries: dict[str, str] = {}
    documents: dict[str, str] = {}
    pools: dict[str, list[str]] = {}
    qrels: dict[str, dict[str, int]] = {}
    carrier_query_ids: set[str] = set()
    carrier_query_id: str | None = None
    carrier_query_text: str | None = None
    carrier_document_ids: set[str] = set()
    for expected_pair_id, (worker_row, reference_row) in enumerate(
        zip(inputs, references)
    ):
        if set(worker_row) != {"pair_id", "query_text", "document_text"}:
            raise RetrievalRuntimeError(
                f"worker input row {expected_pair_id} schema mismatch"
            )
        if set(reference_row) != {
            "candidate_rank",
            "document_id",
            "pair_id",
            "query_id",
            "relevance_grade",
        }:
            raise RetrievalRuntimeError(
                f"reference row {expected_pair_id} schema mismatch"
            )
        if (
            type(worker_row["pair_id"]) is not int
            or type(reference_row["pair_id"]) is not int
            or worker_row["pair_id"] != expected_pair_id
            or reference_row["pair_id"] != expected_pair_id
        ):
            raise RetrievalRuntimeError(
                "TREC-COVID pair ids are not exact contiguous carrier order"
            )
        for field in ("query_text", "document_text"):
            if type(worker_row[field]) is not str or not worker_row[field]:
                raise RetrievalRuntimeError(
                    f"TREC-COVID worker row {expected_pair_id} has an invalid {field}"
                )
        for field in ("query_id", "document_id"):
            if type(reference_row[field]) is not str or not reference_row[field]:
                raise RetrievalRuntimeError(
                    f"TREC-COVID reference row {expected_pair_id} has an invalid {field}"
                )
        candidate_rank = reference_row["candidate_rank"]
        relevance_grade = reference_row["relevance_grade"]
        expected_rank = expected_pair_id % RERANK_TOP_K + 1
        if type(candidate_rank) is not int or candidate_rank != expected_rank:
            raise RetrievalRuntimeError(
                f"TREC-COVID row {expected_pair_id} candidate_rank is not {expected_rank}"
            )
        if (
            type(relevance_grade) is not int
            or isinstance(relevance_grade, bool)
            or relevance_grade not in {0, 1, 2}
        ):
            raise RetrievalRuntimeError(
                f"TREC-COVID row {expected_pair_id} has an invalid relevance grade"
            )
        query_id = reference_row["query_id"]
        document_id = reference_row["document_id"]
        query_text = worker_row["query_text"]
        document_text = worker_row["document_text"]
        if candidate_rank == 1:
            if query_id in carrier_query_ids:
                raise RetrievalRuntimeError("TREC-COVID query blocks are not unique")
            carrier_query_ids.add(query_id)
            carrier_query_id = query_id
            carrier_query_text = query_text
            carrier_document_ids = set()
        elif query_id != carrier_query_id or query_text != carrier_query_text:
            raise RetrievalRuntimeError(
                "TREC-COVID query id/text drifted within a top-100 block"
            )
        if document_id in carrier_document_ids:
            raise RetrievalRuntimeError(
                "TREC-COVID candidate id repeated within a top-100 block"
            )
        carrier_document_ids.add(document_id)
        if not start_row <= expected_pair_id < start_row + selected_rows:
            continue
        if query_id not in queries:
            queries[query_id] = query_text
            pools[query_id] = []
            qrels[query_id] = {}
        elif queries[query_id] != query_text:
            raise RetrievalRuntimeError("TREC-COVID repeated query text drifted")
        if document_id in documents and documents[document_id] != document_text:
            raise RetrievalRuntimeError("TREC-COVID repeated document text drifted")
        documents[document_id] = document_text
        pools[query_id].append(document_id)
        qrels[query_id][document_id] = reference_row["relevance_grade"]
    if len(carrier_query_ids) != 50:
        raise RetrievalRuntimeError(
            "TREC-COVID carrier must contain exactly 50 query blocks"
        )
    pairs, state = core.prepare_crossencoder_rerank(
        queries=queries,
        documents=documents,
        candidate_pools=pools,
        qrels=qrels,
        candidate_top_k=RERANK_TOP_K,
    )
    return {RERANK_TASK: [CrossEncoderPanel(pairs, state)]}


def rerank_panel_from_rows(rows: Sequence[Mapping[str, Any]]) -> CrossEncoderPanel:
    """Reconstruct a public top-100 panel using the same formal reranking contract."""
    from kacobench.evaluation.l3 import crossencoder_rerank as core

    queries, documents, pools, qrels = {}, {}, {}, {}
    for row in rows:
        query_id, document_id = row["query_id"], row["document_id"]
        queries[query_id] = row["query_text"]
        documents[document_id] = row["document_text"]
        pools.setdefault(query_id, []).append(document_id)
        qrels.setdefault(query_id, {})[document_id] = row["relevance_grade"]
    pairs, state = core.prepare_crossencoder_rerank(
        queries=queries,
        documents=documents,
        candidate_pools=pools,
        qrels=qrels,
        candidate_top_k=RERANK_TOP_K,
    )
    return CrossEncoderPanel(pairs, state)


def _only_panel(by_task: Mapping[str, Any], task: str) -> Any:
    if (
        set(by_task) != {task}
        or type(by_task[task]) is not list
        or len(by_task[task]) != 1
    ):
        raise RetrievalRuntimeError(
            f"{task} requires exactly one frozen evaluator panel"
        )
    return by_task[task][0]


def _pair_batch(
    tokenizer: Any, pairs: Sequence[Any], *, max_length: int, device: str
) -> dict[str, Any]:
    import torch

    encoded = tokenizer(
        [pair.query_text for pair in pairs],
        [pair.document_text for pair in pairs],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    if "input_ids" not in encoded:
        raise RetrievalRuntimeError("CrossEncoder tokenizer returned no input_ids")
    ids = encoded["input_ids"].to(device=device, dtype=torch.long)
    mask = encoded.get("attention_mask")
    types = encoded.get("token_type_ids")
    mask = (
        torch.ones_like(ids)
        if mask is None
        else mask.to(device=device, dtype=torch.long)
    )
    types = (
        torch.zeros_like(ids)
        if types is None
        else types.to(device=device, dtype=torch.long)
    )
    if ids.shape != mask.shape or ids.shape != types.shape:
        raise RetrievalRuntimeError("CrossEncoder token tensor geometry mismatch")
    return {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}


def _call_forward(
    forward_fn: Callable[[Mapping[str, Any]], Any],
    case_input: Mapping[str, Any],
    tensors: Mapping[str, Any],
) -> Any:
    call = dict(case_input)
    call.update(tensors)
    return forward_fn(call)


def _rerank_accuracy(
    by_task: Mapping[str, Any],
    *,
    helper: Any,
    case_input: Mapping[str, Any],
    device: str,
    forward_batch: Callable[[dict[str, Any], list[dict[str, Any]]], Any],
) -> tuple[float, list[dict[str, Any]]]:
    import torch
    from kacobench.evaluation.l3 import crossencoder_rerank as core

    panel = _only_panel(by_task, RERANK_TASK)
    chunks = []
    batch_size = int(case_input["batch_size"])
    max_length = int(case_input["max_length"])
    for start in range(0, len(panel.pairs), batch_size):
        batch = panel.pairs[start : start + batch_size]
        tensors = _pair_batch(helper, batch, max_length=max_length, device=device)
        rows = [{"expected_batch": len(batch)}]
        chunks.append(
            forward_batch(tensors, rows)
            .detach()
            .to("cpu", dtype=torch.float64)
            .reshape(-1)
        )
    scores = torch.cat(chunks, dim=0)
    canonical = core.canonicalize_worker_scores(panel.pairs, scores)
    result = core.trusted_reduce_crossencoder_rerank(panel.state, canonical)
    headline = float(result["headline"])
    return headline, [
        {"task": RERANK_TASK, "acc": headline, "metrics": result["metrics"]}
    ]


def _in_process_batch_runner(
    forward_fn: Callable[[Mapping[str, Any]], Any], case_input: Mapping[str, Any]
) -> Callable[[dict[str, Any], list[dict[str, Any]]], Any]:
    return lambda tensors, rows: _call_forward(forward_fn, case_input, tensors)


def eval_crossencoder_rerank_accuracy(
    forward_fn: Callable,
    by_task: Mapping[str, Any],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    return _rerank_accuracy(
        by_task,
        helper=helper,
        case_input=case_input,
        device=device,
        forward_batch=_in_process_batch_runner(forward_fn, case_input),
    )


def isolated_retrieval_rerank_accuracy(
    proxy: Any,
    family: str,
    by_task: Mapping[str, Any],
    helper: Any,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    def worker(tensors: dict[str, Any], rows: list[dict[str, Any]]) -> Any:
        return proxy.run_accuracy(family=family, case_input_tensors=tensors, rows=rows)

    if family == RERANK_MODEL_TASK:
        return _rerank_accuracy(
            by_task,
            helper=helper,
            case_input=case_input,
            device=device,
            forward_batch=worker,
        )
    raise RetrievalRuntimeError(f"unsupported isolated retrieval family {family!r}")


def prepare_retrieval_rerank_timing(
    *,
    scored_by_task: Mapping[str, Any],
    helper: Any,
    case_input: Mapping[str, Any],
    params: Mapping[str, Any],
    ref_dtype: Any,
    baseline_fn: Callable | None,
    device: str,
    timed_input_seed: int | None = None,
    n_prompts: int | None = None,
) -> tuple[Callable, Callable, str]:
    """Fixed-geometry, secret-seed token timing for cross-encoder reranking."""

    del scored_by_task, helper, params, ref_dtype, baseline_fn, n_prompts  # fmt: skip
    import torch

    proto = case_input["input_ids"]
    vocab_size = int((case_input.get("model_config") or {}).get("vocab_size", 30_522))

    def input_for(index: int) -> Mapping[str, Any]:
        seed = (
            0
            if timed_input_seed is None
            else (int(timed_input_seed) + 1 + int(index)) % (2**63 - 1)
        )
        generator = torch.Generator(device=device).manual_seed(seed)
        ids = torch.randint(
            0,
            vocab_size,
            tuple(proto.shape),
            generator=generator,
            dtype=torch.long,
            device=device,
        )
        ci = dict(case_input)
        ci["input_ids"] = ids
        ci["attention_mask"] = torch.ones_like(ids)
        if "token_type_ids" in ci:
            ci["token_type_ids"] = torch.zeros_like(ids)
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "forward"


__all__ = [
    "RERANK_TASK",
    "RERANK_MODEL_TASK",
    "BGE_RERANK_MODEL_ID",
    "BGE_RERANK_REVISION",
    "RetrievalRuntimeError",
    "CrossEncoderPanel",
    "load_crossencoder_rerank_helper",
    "build_crossencoder_rerank_task_input",
    "crossencoder_rerank_reference",
    "make_crossencoder_rerank_baseline_fn",
    "load_crossencoder_rerank_examples",
    "eval_crossencoder_rerank_accuracy",
    "isolated_retrieval_rerank_accuracy",
    "prepare_retrieval_rerank_timing",
]
