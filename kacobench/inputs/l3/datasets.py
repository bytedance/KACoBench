# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Dataset recipes, cached records, and row conversion for L3 inputs.

Read local caches or download pinned sources when enabled. Resource preparation
and evaluation share the same conversion and sample-selection rules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from kacobench import asset_paths

# Gitignored local cache of processed records (holds real text; never committed). Defaults to a
# repo-internal path for non-contained runs; ``KACO_DATASET_CACHE``
# relocates it so a contained grading subprocess reads ONLY the per-case recipe projection the parent
# staged into a temp dir (the cache holds LABELS, so — unlike the public checkpoint cache — the
# maintainer's global dataset cache is never opened to the grading UID). Read at import time.
DATASET_CACHE_DIR = asset_paths.dataset_cache()


class DatasetMissing(RuntimeError):
    """Raised when a dataset cannot be loaded from cache or downloaded."""


# --------------------------------------------------------------------------- #
# Recipe                                                                      #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatasetRecipe:
    task: str
    hf_id: str
    revision: str
    split: str
    config_name: str | None
    processing: str
    max_examples: int | None = None
    carrier: str | None = None

    @classmethod
    def from_mapping(cls, d: dict[str, Any]) -> "DatasetRecipe":
        return cls(
            task=str(d["task"]),
            hf_id=str(d["hf_id"]),
            revision=str(d["revision"]),
            split=str(d["split"]),
            config_name=(str(d["config_name"]) if d.get("config_name") else None),
            processing=str(d["processing"]),
            max_examples=(
                int(d["max_examples"]) if d.get("max_examples") is not None else None
            ),
            carrier=(str(d["carrier"]) if d.get("carrier") else None),
        )


# --------------------------------------------------------------------------- #
# Per-task processing (raw HF row -> KACo record). Pure functions.            #
# --------------------------------------------------------------------------- #
def _preprocess_hellaswag(text: str) -> str:
    """Verbatim transcription of lm-eval ``hellaswag/utils.py:preprocess`` so our processed
    rows match the harness (required for leaderboard-comparable baselines)."""
    import re

    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def _process_hellaswag(row: dict[str, Any]) -> dict[str, Any]:
    ctx = row["ctx_a"] + " " + row["ctx_b"].capitalize()
    return {
        "task": "hellaswag",
        "context": _preprocess_hellaswag(row["activity_label"] + ": " + ctx),
        "choices": [_preprocess_hellaswag(e) for e in row["endings"]],
        "gold": int(row["label"]),
    }


def _process_arc_like(
    row: dict[str, Any], *, task: str, question_field: str
) -> dict[str, Any]:
    """Shared body for the ARC-family multiple-choice schema: a question + a ``choices`` dict of
    parallel ``{label, text}`` lists + an ``answerKey`` naming the correct label.
    ``labels.index(answerKey)`` maps the gold label to a 0-based index
    and tolerates either letter ("A".."E") or numeric ("1".."4") label sets, since it indexes the
    row's own label list. The headline normalization (acc / acc_norm) is carried per-task in the
    recipe, not chosen here."""
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    gold = labels.index(row["answerKey"])
    return {
        "task": task,
        "context": f"Question: {row[question_field]}\nAnswer:",
        "choices": list(texts),
        "gold": int(gold),
    }


def _process_arc_challenge(row: dict[str, Any]) -> dict[str, Any]:
    """ARC-Challenge (allenai/ai2_arc, config ARC-Challenge)."""
    return _process_arc_like(row, task="arc_challenge", question_field="question")


def _process_gsm8k(row: dict[str, Any]) -> dict[str, Any]:
    """GSM8K (openai/gsm8k, config ``main``): grade-school math word problems with a
    chain-of-thought reference solution. The raw ``answer`` field is the full CoT ending in a
    ``#### <number>`` line; the graded gold is the final number after ``####`` (commas stripped
    so ``1,000`` and ``1000`` compare equal).

    Record schema ``{task, question, gold_answer}`` — a generation shape, not the multiple-choice
    ``{context, choices, gold}``."""
    gold = str(row["answer"]).split("####")[-1].strip().replace(",", "")
    return {"task": "gsm8k", "question": str(row["question"]), "gold_answer": gold}


def process_sst2_row(row: dict[str, Any]) -> dict[str, Any]:
    """GLUE/SST-2 labeled row -> compact binary-classification record.

    The official test split has no public labels and therefore fails closed here; the benchmark
    scores the complete labeled validation split and uses separately declared train rows only for
    public calibration or evaluator-owned timing preparation.
    """
    if "sentence" not in row or "label" not in row:
        raise ValueError("SST-2 row requires sentence and label")
    text = str(row["sentence"]).strip()
    label = int(row["label"])
    if not text:
        raise ValueError("SST-2 sentence must be non-empty")
    if label not in (0, 1):
        raise ValueError(f"SST-2 label must be 0 or 1, got {label}")
    return {"task": "sst2", "text": text, "label": label}


_PROCESSORS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "hellaswag": _process_hellaswag,
    "arc_challenge": _process_arc_challenge,
    "gsm8k": _process_gsm8k,
    "sst2": process_sst2_row,
}


def process_rows(
    raw_rows: list[dict[str, Any]], processing: str
) -> list[dict[str, Any]]:
    """Apply the named processor to raw HF rows. Pure; unit-testable without downloading
    anything."""
    if processing not in _PROCESSORS:
        raise ValueError(f"unknown dataset processing={processing!r}")
    proc = _PROCESSORS[processing]
    return [proc(r) for r in raw_rows]


# --------------------------------------------------------------------------- #
# Cache I/O + load                                                            #
# --------------------------------------------------------------------------- #
def _cache_path(recipe: DatasetRecipe, cache_dir: Path) -> Path:
    key = f"{recipe.task}__{recipe.hf_id}__{recipe.revision}__{recipe.split}".replace(
        "/", "_"
    )
    return cache_dir / f"{key}.json"


def _download_and_process(
    recipe: DatasetRecipe,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch from Hugging Face at the pinned revision and process. ``datasets`` imported here
    so the module stays torch/datasets-free for unit tests.

    When ``limit`` is given (the calibration-proxy case), we request only that many rows via HF's
    deterministic split-slicing syntax (``"train[:128]"``) so only the needed shard(s) download.
    The slice ``"<split>[:N]"``
    is the deterministic prefix of the full split — identical rows whether the proxy was sliced
    or full-then-truncated.
    """
    try:
        from datasets import load_dataset
    except (
        Exception
    ) as exc:  # pragma: no cover - exercised only without the extra installed
        raise DatasetMissing(
            f"'datasets' not installed and {recipe.task} not cached; "
            f"pip install '.[datasets]' then run scripts/assets/build_dataset_cache.py"
        ) from exc
    split = recipe.split if limit is None else f"{recipe.split}[:{int(limit)}]"
    ds = load_dataset(
        recipe.hf_id,
        recipe.config_name,
        split=split,
        revision=recipe.revision,
    )

    return process_rows([dict(r) for r in ds], recipe.processing)


def load_examples(
    recipe: DatasetRecipe,
    *,
    max_examples: int | None = None,
    cache_dir: Path = DATASET_CACHE_DIR,
    allow_download: bool = True,
) -> list[dict[str, Any]]:
    """Load processed records for one task: from the gitignored cache if present, else
    download+process (when ``allow_download``) and cache, then truncate deterministically to
    ``max_examples`` (natural
    order at the pinned revision). Raises :class:`DatasetMissing` when absent and not downloadable.

    When a cap applies (``max_examples`` arg or ``recipe.max_examples`` — the calibration-proxy
    case), the DOWNLOAD itself is sliced to that many rows (``"<split>[:N]"``) so a proxy
    caches only the rows it keeps, not the whole train split. A pre-existing full cache is still
    truncated in-memory (the ``[:limit]`` below) for idempotency.
    """
    limit = max_examples if max_examples is not None else recipe.max_examples
    path = _cache_path(recipe, cache_dir)
    needs_cache_write = False
    if path.exists():
        records = json.loads(path.read_text())
    elif allow_download and recipe.carrier != "frozen_processed_cache":
        records = _download_and_process(recipe, limit=limit)
        needs_cache_write = True
    else:
        raise DatasetMissing(
            f"{recipe.task}: no cache at {path} and downloads disabled"
        )

    if not isinstance(records, list):
        raise DatasetMissing(f"{recipe.task}: dataset cache root must be a JSON list")

    if needs_cache_write:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records, ensure_ascii=False))

    if limit is not None:
        records = records[:limit]
    return records
