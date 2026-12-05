#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen HotpotQA distractor proxy and 1,000-row scoring panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.recipes import load_recipe
from kacobench.data_assets.manifest import (
    AssetError,
    canonical_json_bytes,
    write_atomic,
    write_jsonl,
)  # noqa: E402


_RECIPE = load_recipe("hotpotqa")
HF_ID = _RECIPE["hf_id"]
REVISION = _RECIPE["revision"]
FILES = _RECIPE["files"]
SEED = 20_260_820
TRAIN_ROWS = 90_447
VALIDATION_ROWS = 7_405
PROXY_ROWS = 128
SCORING_ROWS = 1_000


def _stage(output_root: Path) -> Path:
    destination = output_root / "_sources" / f"hotpotqa_{REVISION}"
    destination.mkdir(parents=True, exist_ok=True)
    if all((destination / name).is_file() for name in FILES):
        source_dir = destination
    else:
        from huggingface_hub import snapshot_download

        source_dir = Path(
            snapshot_download(
                repo_id=HF_ID,
                repo_type="dataset",
                revision=REVISION,
                allow_patterns=tuple(record["repo_path"] for record in FILES.values()),
                local_dir=output_root / "_downloads" / f"hotpotqa_{REVISION}",
            )
        )
    for name, expected in FILES.items():
        source = source_dir / name
        if not source.exists():
            source = source_dir / expected["repo_path"]
        target = destination / name
        if not target.exists():
            write_atomic(target, source.read_bytes())
    return destination


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _context_length(row: dict[str, Any]) -> int:
    context = row["context"]
    text = (
        " ".join(context["title"])
        + " "
        + " ".join(sentence for group in context["sentences"] for sentence in group)
    )
    return len(text.split())


def _answer_type(answer: str) -> str:
    normalized = answer.strip().lower()
    return normalized if normalized in ("yes", "no") else "span"


def _quartiles(values: list[int]) -> tuple[int, int, int]:
    ordered = sorted(values)
    return tuple(ordered[(len(ordered) * n) // 4] for n in (1, 2, 3))


def _length_bin(value: int, cuts: tuple[int, int, int]) -> int:
    return sum(value > cut for cut in cuts)


def _hash_key(sample_id: str) -> bytes:
    return hashlib.sha256(f"{SEED}:{sample_id}".encode("ascii")).digest()


def _stratified_select(
    rows: list[dict[str, Any]], total: int
) -> tuple[list[dict[str, Any]], dict[str, int], tuple[int, int, int]]:
    cuts = _quartiles([_context_length(row) for row in rows])
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            f"{_answer_type(row['answer'])}|q{_length_bin(_context_length(row), cuts)}"
        )
        groups[key].append(row)
    allocations = {
        key: (len(values) * total) // len(rows) for key, values in groups.items()
    }
    remaining = total - sum(allocations.values())
    remainders = sorted(
        groups,
        key=lambda key: (-(len(groups[key]) * total % len(rows)), key),
    )
    for key in remainders[:remaining]:
        allocations[key] += 1
    selected = []
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: (
                _hash_key(f"hotpotqa:distractor:validation:{row['id']}"),
                row["id"],
            ),
        )
        selected.extend(ordered[: allocations[key]])
    selected.sort(
        key=lambda row: (
            _hash_key(f"hotpotqa:distractor:validation:{row['id']}"),
            row["id"],
        )
    )
    if len(selected) != total:
        raise AssetError("HotpotQA stratified allocation failed")
    return selected, allocations, cuts


def _records(rows: list[dict[str, Any]], prefix: str) -> tuple[list[dict], list[dict]]:
    inputs, references = [], []
    for row in rows:
        sample_id = (
            "hotpot_"
            + hashlib.sha256(f"{prefix}:{row['id']}".encode("ascii")).hexdigest()[:32]
        )
        inputs.append(
            {
                "sample_id": sample_id,
                "question": row["question"],
                "context": row["context"],
            }
        )
        references.append(
            {
                "sample_id": sample_id,
                "answer": row["answer"],
                "answer_type": _answer_type(row["answer"]),
            }
        )
    return inputs, references


def build(output_root: Path, source_root: Path | None = None) -> dict[str, Any]:
    source = _stage(source_root or output_root)
    train = [
        row
        for name in ("train-00000.parquet", "train-00001.parquet")
        for row in _read_parquet(source / name)
    ]
    validation = _read_parquet(source / "validation.parquet")
    if (
        len(train) != TRAIN_ROWS
        or len(validation) != VALIDATION_ROWS
        or len({row["id"] for row in train + validation})
        != TRAIN_ROWS + VALIDATION_ROWS
    ):
        raise AssetError("HotpotQA train/validation universe drifted or overlaps")
    proxy = sorted(
        train,
        key=lambda row: (
            _hash_key(f"hotpotqa:distractor:train:{row['id']}"),
            row["id"],
        ),
    )[:PROXY_ROWS]
    scoring, allocations, cuts = _stratified_select(validation, SCORING_ROWS)
    proxy_inputs, proxy_references = _records(proxy, "train-proxy")
    scoring_inputs, scoring_references = _records(scoring, "validation-scoring")
    processed = output_root / "hotpotqa_distractor"
    receipts = {}
    for key, rows in (
        ("proxy_inputs", proxy_inputs),
        ("proxy_references", proxy_references),
        ("scoring_inputs", scoring_inputs),
        ("scoring_references", scoring_references),
    ):
        path = processed / f"{key}.jsonl"
        count, digest, size = write_jsonl(path, rows)
        receipts[key] = {
            "path": path.name,
            "rows": count,
            "bytes": size,
            "sha256": digest,
        }
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": "hotpotqa_distractor",
        "source": {
            "repository": HF_ID,
            "revision": REVISION,
            "config": "distractor",
            "files": [
                {
                    "path": name,
                    "repo_path": FILES[name]["repo_path"],
                }
                for name in sorted(FILES)
            ],
        },
        "proxy": {
            "source_split": "train",
            "selection": "SHA256(seed:canonical train id), tie by official id; first 128",
            "selected_rows": PROXY_ROWS,
            "candidate_visible_during_development": True,
            "may_include_training_labels": True,
            "formal_candidate_mount": False,
            "input": receipts["proxy_inputs"],
            "reference": receipts["proxy_references"],
        },
        "scoring": {
            "source_split": "validation",
            "selection": "proportional deterministic strata by answer type yes/no/span and context whitespace-token-length quartile; largest-remainder quota; SHA256(seed:canonical id)",
            "selected_rows": SCORING_ROWS,
            "stratification_axes": [
                "answer_type",
                "context_whitespace_token_length_quartile",
            ],
            "length_quartile_cuts": list(cuts),
            "allocation": allocations,
            "candidate_visible_fields": [
                "current question and ten supplied context paragraphs"
            ],
            "evaluator_only_fields": [
                "answer",
                "answer type",
                "sample identity",
                "future batches",
            ],
            "metric": "official-style normalized answer token F1",
            "input": receipts["scoring_inputs"],
            "reference": {**receipts["scoring_references"], "evaluator_only": True},
        },
        "isolation": {
            "proxy_and_scoring_source_splits_disjoint": True,
            "input_and_reference_files_separate": True,
            "worker_receives_current_unlabeled_input_only": True,
        },
        "license": {
            "spdx": "CC-BY-SA-4.0",
            "verified_from_pinned_dataset_card": True,
            "redistribution_of_samples_claimed": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    payload = canonical_json_bytes(build(args.output_root, args.source_root))
    if args.manifest_output:
        write_atomic(args.manifest_output, payload)
    write_atomic(args.output_root / "hotpotqa_distractor" / "manifest.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
