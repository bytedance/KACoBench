#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen CNN/DailyMail train proxy and 512-row test panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import unicodedata
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.recipes import load_recipe
from kacobench.data_assets.manifest import (  # noqa: E402
    AssetError,
    canonical_json_bytes,
    download_verified_file,
    write_atomic,
    write_jsonl,
)


_RECIPE = load_recipe("cnndm")
HF_ID = _RECIPE["hf_id"]
REVISION = _RECIPE["revision"]
CONFIG = _RECIPE["config"]
SEED = 20_260_820
TRAIN_SHARD_ROWS = 95_705
TEST_ROWS = 11_490
PROXY_ROWS = 128
SCORING_ROWS = 512
FILES = _RECIPE["files"]

# These are the complete control/format characters observed in the pinned test
# asset. Newline is meaningful for ROUGE-Lsum and is deliberately preserved.
_FIXED_REMOVALS = frozenset(
    {"\u00ad", "\u200b", "\u200e", "\u200f", "\u202a", "\u202c", "\u202d", "\ufeff"}
)


def _source_url(repo_path: str) -> str:
    return f"https://huggingface.co/datasets/{HF_ID}/resolve/{REVISION}/{repo_path}"


def _stage(output_root: Path) -> Path:
    destination = output_root / "_sources" / f"cnndm_{REVISION}"
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        download_verified_file(
            url=_source_url(expected["repo_path"]),
            target=destination / name,
        )
    return destination


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def clean_frozen_text(value: Any, *, preserve_newlines: bool) -> str:
    """Apply the narrow cleanup frozen for the pinned 3.0.0 source bytes."""

    if type(value) is not str or not value:
        raise AssetError("CNN/DailyMail text must be a non-empty exact string")
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    value = "".join(ch for ch in value if ch not in _FIXED_REMOVALS)
    if not preserve_newlines:
        value = value.replace("\n", " ")
    for ch in value:
        category = unicodedata.category(ch)
        if category in {"Cc", "Cf", "Cs"} and ch != "\n":
            raise AssetError(f"unexpected control/format character U+{ord(ch):04X}")
    value = value.strip()
    if not value:
        raise AssetError("CNN/DailyMail text became empty after frozen cleanup")
    return value


def _validate_row(row: Any) -> dict[str, str]:
    return {
        "id": row["id"],
        "article": clean_frozen_text(row["article"], preserve_newlines=False),
        "highlights": clean_frozen_text(row["highlights"], preserve_newlines=True),
    }


def _hash_key(split: str, canonical_id: str) -> bytes:
    return hashlib.sha256(
        f"{SEED}:cnn_dailymail:3.0.0:{split}:{canonical_id}".encode("ascii")
    ).digest()


def _token_length(article: str) -> int:
    return len(article.split())


def _quartile_cuts(values: list[int]) -> tuple[int, int, int]:
    ordered = sorted(values)
    return tuple(ordered[(len(ordered) * numerator) // 4] for numerator in (1, 2, 3))


def _quartile(value: int, cuts: tuple[int, int, int]) -> int:
    return sum(value > cut for cut in cuts)


def _select_scoring(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], tuple[int, int, int]]:
    cuts = _quartile_cuts([_token_length(row["article"]) for row in rows])
    groups: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[_quartile(_token_length(row["article"]), cuts)].append(row)
    if set(groups) != {0, 1, 2, 3}:
        raise AssetError("CNN/DailyMail test quartiles are incomplete")
    selected: list[dict[str, str]] = []
    for quartile in range(4):
        ordered = sorted(
            groups[quartile], key=lambda row: (_hash_key("test", row["id"]), row["id"])
        )
        if len(ordered) < SCORING_ROWS // 4:
            raise AssetError("CNN/DailyMail test quartile is undersized")
        selected.extend(ordered[: SCORING_ROWS // 4])
    selected.sort(key=lambda row: (_hash_key("test", row["id"]), row["id"]))
    return selected, cuts


def _records(
    rows: list[dict[str, str]], split: str
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    inputs, references = [], []
    for row in rows:
        sample_id = (
            "cnndm_"
            + hashlib.sha256(f"{split}:{row['id']}".encode("ascii")).hexdigest()[:32]
        )
        inputs.append({"sample_id": sample_id, "article": row["article"]})
        references.append({"sample_id": sample_id, "summary": row["highlights"]})
    return inputs, references


def build(output_root: Path, source_root: Path | None = None) -> dict[str, Any]:
    source = _stage(source_root or output_root)
    train = [
        _validate_row(row) for row in _read_parquet(source / "train-00000.parquet")
    ]
    test = [_validate_row(row) for row in _read_parquet(source / "test.parquet")]
    if len(train) != TRAIN_SHARD_ROWS or len(test) != TEST_ROWS:
        raise AssetError("CNN/DailyMail source row count drifted")
    if len({row["id"] for row in train}) != len(train) or len(
        {row["id"] for row in test}
    ) != len(test):
        raise AssetError("CNN/DailyMail canonical ids are not unique")
    if {row["id"] for row in train}.intersection(row["id"] for row in test):
        raise AssetError("CNN/DailyMail train proxy universe overlaps test")

    proxy = sorted(train, key=lambda row: (_hash_key("train", row["id"]), row["id"]))[
        :PROXY_ROWS
    ]
    scoring, cuts = _select_scoring(test)
    proxy_inputs, proxy_references = _records(proxy, "train-proxy")
    scoring_inputs, scoring_references = _records(scoring, "test-scoring")
    processed = output_root / "cnndm_3_0_0_summarization"
    receipts: dict[str, dict[str, Any]] = {}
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
        "dataset_key": "cnndm_3_0_0_summarization",
        "source": {
            "repository": HF_ID,
            "revision": REVISION,
            "config": CONFIG,
            "files": [
                {
                    "path": name,
                    "repo_path": FILES[name]["repo_path"],
                }
                for name in sorted(FILES)
            ],
            "train_proxy_universe": "official train shard 00000/00003 only; 95,705 rows",
            "scoring_universe": "official test split; all 11,490 rows considered before selection",
        },
        "proxy": {
            "source_split": "train",
            "source_shard": "00000-of-00003",
            "selection": "first 128 by SHA256(seed:dataset:config:train:canonical_id), tie by canonical id",
            "selected_rows": PROXY_ROWS,
            "candidate_visible_during_development": True,
            "may_include_training_labels": True,
            "formal_candidate_mount": False,
            "input": receipts["proxy_inputs"],
            "reference": receipts["proxy_references"],
        },
        "scoring": {
            "source_split": "test",
            "selection": "four equal strata by cleaned article Unicode-whitespace-token-length quartile; 128 per quartile by SHA256(seed:dataset:config:test:canonical_id)",
            "selected_rows": SCORING_ROWS,
            "stratification_axes": ["article_unicode_whitespace_token_length_quartile"],
            "length_quartile_cuts": list(cuts),
            "allocation": {f"q{quartile}": SCORING_ROWS // 4 for quartile in range(4)},
            "candidate_visible_fields": ["current cleaned article"],
            "evaluator_only_fields": [
                "reference highlights",
                "sample identity",
                "panel membership/order",
                "future batches",
            ],
            "metric": "ROUGE-Lsum",
            "metric_recipe": "public rouge-score compatible sentence/newline-aware ROUGE-Lsum; reference newlines preserved",
            "input": receipts["scoring_inputs"],
            "reference": {**receipts["scoring_references"], "evaluator_only": True},
        },
        "normalization": {
            "source_only": True,
            "candidate_output_boundary_unchanged": True,
            "preserved": ["LF newline in highlights"],
            "replaced": {"TAB": "SPACE", "CRLF_or_CR": "LF"},
            "removed_codepoints": [
                "U+00AD",
                "U+200B",
                "U+200E",
                "U+200F",
                "U+202A",
                "U+202C",
                "U+202D",
                "U+FEFF",
            ],
            "unexpected_control_or_format_characters": "fail_closed",
        },
        "isolation": {
            "proxy_and_scoring_source_splits_disjoint": True,
            "input_and_reference_files_separate": True,
            "worker_receives_current_unlabeled_input_only": True,
        },
        "license": {
            "dataset_card_spdx": "Apache-2.0",
            "dataset_card_pinned": True,
            "underlying_news_content_rights_independently_verified": False,
            "redistribution_of_samples_claimed": False,
            "gate_reason": "dataset card license is pinned, but publisher article rights require release review",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    manifest = build(args.output_root, args.source_root)
    write_atomic(
        args.manifest
        or args.output_root / "cnndm_3_0_0_summarization" / "manifest.json",
        canonical_json_bytes(manifest),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
