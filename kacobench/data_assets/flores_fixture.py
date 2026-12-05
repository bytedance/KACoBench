# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Pinned FLORES-200 dev fixture for optional NTREX translation self-checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tarfile
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import (
    AssetError,
    download_verified_file,
    write_jsonl,
)
from .self_check_fixtures import FIXED_SEED, stable_hash_order


DATASET_KEY = "flores200_eng_latn_zho_hans_dev_64_self_check"

_RECIPE = load_recipe("flores")
ARCHIVE = _RECIPE["archive"]
REPOSITORY = _RECIPE["repository"]
REPOSITORY_REVISION = _RECIPE["repository_revision"]
LICENSE = _RECIPE["license"]
README = _RECIPE["readme"]
MEMBERS = _RECIPE["members"]
EXPECTED_DEV_ROWS = 997
SELECTED_ROWS = 64
SELECTION_NAMESPACE = "flores200-dev-eng-zho-self-check-v1"


def stage_sources(raw_dir: Path) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    output: dict[str, Path] = {}
    for key, record in (
        ("archive", ARCHIVE),
        ("license", LICENSE),
        ("readme", README),
    ):
        target = raw_dir / record["path"]
        download_verified_file(url=record["url"], target=target)
        output[key] = target
    return output


def _member(archive_path: Path, record: dict[str, Any]) -> bytes:
    with tarfile.open(archive_path, "r:gz") as archive:
        member = next(
            member
            for member in archive.getmembers()
            if member.name.lstrip("./") == record["path"]
        )
        return archive.extractfile(member).read()


def _lines(payload: bytes, language: str) -> list[str]:
    rows = payload.decode("utf-8").splitlines()
    if len(rows) != EXPECTED_DEV_ROWS:
        raise AssetError(f"FLORES {language} row universe drifted")
    return rows


def select_ordinals() -> tuple[int, ...]:
    identities = tuple(str(index) for index in range(EXPECTED_DEV_ROWS))
    return tuple(
        int(value)
        for value in stable_hash_order(identities, namespace=SELECTION_NAMESPACE)[
            :SELECTED_ROWS
        ]
    )


def process_sources(paths: dict[str, Path], output_dir: Path) -> dict[str, Any]:
    English = _lines(_member(paths["archive"], MEMBERS["eng_Latn"]), "eng_Latn")
    Chinese = _lines(_member(paths["archive"], MEMBERS["zho_Hans"]), "zho_Hans")
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    commitment = hashlib.sha256()
    for ordinal in select_ordinals():
        sample_id = (
            "flrf_"
            + hashlib.sha256(
                f"{FIXED_SEED}|flores-fixture-v1|{ordinal}".encode("ascii")
            ).hexdigest()[:32]
        )
        inputs.append({"sample_id": sample_id, "source_text": English[ordinal]})
        references.append({"sample_id": sample_id, "reference_text": Chinese[ordinal]})
        commitment.update(f"{ordinal}\n".encode("ascii"))
    output_dir.mkdir(parents=True, exist_ok=True)
    n1, sha1, bytes1 = write_jsonl(output_dir / "inputs.jsonl", inputs)
    n2, sha2, bytes2 = write_jsonl(output_dir / "references.jsonl", references)
    return {
        "input": {
            "relative_path": "inputs.jsonl",
            "rows": n1,
            "bytes": bytes1,
            "sha256": sha1,
            "contains_references": False,
        },
        "reference": {
            "relative_path": "references.jsonl",
            "rows": n2,
            "bytes": bytes2,
            "sha256": sha2,
            "self_check_evaluator_only": True,
        },
        "statistics": {"selection_commitment_sha256": commitment.hexdigest()},
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_kind": "optional_self_check_fixture_manifest",
        "dataset_key": DATASET_KEY,
        "status": "PASS",
        "fixture_kind": "task_metric",
        "fixed_seed": FIXED_SEED,
        "benchmark_boundary": {
            "optional": True,
            "included_in_benchmark_score": False,
            "may_be_reported_as_formal_task_quality": False,
            "derived_from_scoring_panel": False,
            "formal_candidate_mount": False,
        },
        "source": {
            "dataset": "FLORES-200",
            "config": "eng_Latn-zho_Hans",
            "split": "dev",
            "archive": dict(ARCHIVE),
            "members": {key: dict(value) for key, value in MEMBERS.items()},
            "repository": REPOSITORY,
            "repository_revision": REPOSITORY_REVISION,
            "license_file": dict(LICENSE),
            "readme_file": dict(README),
        },
        "license": {
            "spdx": "CC-BY-SA-4.0",
            "verified_from_pinned_repository_license": True,
        },
        "selection": {
            "source_rows": EXPECTED_DEV_ROWS,
            "rule": f"order zero-based aligned ordinal by SHA-256({FIXED_SEED}|{SELECTION_NAMESPACE}|ordinal), take first {SELECTED_ROWS}",
            "selected_rows": SELECTED_ROWS,
            "selected_ordinals_disclosed_in_manifest": False,
        },
        "self_check": {
            "candidate_visible_fields": ["current English source text"],
            "evaluator_only_fields": ["aligned Simplified Chinese reference"],
            "metric": "chrF++ (character order 6, word order 2, beta 2)",
            "interpretation": "translation self-check only; not NTREX score",
        },
        "safe_decode": {
            "format": "gzip tar with named regular members and strict UTF-8 lines",
            "extractall_used": False,
            "pickle_or_object_deserialization": False,
        },
        "processed": processed,
        "privacy": {
            "manifest_contains_sentences_or_references": False,
            "input_and_reference_files_are_separate": True,
        },
        "reproduce": {
            "command": (
                "python scripts/data_assets/build_flores_self_check_fixture.py "
                "--output-root assets/datasets/flores200_eng_latn_zho_hans_dev_64_self_check "
                "--manifest-output assets/datasets/flores200_eng_latn_zho_hans_dev_64_self_check/manifest.json"
            ),
        },
    }
