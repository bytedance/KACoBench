# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared strict loader for the frozen 12-assay ProteinGym single-mutant panel."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from kacobench import asset_paths

DATASET_KEY = "proteingym_v1_3_stratified_12_complete_single_assays"
DATASET_RELEASE = "PG_v1.3"
DATASET_SPLIT = "DMS_substitutions/frozen_complete_single_mutant_12_assay_panel"
SOURCE_REPOSITORY = "https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1"
SOURCE_REVISION = "1ea2aa10a328cc085b64328e790c54755fe32b10"
SOURCE_RELEASE_COMMIT = "1f8de974dead8ff7501eff087b725d14a965e9f9"
MANIFEST_RELATIVE_PATH = f"{DATASET_KEY}.manifest.json"
EXPECTED_ASSAYS = 12
EXPECTED_VARIANTS = 40_200
MINIMUM_COMPLETE_ASSAY_VARIANTS = 500
MAX_SEQUENCE_LENGTH = 512
MAX_JSONL_LINE_BYTES = 4_096
CANONICAL_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

PROCESSED_MEMBERS: Mapping[str, tuple[str, int]] = {
    "assays": ("processed/proteingym_assays.jsonl", 12),
    "input": ("processed/proteingym_variants.jsonl", 40_200),
    "reference": ("processed/proteingym_references.jsonl", 40_200),
}


_ASSAY_ID_RE = re.compile(r"pg_assay_[0-9a-f]{32}\Z")
_VARIANT_ID_RE = re.compile(r"pg_variant_[0-9a-f]{32}\Z")


@dataclass(frozen=True)
class DMSWorkerInput:
    """Gold-free model-facing row."""

    variant_id: str
    assay_id: str
    wildtype_sequence: str
    wildtype_residue: str
    position: int
    mutant_residue: str


@dataclass(frozen=True)
class DMSReference:
    """Evaluator-only experimental score."""

    variant_id: str
    dms_score: float


@dataclass(frozen=True)
class FrozenDMSSelection:
    inputs: tuple[DMSWorkerInput, ...]
    references: tuple[DMSReference, ...]

    def __post_init__(self) -> None:
        if not self.inputs or len(self.inputs) != len(self.references):
            raise ValueError("selected inputs/references must be non-empty and aligned")
        for item, reference in zip(self.inputs, self.references):
            if item.variant_id != reference.variant_id:
                raise ValueError("selected input/reference variant-id mismatch")


@dataclass(frozen=True)
class FrozenProteinGymDataset:
    inputs: tuple[DMSWorkerInput, ...]
    references: tuple[DMSReference, ...]
    assay_order: tuple[str, ...]
    asset_root: str
    manifest: Mapping[str, Any]

    def __post_init__(self) -> None:
        if (
            len(self.inputs) != EXPECTED_VARIANTS
            or len(self.references) != EXPECTED_VARIANTS
        ):
            raise ValueError("the complete frozen 40,200-row universe is required")
        if len(self.assay_order) != EXPECTED_ASSAYS:
            raise ValueError("the complete frozen 12-assay universe is required")
        for item, reference in zip(self.inputs, self.references):
            if item.variant_id != reference.variant_id:
                raise ValueError("input/reference variant-id mismatch")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json_object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    if type(value) is not dict:
        raise TypeError(f"{label} must be a JSON object")
    return value


def _jsonl(raw: bytes, label: str, expected_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(), start=1):
        if not line or len(line) > MAX_JSONL_LINE_BYTES:
            raise ValueError(f"{label} line {number} violates bounded JSONL")
        rows.append(_json_object(line, f"{label} line {number}"))
    if len(rows) != expected_rows:
        raise ValueError(f"{label} row count {len(rows)} != {expected_rows}")
    return rows


def _cross_check_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("artifact_kind") != "dataset_asset_manifest":
        raise ValueError("manifest artifact_kind mismatch")
    if (
        manifest.get("dataset_key") != DATASET_KEY
        or manifest.get("schema_version") != 1
    ):
        raise ValueError("manifest identity/schema mismatch")
    source = manifest.get("source")
    selection = manifest.get("selection")
    processed = manifest.get("processed")
    if type(source) is not dict:
        raise ValueError("manifest source block missing")
    if source.get("huggingface_revision") != SOURCE_REVISION:
        raise ValueError("manifest source revision mismatch")
    if source.get("release_commit") != SOURCE_RELEASE_COMMIT:
        raise ValueError("manifest release commit mismatch")
    if type(selection) is not dict:
        raise ValueError("manifest selection block missing")
    if selection.get("selected_assays") != EXPECTED_ASSAYS:
        raise ValueError("manifest assay count mismatch")
    if selection.get("selected_complete_single_mutants") != EXPECTED_VARIANTS:
        raise ValueError("manifest variant count mismatch")
    if selection.get("within_assay_sampling") is not False:
        raise ValueError("manifest must retain complete assays")
    if type(processed) is not dict:
        raise ValueError("manifest processed block missing")
    for key, (relative, rows) in PROCESSED_MEMBERS.items():
        block = processed.get(key)
        if type(block) is not dict:
            raise ValueError(f"manifest processed.{key} missing")
        if block.get("relative_path") != Path(relative).name:
            raise ValueError(f"manifest processed.{key} path mismatch")
        if block.get("rows") != rows:
            raise ValueError(f"manifest processed.{key} row count mismatch")


def load_frozen_proteingym(
    asset_root: str | Path | None = None,
) -> FrozenProteinGymDataset:
    """Load the complete processed panel before selecting public or grading rows."""

    root = (
        Path(asset_root)
        if asset_root is not None
        else asset_paths.dataset_cache() / DATASET_KEY
    )
    manifest = _json_object(
        (root / MANIFEST_RELATIVE_PATH).read_bytes(),
        "manifest",
    )
    _cross_check_manifest(manifest)
    decoded: dict[str, list[dict[str, Any]]] = {}
    for key, (relative, rows) in PROCESSED_MEMBERS.items():
        decoded[key] = _jsonl((root / relative).read_bytes(), key, rows)

    assay_sequences: dict[str, str] = {}
    assay_order: list[str] = []
    for row_index, row in enumerate(decoded["assays"]):
        if set(row) != {"assay_id", "wildtype_sequence"}:
            raise ValueError(f"assay schema mismatch at row {row_index}")
        assay_id = row["assay_id"]
        sequence = row["wildtype_sequence"]
        if type(assay_id) is not str or _ASSAY_ID_RE.fullmatch(assay_id) is None:
            raise ValueError(f"invalid assay_id at row {row_index}")
        if assay_id in assay_sequences:
            raise ValueError(f"duplicate assay_id at row {row_index}")
        if type(sequence) is not str or not 1 <= len(sequence) <= MAX_SEQUENCE_LENGTH:
            raise ValueError(f"invalid wildtype sequence length at row {row_index}")
        if not set(sequence).issubset(CANONICAL_AMINO_ACIDS):
            raise ValueError(f"non-canonical wildtype sequence at row {row_index}")
        assay_sequences[assay_id] = sequence
        assay_order.append(assay_id)

    inputs: list[DMSWorkerInput] = []
    references: list[DMSReference] = []
    seen_variants: set[str] = set()
    assay_counts = {assay_id: 0 for assay_id in assay_order}
    last_assay_rank = -1
    assay_rank = {assay_id: index for index, assay_id in enumerate(assay_order)}
    last_mutation_key: dict[str, tuple[int, str]] = {}
    for row_index, (row, reference_row) in enumerate(
        zip(decoded["input"], decoded["reference"])
    ):
        if set(row) != {"assay_id", "mutation", "variant_id"}:
            raise ValueError(f"input schema mismatch at row {row_index}")
        if set(reference_row) != {"dms_score", "variant_id"}:
            raise ValueError(f"reference schema mismatch at row {row_index}")
        variant_id = row["variant_id"]
        assay_id = row["assay_id"]
        mutation = row["mutation"]
        if type(variant_id) is not str or _VARIANT_ID_RE.fullmatch(variant_id) is None:
            raise ValueError(f"invalid variant_id at row {row_index}")
        if variant_id in seen_variants or reference_row["variant_id"] != variant_id:
            raise ValueError(f"duplicate or misjoined variant_id at row {row_index}")
        seen_variants.add(variant_id)
        if assay_id not in assay_sequences:
            raise ValueError(f"unknown assay_id at row {row_index}")
        current_rank = assay_rank[assay_id]
        if current_rank < last_assay_rank:
            raise ValueError("variant rows do not follow frozen assay order")
        last_assay_rank = current_rank
        if type(mutation) is not dict or set(mutation) != {
            "mutant",
            "position",
            "wildtype",
        }:
            raise ValueError(f"mutation schema mismatch at row {row_index}")
        wt = mutation["wildtype"]
        mt = mutation["mutant"]
        position = mutation["position"]
        if type(wt) is not str or len(wt) != 1 or wt not in CANONICAL_AMINO_ACIDS:
            raise ValueError(f"invalid wildtype residue at row {row_index}")
        if (
            type(mt) is not str
            or len(mt) != 1
            or mt not in CANONICAL_AMINO_ACIDS
            or mt == wt
        ):
            raise ValueError(f"invalid mutant residue at row {row_index}")
        sequence = assay_sequences[assay_id]
        if type(position) is not int or not 1 <= position <= len(sequence):
            raise ValueError(f"invalid mutation position at row {row_index}")
        if sequence[position - 1] != wt:
            raise ValueError(f"wildtype residue mismatch at row {row_index}")
        mutation_key = (position, mt)
        previous_key = last_mutation_key.get(assay_id)
        if previous_key is not None and mutation_key <= previous_key:
            raise ValueError("variant rows violate frozen position/mutant order")
        last_mutation_key[assay_id] = mutation_key
        score = reference_row["dms_score"]
        if type(score) is not float or not math.isfinite(score):
            raise ValueError(f"invalid experimental score at row {row_index}")
        assay_counts[assay_id] += 1
        inputs.append(DMSWorkerInput(variant_id, assay_id, sequence, wt, position, mt))
        references.append(DMSReference(variant_id, score))

    if any(count < MINIMUM_COMPLETE_ASSAY_VARIANTS for count in assay_counts.values()):
        raise ValueError("one or more assays violate the frozen complete-assay minimum")
    return FrozenProteinGymDataset(
        tuple(inputs), tuple(references), tuple(assay_order), str(root), manifest
    )
