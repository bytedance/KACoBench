# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Strict reader for the already-frozen 4,096-row processed PCQM4Mv2 panel."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


DATASET_KEY = "ogb_pcqm4mv2_valid_4096"
MANIFEST_FILENAME = f"{DATASET_KEY}.manifest.json"
ROW_COUNT = 4_096
INPUT_FILENAME = "pcqm4mv2_valid_inputs.jsonl"
REFERENCE_FILENAME = "pcqm4mv2_valid_references.jsonl"


@dataclass(frozen=True)
class MoleculeInput:
    molecule_id: str
    smiles: str


@dataclass(frozen=True)
class Reference:
    molecule_id: str
    homolumogap_ev: float


@dataclass(frozen=True)
class PanelView:
    inputs: tuple[MoleculeInput, ...]
    references: tuple[Reference, ...]
    verified_rows: int
    diagnostic_max_examples: int


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _decode_json_object(line: str, row_number: int, member: str) -> dict[str, Any]:
    try:
        value = json.loads(line, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON in {member} row {row_number}") from exc
    if type(value) is not dict:
        raise ValueError(f"{member} row {row_number} is not an object")
    return value


def _decode_inputs(payload: bytes) -> tuple[MoleculeInput, ...]:
    text = payload.decode("utf-8")
    if not text.endswith("\n"):
        raise ValueError("input JSONL must end with exactly delimited rows")
    rows: list[MoleculeInput] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        obj = _decode_json_object(line, number, INPUT_FILENAME)
        if set(obj) != {"molecule_id", "smiles"}:
            raise ValueError(f"unexpected input schema at row {number}")
        molecule_id = obj["molecule_id"]
        smiles = obj["smiles"]
        if type(molecule_id) is not str or not molecule_id:
            raise ValueError(f"invalid molecule_id at input row {number}")
        if type(smiles) is not str or not smiles:
            raise ValueError(f"invalid SMILES at input row {number}")
        if molecule_id in seen:
            raise ValueError(f"duplicate molecule_id at input row {number}")
        seen.add(molecule_id)
        rows.append(MoleculeInput(molecule_id=molecule_id, smiles=smiles))
    if len(rows) != ROW_COUNT:
        raise ValueError(f"input row count mismatch: {len(rows)} != {ROW_COUNT}")
    return tuple(rows)


def _decode_references(payload: bytes) -> tuple[Reference, ...]:
    text = payload.decode("utf-8")
    if not text.endswith("\n"):
        raise ValueError("reference JSONL must end with exactly delimited rows")
    rows: list[Reference] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        obj = _decode_json_object(line, number, REFERENCE_FILENAME)
        if set(obj) != {"homolumogap_ev", "molecule_id"}:
            raise ValueError(f"unexpected reference schema at row {number}")
        molecule_id = obj["molecule_id"]
        target = obj["homolumogap_ev"]
        if type(molecule_id) is not str or not molecule_id:
            raise ValueError(f"invalid molecule_id at reference row {number}")
        if type(target) is not float or not math.isfinite(target):
            raise ValueError(f"invalid target at reference row {number}")
        if molecule_id in seen:
            raise ValueError(f"duplicate molecule_id at reference row {number}")
        seen.add(molecule_id)
        rows.append(Reference(molecule_id=molecule_id, homolumogap_ev=target))
    if len(rows) != ROW_COUNT:
        raise ValueError(f"reference row count mismatch: {len(rows)} != {ROW_COUNT}")
    return tuple(rows)


def _validate_manifest(payload: bytes) -> None:
    manifest = json.loads(payload, object_pairs_hook=_reject_duplicate_keys)
    if type(manifest) is not dict:
        raise ValueError("manifest root must be an object")
    if manifest.get("dataset_key") != DATASET_KEY:
        raise ValueError("manifest dataset key mismatch")
    if manifest.get("status") != "FROZEN_DATA_ASSET":
        raise ValueError("manifest status mismatch")
    processed = manifest.get("processed")
    if type(processed) is not dict:
        raise ValueError("manifest processed section is absent")
    expected_inputs = {
        "contains_labels": False,
        "relative_path": INPUT_FILENAME,
        "rows": ROW_COUNT,
        "schema": {"molecule_id": "str", "smiles": "str"},
    }
    expected_references = {
        "evaluator_only": True,
        "relative_path": REFERENCE_FILENAME,
        "rows": ROW_COUNT,
        "schema": {"homolumogap_ev": "finite float", "molecule_id": "str"},
    }
    for name, expected in (
        ("inputs", expected_inputs),
        ("references", expected_references),
    ):
        member = processed.get(name)
        if not isinstance(member, dict) or any(
            member.get(key) != value for key, value in expected.items()
        ):
            raise ValueError(f"manifest {name} member mismatch")


def load_panel(asset_root: str | Path, *, max_examples: int = ROW_COUNT) -> PanelView:
    """Load the full panel, check row alignment, then select the requested prefix."""

    if type(max_examples) is not int or not 1 <= max_examples <= ROW_COUNT:
        raise ValueError(f"max_examples must be in [1, {ROW_COUNT}]")
    root = Path(asset_root)
    if not root.is_dir():
        raise ValueError("asset root must be a directory")
    processed_root = root / "processed"
    if not processed_root.is_dir():
        raise ValueError("processed asset root must be a directory")
    _validate_manifest((root / MANIFEST_FILENAME).read_bytes())
    inputs = _decode_inputs((processed_root / INPUT_FILENAME).read_bytes())
    references = _decode_references((processed_root / REFERENCE_FILENAME).read_bytes())
    input_ids = tuple(row.molecule_id for row in inputs)
    reference_ids = tuple(row.molecule_id for row in references)
    if input_ids != reference_ids:
        raise ValueError("input/reference identifier order mismatch")
    return PanelView(
        inputs=inputs[:max_examples],
        references=references[:max_examples],
        verified_rows=ROW_COUNT,
        diagnostic_max_examples=max_examples,
    )
