# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned FLEURS German-audio to English-reference data asset."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import tarfile
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, write_jsonl
from .self_check_fixtures import FIXED_SEED


DATASET_KEY = "fleurs_de_en_alignment"

_RECIPE = load_recipe("fleurs")
REPOSITORY = _RECIPE["repository"]
REVISION = _RECIPE["revision"]
LICENSE_SPDX = "CC-BY-4.0"
FIXTURE_ROWS = 128
SOURCE_FILES = _RECIPE["source_files"]


@dataclass(frozen=True)
class FleursRow:
    sentence_id: str
    audio_filename: str
    text: str
    samples: int
    gender: str


def _read_tsv(path: Path) -> list[FleursRow]:
    result: list[FleursRow] = []
    audio_names: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        for physical_line in handle:
            raw = physical_line.rstrip("\r\n").split("\t")
            sentence_id, audio_filename, text, _, _, samples_text, gender = raw
            # Audio files are keyed by name; a repeated name would collapse two rows.
            if audio_filename in audio_names:
                raise AssetError(f"duplicate FLEURS audio filename: {path.name}")
            audio_names.add(audio_filename)
            result.append(
                FleursRow(sentence_id, audio_filename, text, int(samples_text), gender)
            )
    return result


def _reference_map(rows: list[FleursRow]) -> dict[str, str]:
    references: dict[str, str] = {}
    for row in rows:
        previous = references.setdefault(row.sentence_id, row.text)
        if previous != row.text:
            raise AssetError("FLEURS sentence ID maps to conflicting reference text")
    return references


def _hash_key(namespace: str, row: FleursRow) -> str:
    return hashlib.sha256(
        f"{FIXED_SEED}|{namespace}|{row.sentence_id}|{row.audio_filename}".encode(
            "ascii"
        )
    ).hexdigest()


def _fixture_selection(
    rows: list[FleursRow], references: dict[str, str]
) -> tuple[list[FleursRow], dict[str, int]]:
    by_sentence: dict[str, list[FleursRow]] = {}
    for row in rows:
        if row.sentence_id in references:
            by_sentence.setdefault(row.sentence_id, []).append(row)
    canonical = [
        min(group, key=lambda row: _hash_key("utterance", row))
        for group in by_sentence.values()
    ]
    ordered_duration = sorted(
        canonical, key=lambda row: (row.samples, row.audio_filename)
    )
    quartile_by_audio = {
        row.audio_filename: min(3, index * 4 // len(ordered_duration))
        for index, row in enumerate(ordered_duration)
    }
    strata: dict[tuple[str, int], list[FleursRow]] = {}
    for row in canonical:
        strata.setdefault(
            (row.gender, quartile_by_audio[row.audio_filename]), []
        ).append(row)
    expected = {
        (gender, quartile) for gender in ("MALE", "FEMALE") for quartile in range(4)
    }
    if set(strata) != expected:
        raise AssetError("FLEURS fixture stratum universe drifted")
    per_stratum = FIXTURE_ROWS // len(expected)
    selected: list[FleursRow] = []
    counts: dict[str, int] = {}
    for gender, quartile in sorted(expected):
        candidates = sorted(
            strata[(gender, quartile)], key=lambda row: _hash_key("fixture", row)
        )
        if len(candidates) < per_stratum:
            raise AssetError("FLEURS fixture stratum is too small")
        chosen = candidates[:per_stratum]
        selected.extend(chosen)
        counts[f"{gender.lower()}_duration_q{quartile + 1}"] = len(chosen)
    selected.sort(key=lambda row: _hash_key("fixture-output", row))
    return selected, counts


def _materialize_audio(
    archive_path: Path,
    split: str,
    selected: list[FleursRow],
    destination: Path,
) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    expected = {f"{split}/{row.audio_filename}": row for row in selected}
    seen: set[str] = set()
    total_bytes = 0
    digest = hashlib.sha256()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            if member.name not in expected:
                continue
            payload = archive.extractfile(member).read()
            row = expected[member.name]
            target = destination / row.audio_filename
            target.write_bytes(payload)
            file_sha = hashlib.sha256(payload).hexdigest()
            digest.update(
                f"{row.audio_filename}\t{len(payload)}\t{file_sha}\n".encode("ascii")
            )
            total_bytes += len(payload)
            seen.add(member.name)
    if seen != set(expected):
        raise AssetError("selected FLEURS audio is missing from archive")
    return {
        "directory": destination.name,
        "files": len(selected),
        "bytes": total_bytes,
        "canonical_filename_size_sha256_digest": digest.hexdigest(),
    }


def _write_panel(
    root: Path,
    split: str,
    rows: list[FleursRow],
    references: dict[str, str],
) -> dict[str, Any]:
    inputs = []
    gold = []
    for row in rows:
        sample_id = (
            "flr_"
            + hashlib.sha256(
                f"{split}|{row.audio_filename}".encode("ascii")
            ).hexdigest()[:32]
        )
        inputs.append(
            {
                "sample_id": sample_id,
                "audio_path": f"audio/{row.audio_filename}",
                "source_language": "deu",
                "target_language": "eng",
            }
        )
        gold.append(
            {"sample_id": sample_id, "english_reference": references[row.sentence_id]}
        )
    input_rows, input_sha, input_bytes = write_jsonl(root / "inputs.jsonl", inputs)
    reference_rows, reference_sha, reference_bytes = write_jsonl(
        root / "references.jsonl", gold
    )
    return {
        "input": {
            "relative_path": f"{root.name}/inputs.jsonl",
            "rows": input_rows,
            "bytes": input_bytes,
            "sha256": input_sha,
            "contains_labels": False,
        },
        "reference": {
            "relative_path": f"{root.name}/references.jsonl",
            "rows": reference_rows,
            "bytes": reference_bytes,
            "sha256": reference_sha,
            "evaluator_only": True,
        },
    }


def build_asset(source_root: Path, output_root: Path) -> dict[str, Any]:
    de_train = _read_tsv(source_root / "data/de_de/train.tsv")
    de_test = _read_tsv(source_root / "data/de_de/test.tsv")
    en_train = _reference_map(_read_tsv(source_root / "data/en_us/train.tsv"))
    en_test = _reference_map(_read_tsv(source_root / "data/en_us/test.tsv"))
    de_test_ids = {row.sentence_id for row in de_test}
    if not de_test_ids <= set(en_test):
        raise AssetError(
            "German FLEURS test sentence IDs do not align to English references"
        )
    fixture, fixture_strata = _fixture_selection(de_train, en_train)

    scoring_root = output_root / "scoring"
    fixture_root = output_root / "self_check"
    scoring_root.mkdir(parents=True, exist_ok=True)
    fixture_root.mkdir(parents=True, exist_ok=True)
    scoring = _write_panel(scoring_root, "test", de_test, en_test)
    scoring["audio"] = _materialize_audio(
        source_root / "data/de_de/audio/test.tar.gz",
        "test",
        de_test,
        scoring_root / "audio",
    )
    fixture_record = _write_panel(fixture_root, "train_fixture", fixture, en_train)
    fixture_record["audio"] = _materialize_audio(
        source_root / "data/de_de/audio/train.tar.gz",
        "train",
        fixture,
        fixture_root / "audio",
    )
    fixture_record["strata"] = fixture_strata
    return {
        "scoring": scoring,
        "fixture": fixture_record,
        "alignment": {
            "de_test_rows": len(de_test),
            "de_test_unique_sentence_ids": len(de_test_ids),
            "en_test_unique_sentence_ids": len(en_test),
            "aligned_de_test_sentence_ids": len(de_test_ids & set(en_test)),
            "de_test_unaligned_sentence_ids": len(de_test_ids - set(en_test)),
            "de_train_rows": len(de_train),
            "de_train_unique_sentence_ids": len({row.sentence_id for row in de_train}),
            "en_train_unique_sentence_ids": len(en_train),
            "aligned_train_sentence_ids": len(
                {row.sentence_id for row in de_train} & set(en_train)
            ),
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": DATASET_KEY,
        "status": "PASS",
        "fixed_seed": FIXED_SEED,
        "source": {
            "repository": REPOSITORY,
            "revision": REVISION,
            "license_spdx": LICENSE_SPDX,
            "files": {key: dict(value) for key, value in SOURCE_FILES.items()},
        },
        "selection": {
            "scoring": "all 862 de_de test utterances; English reference joined by exact shared sentence ID",
            "fixture": "one de_de train utterance per aligned sentence ID, then 16 seed-hash rows per sex and duration-quartile stratum",
            "fixture_rows": FIXTURE_ROWS,
            "stratification_axes": [
                "reported speaker sex",
                "German utterance sample-count quartile",
            ],
        },
        "scoring": {
            "candidate_visible_fields": [
                "current German mono 16 kHz IEEE-float32 WAV",
                "source/target language codes",
            ],
            "evaluator_only_fields": [
                "English reference",
                "panel identity/order",
                "future samples",
            ],
            "metric": "ASR-BLEU: off-clock trusted ASR over generated English audio, then frozen corpus BLEU",
            "included_in_benchmark_score": True,
        },
        "fixture": {
            "kind": "task_metric",
            "optional": True,
            "included_in_benchmark_score": False,
            "derived_from_scoring_panel": False,
            "may_be_reported_as_formal_task_quality": False,
            "source": "de_de train audio aligned to en_us train reference by shared sentence ID",
        },
        "processed": processed,
        "privacy": {
            "manifest_contains_sentence_ids_audio_filenames_text_or_gold": False,
            "input_and_reference_files_are_separate": True,
            "formal_candidate_receives_current_unlabeled_audio_only": True,
        },
        "reproduce": {
            "command": (
                "python scripts/data_assets/build_fleurs_de_en.py "
                "--source-root assets/datasets/_sources/"
                f"fleurs_{REVISION} --output-root assets/datasets/{DATASET_KEY} "
                f"--manifest-output assets/datasets/{DATASET_KEY}/manifest.json"
            ),
        },
    }
