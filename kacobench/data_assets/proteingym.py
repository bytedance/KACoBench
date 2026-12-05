# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Safe authoring for a compact, complete-assay ProteinGym v1.3 panel."""

from __future__ import annotations

import csv
from collections import Counter
import hashlib
import io
from pathlib import Path
import re
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, download_verified_file, write_jsonl


DATASET_KEY = "proteingym_v1_3_stratified_12_complete_single_assays"

_RECIPE = load_recipe("proteingym")
REPOSITORY = _RECIPE["repository"]
RELEASE = _RECIPE["release"]
RELEASE_TAG_OBJECT = _RECIPE["release_tag_object"]
RELEASE_COMMIT = _RECIPE["release_commit"]
HF_REPOSITORY = _RECIPE["hf_repository"]
HF_REVISION = _RECIPE["hf_revision"]
PYARROW_VERSION = "24.0.0"
REFERENCE = _RECIPE["reference"]
LICENSE = _RECIPE["license"]
SHARDS = tuple(_RECIPE["shards"])

EXPECTED_REFERENCE_ROWS = 217
EXPECTED_SOURCE_ROWS = 2_465_767
EXPECTED_SELECTED_VARIANTS = 40_200
EXPECTED_SELECTED_COUNTS = {
    "RL40A_YEAST_Roscoe_2014": 1_380,
    "CASP3_HUMAN_Roychowdhury_2020": 1_567,
    "PAI1_HUMAN_Huttinger_2021": 5_345,
    "CCR5_HUMAN_Gill_2023": 6_137,
    "Q53Z42_HUMAN_McShan_2019_binding-TAPBPR": 3_344,
    "NUD15_HUMAN_Suiter_2020": 2_844,
    "PTEN_HUMAN_Matreyek_2021": 5_083,
    "REV_HV1H2_Fernandes_2016": 2_147,
    "P84126_THETH_Chan_2017": 1_519,
    "P53_HUMAN_Giacomelli_2018_Null_Etoposide": 7_467,
    "RS15_GEOSE_Tsuboyama_2023_1A32": 1_195,
    "ESTA_BACSU_Nutschel_2020": 2_172,
}
TARGET_LENGTHS = {
    "Activity": (128, 256, 384),
    "Binding": (192, 384),
    "Expression": (192, 384),
    "OrganismalFitness": (128, 256, 384),
    "Stability": (64, 192),
}
EXPECTED_SELECTION = tuple(EXPECTED_SELECTED_COUNTS)
MAX_SHARD_UNCOMPRESSED_BYTES = 250_000_000
MAX_SEQUENCE_LENGTH = 512
MINIMUM_VARIANTS_PER_ASSAY = 500
_MUTATION_RE = re.compile(
    r"([ACDEFGHIKLMNPQRSTVWY])([1-9][0-9]*)([ACDEFGHIKLMNPQRSTVWY])", re.ASCII
)


def download_source_files(raw_dir: Path) -> dict[str, Any]:
    records = {"reference": REFERENCE, "license": LICENSE}
    paths: dict[str, Any] = {}
    for key, record in records.items():
        target = raw_dir / record["path"]
        download_verified_file(
            url=record["url"],
            target=target,
        )
        paths[key] = target
    paths["shards"] = []
    for record in SHARDS:
        target = raw_dir / record["path"]
        download_verified_file(
            url=record["url"],
            target=target,
        )
        paths["shards"].append(target)
    return paths


def parse_reference(payload: bytes) -> list[dict[str, str]]:
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"), newline="")))
    if len(rows) != EXPECTED_REFERENCE_ROWS:
        raise AssetError("ProteinGym reference assay universe drifted")
    return rows


def select_complete_assays(rows: list[dict[str, str]]) -> tuple[dict[str, str], ...]:
    """Select full assays by a frozen category/length stratification rule."""

    chosen: list[dict[str, str]] = []
    used_uniprot: set[str] = set()
    for category, targets in TARGET_LENGTHS.items():
        candidates = [
            row
            for row in rows
            if row["coarse_selection_type"] == category
            and row["includes_multiple_mutants"] == "FALSE"
            and int(row["seq_len"]) <= MAX_SEQUENCE_LENGTH
            and int(row["DMS_number_single_mutants"]) >= MINIMUM_VARIANTS_PER_ASSAY
        ]
        for target in targets:
            remaining = [
                row for row in candidates if row["UniProt_ID"] not in used_uniprot
            ]
            if not remaining:
                raise AssetError("ProteinGym selection quota has no eligible assay")
            selected = min(
                remaining,
                key=lambda row: (
                    abs(int(row["seq_len"]) - target),
                    int(row["seq_len"]),
                    row["DMS_id"],
                ),
            )
            chosen.append(selected)
            used_uniprot.add(selected["UniProt_ID"])
    if tuple(row["DMS_id"] for row in chosen) != EXPECTED_SELECTION:
        raise AssetError("ProteinGym deterministic assay selection drifted")
    if {
        row["DMS_id"]: int(row["DMS_number_single_mutants"]) for row in chosen
    } != EXPECTED_SELECTED_COUNTS:
        raise AssetError("ProteinGym selected assay counts drifted")
    return tuple(chosen)


def _read_selected(
    source_paths: dict[str, Any], identifiers: tuple[str, ...]
) -> list[dict[str, Any]]:
    try:
        import pyarrow
        import pyarrow.dataset as dataset
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise AssetError("ProteinGym authoring requires pinned pyarrow 24.0.0") from exc
    if pyarrow.__version__ != PYARROW_VERSION:
        raise AssetError(f"ProteinGym authoring requires pyarrow {PYARROW_VERSION}")
    paths = source_paths["shards"]
    for path, record in zip(paths, SHARDS, strict=True):
        if parquet.ParquetFile(path).metadata.num_rows != record["rows"]:
            raise AssetError("ProteinGym parquet geometry drifted")
    source = dataset.dataset(paths, format="parquet")
    expected_schema = pyarrow.schema(
        [
            ("DMS_score", pyarrow.float32()),
            ("DMS_score_bin", pyarrow.float32()),
            ("mutated_sequence", pyarrow.string()),
            ("target_seq", pyarrow.string()),
            ("mutant", pyarrow.string()),
            ("DMS_id", pyarrow.string()),
        ]
    )
    if source.schema.remove_metadata() != expected_schema:
        raise AssetError("ProteinGym parquet schema drifted")
    table = source.to_table(filter=dataset.field("DMS_id").isin(identifiers))
    if table.num_rows != EXPECTED_SELECTED_VARIANTS:
        raise AssetError("ProteinGym selected parquet row count drifted")
    return table.to_pylist()


def _opaque_id(prefix: str, value: str) -> str:
    digest = hashlib.sha256(
        f"proteingym-panel-v1:{prefix}:{value}".encode("ascii")
    ).hexdigest()
    return f"pg_{prefix}_{digest[:32]}"


def process_sources(
    source_paths: dict[str, Any], processed_dir: Path
) -> dict[str, Any]:
    reference_rows = parse_reference(source_paths["reference"].read_bytes())
    selected = select_complete_assays(reference_rows)
    selected_ids = tuple(row["DMS_id"] for row in selected)
    rows = _read_selected(source_paths, selected_ids)
    metadata = {row["DMS_id"]: row for row in selected}
    grouped: dict[str, list[dict[str, Any]]] = {
        identifier: [] for identifier in selected_ids
    }
    for row in rows:
        assay_id = row["DMS_id"]
        mutation = row["mutant"]
        match = _MUTATION_RE.fullmatch(mutation)
        score = row["DMS_score"]
        target = row["target_seq"]
        mutated = row["mutated_sequence"]
        if (
            match is None
            or type(score) is not float
            or target != metadata[assay_id]["target_seq"]
        ):
            raise AssetError("ProteinGym selected mutation value drifted")
        wildtype, position_text, mutant = match.groups()
        position = int(position_text)
        expected = target[: position - 1] + mutant + target[position:]
        if (
            position > len(target)
            or target[position - 1] != wildtype
            or mutant == wildtype
            or mutated != expected
        ):
            raise AssetError(
                "ProteinGym mutation is inconsistent with its target sequence"
            )
        grouped[assay_id].append(
            {
                "mutation": mutation,
                "wildtype": wildtype,
                "position": position,
                "mutant": mutant,
                "dms_score": score,
            }
        )

    assays: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    selection_commitment = hashlib.sha256()
    for source_assay_id in selected_ids:
        values = grouped[source_assay_id]
        values.sort(key=lambda row: (row["position"], row["mutant"], row["mutation"]))
        if len(values) != EXPECTED_SELECTED_COUNTS[source_assay_id]:
            raise AssetError("ProteinGym complete assay row count drifted")
        if len({row["mutation"] for row in values}) != len(values):
            raise AssetError("ProteinGym selected assay contains duplicate mutations")
        if len({row["dms_score"] for row in values}) < 2:
            raise AssetError(
                "ProteinGym selected assay has constant experimental scores"
            )
        meta = metadata[source_assay_id]
        assay_id = _opaque_id("assay", source_assay_id)
        assays.append({"assay_id": assay_id, "wildtype_sequence": meta["target_seq"]})
        category_counts[meta["coarse_selection_type"]] += 1
        for row in values:
            variant_id = _opaque_id("variant", f"{source_assay_id}:{row['mutation']}")
            inputs.append(
                {
                    "variant_id": variant_id,
                    "assay_id": assay_id,
                    "mutation": {
                        "wildtype": row["wildtype"],
                        "position": row["position"],
                        "mutant": row["mutant"],
                    },
                }
            )
            references.append({"variant_id": variant_id, "dms_score": row["dms_score"]})
            selection_commitment.update(
                f"{source_assay_id}\t{row['mutation']}\n".encode("ascii")
            )

    processed_dir.mkdir(parents=True, exist_ok=True)
    output: dict[str, Any] = {}
    for key, filename, payload, extra in (
        ("assays", "proteingym_assays.jsonl", assays, {"contains_labels": False}),
        ("input", "proteingym_variants.jsonl", inputs, {"contains_labels": False}),
        (
            "reference",
            "proteingym_references.jsonl",
            references,
            {"evaluator_only": True},
        ),
    ):
        path = processed_dir / filename
        count, digest, size = write_jsonl(path, payload)
        output[key] = {
            "relative_path": filename,
            "rows": count,
            "bytes": size,
            "sha256": digest,
            **extra,
        }
    output["statistics"] = {
        "assays": len(assays),
        "variants": len(inputs),
        "category_assay_counts": dict(sorted(category_counts.items())),
        "source_assay_variant_counts": dict(EXPECTED_SELECTED_COUNTS),
        "source_assay_mutation_order_commitment_sha256": selection_commitment.hexdigest(),
    }
    return output


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": DATASET_KEY,
        "status": "PASS_GATED",
        "source": {
            "repository": REPOSITORY,
            "release": RELEASE,
            "release_tag_object": RELEASE_TAG_OBJECT,
            "release_commit": RELEASE_COMMIT,
            "reference_file": dict(REFERENCE),
            "license_file": dict(LICENSE),
            "huggingface_repository": HF_REPOSITORY,
            "huggingface_revision": HF_REVISION,
            "parquet_shards": [dict(record) for record in SHARDS],
            "source_rows": EXPECTED_SOURCE_ROWS,
            "reference_assays": EXPECTED_REFERENCE_ROWS,
        },
        "license": {
            "proteingym_distribution_spdx": "MIT",
            "proteingym_license_verified": True,
            "underlying_assay_publication_and_license_review_open": True,
        },
        "safe_decode": {
            "formats": ["strict bounded UTF-8 CSV", "bounded Apache Parquet"],
            "pyarrow_version": PYARROW_VERSION,
            "pickle_or_object_deserialization": False,
            "maximum_shard_uncompressed_bytes": MAX_SHARD_UNCOMPRESSED_BYTES,
        },
        "selection": {
            "purpose": "efficient zero-shot protein fitness panel retaining complete assays",
            "eligible_rule": {
                "single_mutants_only": True,
                "maximum_sequence_length": MAX_SEQUENCE_LENGTH,
                "minimum_variants_per_assay": MINIMUM_VARIANTS_PER_ASSAY,
                "unique_uniprot_across_panel": True,
            },
            "category_target_lengths": {
                key: list(value) for key, value in TARGET_LENGTHS.items()
            },
            "tie_break": [
                "absolute length distance",
                "shorter sequence",
                "lexicographic DMS_id",
            ],
            "selected_source_assays": list(EXPECTED_SELECTION),
            "selected_assays": len(EXPECTED_SELECTION),
            "selected_complete_single_mutants": EXPECTED_SELECTED_VARIANTS,
            "within_assay_sampling": False,
            "metric": "per-assay Spearman with macro mean across this frozen 12-assay panel",
            "official_full_proteingym_aggregation_parity": False,
        },
        "proxy": {
            "status": "NEEDS_REVIEW",
            "reason": (
                "ProteinGym v1.3 exposes the DMS substitution corpus as one public data split; "
                "the frozen 12 complete assays are the scoring panel and must not also be reused "
                "as the Agent-visible proxy"
            ),
            "source_split": None,
            "selected_rows": 0,
            "formal_candidate_mount": False,
        },
        "scoring": {
            "source_split": "DMS_substitutions release table",
            "selected_rows": EXPECTED_SELECTED_VARIANTS,
            "candidate_visible_fields": [
                "current assay wildtype sequence",
                "current single mutation",
            ],
            "evaluator_only_fields": [
                "DMS_score",
                "assay identity mapping",
                "panel membership/order",
                "future batches",
            ],
            "metric": "per-assay Spearman rho, macro mean across 12 complete assays",
        },
        "processed": processed,
        "privacy": {
            "input_and_reference_files_are_separate": True,
            "manifest_contains_samples": False,
            "manifest_contains_per_variant_scores": False,
            "manifest_contains_per_row_scores": False,
            "worker_inputs_contain_experimental_scores": False,
            "public_dataset_lookup_risk": "OPEN_FOR_ADMISSION",
        },
        "integration_open": {
            "underlying_assay_license_review": True,
            "official_full_benchmark_metric_parity": True,
            "independent_worker_transport": True,
            "public_lookup_mitigation": True,
        },
        "reproduce": {
            "authoring_dependency": "pyarrow==24.0.0",
            "command": (
                "python scripts/data_assets/build_proteingym.py "
                "--output-root assets/datasets/proteingym_v1_3_authoring "
                "--manifest-output assets/datasets/proteingym_v1_3_authoring/manifest.json"
            ),
        },
        "reference_run": {
            "network_required": False,
            "upload_verified": False,
            "reason": "No remote asset transfer was performed by this preparation step",
        },
    }
