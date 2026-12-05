# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned full olmOCR-Bench PDF/fact scoring asset."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, sha256_file, write_jsonl


DATASET_KEY = "olmocr_bench_official_full_1403"

_RECIPE = load_recipe("olmocr")
REPOSITORY = _RECIPE["repository"]
REVISION = _RECIPE["revision"]
FILE_PREFIX = _RECIPE["file_prefix"]
LICENSE_SPDX = "ODC-By-1.0"
CODE_REPOSITORY = "allenai/olmocr"
CODE_REVISION = "f7cfe4c22098b154c76b6ec950d1c0a464eecf8d"
CATEGORIES = (
    "arxiv_math",
    "headers_footers",
    "long_tiny_text",
    "multi_column",
    "old_scans",
    "old_scans_math",
    "table_tests",
)
EXPECTED_PDFS = {
    "arxiv_math": 522,
    "headers_footers": 266,
    "long_tiny_text": 62,
    "multi_column": 231,
    "old_scans": 98,
    "old_scans_math": 36,
    "table_tests": 188,
}
EXPECTED_FACTS = {
    "arxiv_math": 2_927,
    "headers_footers": 760,
    "long_tiny_text": 442,
    "multi_column": 884,
    "old_scans": 526,
    "old_scans_math": 458,
    "table_tests": 1_022,
}
EXPECTED_TYPES = {
    "absent": 823,
    "baseline": 9,
    "math": 3_385,
    "order": 1_061,
    "present": 721,
    "table": 1_020,
}
EXPECTED_ROWS = 7_019
EXPECTED_PDF_COUNT = 1_403
PDF_PATH_RE = re.compile(r"^[a-z_]+/[A-Za-z0-9_.-]+\.pdf$", re.ASCII)
TYPE_KEYS = {
    "present": frozenset(
        {
            "case_sensitive",
            "checked",
            "first_n",
            "id",
            "last_n",
            "max_diffs",
            "page",
            "pdf",
            "text",
            "type",
            "url",
        }
    ),
    "absent": frozenset(
        {
            "case_sensitive",
            "checked",
            "first_n",
            "id",
            "last_n",
            "max_diffs",
            "page",
            "pdf",
            "text",
            "type",
            "url",
        }
    ),
    "order": frozenset(
        {"after", "before", "checked", "id", "max_diffs", "page", "pdf", "type", "url"}
    ),
    "table": frozenset(
        {
            "cell",
            "checked",
            "down",
            "id",
            "left",
            "left_heading",
            "max_diffs",
            "page",
            "pdf",
            "right",
            "top_heading",
            "type",
            "up",
            "url",
        }
    ),
    "math": frozenset(
        {"checked", "id", "math", "max_diffs", "page", "pdf", "type", "url"}
    ),
    "baseline": frozenset(
        {"check_disallowed_characters", "id", "page", "pdf", "type", "url"}
    ),
}
OPTIONAL_KEYS = {
    "present": frozenset({"first_n", "last_n"}),
    "absent": frozenset({"first_n", "last_n"}),
    "order": frozenset(),
    "table": frozenset({"left_heading", "top_heading"}),
    "math": frozenset(),
    "baseline": frozenset({"checked", "max_diffs"}),
}


def _require_optional_string(value: Any, field: str) -> None:
    if value is not None and (
        type(value) is not str or not value or len(value) > 20_000
    ):
        raise AssetError(f"olmOCR {field} must be a bounded string or null")


def _validate_fact(row: dict[str, Any], category: str) -> None:
    fact_type = row.get("type")
    if type(fact_type) is not str or fact_type not in TYPE_KEYS:
        raise AssetError(f"olmOCR fact schema drifted in {category}")
    observed_keys = set(row)
    allowed = TYPE_KEYS[fact_type] | OPTIONAL_KEYS[fact_type]
    required = TYPE_KEYS[fact_type] - OPTIONAL_KEYS[fact_type]
    if not required.issubset(observed_keys) or not observed_keys.issubset(allowed):
        raise AssetError(f"olmOCR fact schema drifted in {category}")
    if (
        type(row["pdf"]) is not str
        or PDF_PATH_RE.fullmatch(row["pdf"]) is None
        or row["pdf"].split("/", 1)[0]
        != ("tables" if category == "table_tests" else category)
        or type(row["page"]) is not int
        or isinstance(row["page"], bool)
        or row["page"] != 1
        or type(row["id"]) is not str
        or not row["id"]
        or len(row["id"]) > 256
        or type(row.get("max_diffs", 0)) is not int
        or isinstance(row.get("max_diffs", 0), bool)
        or row.get("max_diffs", 0) < 0
        or row.get("max_diffs", 0) > 10_000
        or row.get("checked") not in {None, "verified"}
        or type(row["url"]) is not str
        or not row["url"].startswith("http")
    ):
        raise AssetError(f"olmOCR base fact contract drifted in {category}")
    for field in ("text", "before", "after", "cell", "math"):
        if field in row:
            _require_optional_string(row[field], field)
            if row[field] is None:
                raise AssetError(f"olmOCR {field} may not be null")
    for field in ("left", "right", "up", "down", "left_heading", "top_heading"):
        if field in row:
            _require_optional_string(row[field], field)
    for field in ("first_n", "last_n"):
        if (
            field in row
            and row[field] is not None
            and (
                type(row[field]) is not int
                or isinstance(row[field], bool)
                or row[field] <= 0
            )
        ):
            raise AssetError(f"olmOCR {field} must be a positive integer or null")
    for field in ("case_sensitive", "check_disallowed_characters"):
        if field in row and type(row[field]) is not bool:
            raise AssetError(f"olmOCR {field} must be an exact boolean")


def _read_facts(
    source_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    by_pdf: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_files: dict[str, dict[str, Any]] = {}
    ids: set[str] = set()
    category_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    for category in CATEGORIES:
        relative = f"bench_data/{category}.jsonl"
        path = source_root / relative
        source_files[relative] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for raw in path.read_bytes().splitlines():
            row = json.loads(raw)
            _validate_fact(row, category)
            if row["id"] in ids:
                raise AssetError("olmOCR fact IDs are not unique")
            ids.add(row["id"])
            by_pdf[row["pdf"]].append(row)
            category_counts[category] += 1
            type_counts[row["type"]] += 1
    if (
        dict(category_counts) != EXPECTED_FACTS
        or dict(sorted(type_counts.items())) != EXPECTED_TYPES
    ):
        raise AssetError("olmOCR fact-count universe drifted")
    if len(ids) != EXPECTED_ROWS or len(by_pdf) != EXPECTED_PDF_COUNT:
        raise AssetError("olmOCR row/PDF universe drifted")
    pdf_counts = Counter(path.split("/", 1)[0] for path in by_pdf)
    normalized = {
        "table_tests" if key == "tables" else key: value
        for key, value in pdf_counts.items()
    }
    if normalized != EXPECTED_PDFS:
        raise AssetError("olmOCR PDF category universe drifted")
    return dict(by_pdf), source_files


def _pdfinfo_pages(path: Path) -> int:
    from kacobench.runtime_env import poppler_tool

    tool = poppler_tool("pdfinfo")
    if tool is None:
        raise AssetError(
            "Poppler pdfinfo is unavailable; install poppler-utils or run make setup"
        )
    executable, env = tool
    result = subprocess.run(
        [executable, str(path)],
        check=True,
        capture_output=True,
        timeout=15,
        text=True,
        env=env,
    )
    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1].strip())
    raise AssetError("pdfinfo did not emit a page count")


def _materialize_pdfs(
    source_root: Path, output_root: Path, pdf_paths: set[str]
) -> tuple[dict[str, str], dict[str, Any]]:
    destination = output_root / "pdfs"
    destination.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    index = hashlib.sha256()
    total_bytes = 0
    max_bytes = 0
    for relative in sorted(pdf_paths):
        source = source_root / "bench_data/pdfs" / relative
        size = source.stat().st_size
        if _pdfinfo_pages(source) != 1:
            raise AssetError(
                f"olmOCR benchmark carrier must contain one page: {relative}"
            )
        digest = sha256_file(source)
        target_name = f"{digest}.pdf"
        target = destination / target_name
        # Content-addressed and published atomically: an existing file is final.
        if not target.exists():
            partial = target.with_name(f".{target_name}.partial")
            shutil.copyfile(source, partial)
            os.replace(partial, target)
        mapping[relative] = f"pdfs/{target_name}"
        index.update(f"{relative}\t{size}\t{digest}\n".encode("ascii"))
        total_bytes += size
        max_bytes = max(max_bytes, size)
    return mapping, {
        "files": len(mapping),
        "unique_content_blobs": len(set(mapping.values())),
        "bytes": total_bytes,
        "maximum_file_bytes": max_bytes,
        "canonical_source_path_size_sha256_digest": index.hexdigest(),
    }


def build_asset(source_root: Path, output_root: Path) -> dict[str, Any]:
    facts_by_pdf, fact_files = _read_facts(source_root)
    pdf_mapping, pdf_summary = _materialize_pdfs(
        source_root, output_root, set(facts_by_pdf)
    )
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    category_pdf_counts: Counter[str] = Counter()
    for relative in sorted(facts_by_pdf):
        sample_id = (
            "olmo_"
            + hashlib.sha256(f"olmocr-v1|{relative}".encode("utf-8")).hexdigest()[:32]
        )
        category = (
            "table_tests"
            if relative.startswith("tables/")
            else relative.split("/", 1)[0]
        )
        category_pdf_counts[category] += 1
        target_path = pdf_mapping[relative]
        inputs.append(
            {
                "sample_id": sample_id,
                "pdf_path": target_path,
                "pdf_bytes": (output_root / target_path).stat().st_size,
                "pdf_sha256": Path(target_path).stem,
            }
        )
        references.append(
            {
                "sample_id": sample_id,
                "category": category,
                "facts": facts_by_pdf[relative],
            }
        )
    input_rows, input_sha, input_bytes = write_jsonl(
        output_root / "inputs.jsonl", inputs
    )
    ref_rows, ref_sha, ref_bytes = write_jsonl(
        output_root / "evaluator_only" / "fact_tests.jsonl", references
    )
    return {
        "source_fact_files": fact_files,
        "pdfs": pdf_summary,
        "input": {
            "relative_path": "inputs.jsonl",
            "rows": input_rows,
            "bytes": input_bytes,
            "sha256": input_sha,
        },
        "reference": {
            "relative_path": "evaluator_only/fact_tests.jsonl",
            "rows": ref_rows,
            "bytes": ref_bytes,
            "sha256": ref_sha,
        },
        "statistics": {
            "pdfs_by_category": dict(sorted(category_pdf_counts.items())),
            "facts_by_category": EXPECTED_FACTS,
            "facts_by_type": EXPECTED_TYPES,
            "facts_total": EXPECTED_ROWS,
            "semantic_facts_excluding_baseline": EXPECTED_ROWS
            - EXPECTED_TYPES["baseline"],
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": DATASET_KEY,
        "status": "PASS_WITH_CAVEAT",
        "source": {
            "repository": REPOSITORY,
            "revision": REVISION,
            "license_spdx": LICENSE_SPDX,
            "official_scorer_repository": CODE_REPOSITORY,
            "official_scorer_revision": CODE_REVISION,
            "fact_files": processed["source_fact_files"],
            "pdf_carrier": processed["pdfs"],
        },
        "scoring": {
            "source_split": "official full seven-category panel",
            "selected_pdfs": EXPECTED_PDF_COUNT,
            "official_fact_rows": EXPECTED_ROWS,
            "official_semantic_fact_rows": EXPECTED_ROWS - EXPECTED_TYPES["baseline"],
            "official_baseline_rows": EXPECTED_TYPES["baseline"],
            "metric": "official machine-checkable fact pass rate and official category/overall aggregation",
            "candidate_visible_fields": [
                "current single-page PDF raster/tensor after trusted bounded decode"
            ],
            "evaluator_only_fields": [
                "fact tests",
                "category",
                "sample identity/order",
                "future pages",
            ],
        },
        "processed": {
            "input": processed["input"],
            "reference": processed["reference"],
            "statistics": processed["statistics"],
        },
        "safe_decode": {
            "source_format": "single-page PDF",
            "authoring_preflight": "PDF framing, <=20MB, and Poppler pdfinfo page-count=1",
            "runtime_requirement": "bounded low-privilege PDF rasterization before candidate IPC; renderer/scale/processor parity remains runtime-owned",
            "pickle_or_object_deserialization": False,
        },
        "privacy": {
            "input_and_fact_reference_files_are_separate": True,
            "candidate_receives_fact_tests_or_gold": False,
            "manifest_contains_pdf_names_fact_text_test_ids_urls_or_gold": False,
            "public_dataset_lookup_risk_remains_for_admission": True,
        },
        "fixture": {
            "manifest": "assets/datasets/synthetic_document_ocr_8_self_check/manifest.json",
            "included_in_benchmark_score": False,
            "derived_from_scoring_panel": False,
            "optional": True,
        },
        "integration_open": {
            "official_scorer_dependency_environment": True,
            "official_overall_aggregation_parity": True,
            "runtime_pdf_rasterization_and_processor": True,
            "independent_worker_transport": True,
            "asset_transfer": True,
        },
        "reproduce": {
            "command": "python scripts/data_assets/build_olmocr_bench.py --source-root assets/datasets/_sources/olmocr_bench_54a96a6fb6a2bd3b297e59869491db4d3625b711 --output-root assets/datasets/olmocr_bench_official_full_1403 --manifest-output assets/datasets/olmocr_bench_official_full_1403/manifest.json",
            "authoring_dependency": "Poppler pdfinfo",
        },
    }
