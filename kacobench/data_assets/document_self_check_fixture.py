# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic one-page PDF fixtures for optional document-OCR self-checks."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import re
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .manifest import AssetError, write_jsonl
from .ocr_self_check_fixture import FONT_ARCHIVE, FONT_FILE, FONT_LICENSE
from .self_check_fixtures import FIXED_SEED


DATASET_KEY = "synthetic_document_ocr_8_self_check"
TEMPLATES = (
    "paragraph",
    "two_column",
    "table",
    "formula",
    "header_footer",
    "key_value",
    "numbered_list",
    "mixed_layout",
)
PAGE_SIZE = (612, 792)
EXPECTED_ROWS = len(TEMPLATES)


def _fonts(font_path: Path) -> tuple[ImageFont.FreeTypeFont, ...]:
    return tuple(ImageFont.truetype(str(font_path), size) for size in (16, 20, 26, 34))


def _render(template: str, font_path: Path) -> tuple[bytes, list[str]]:
    image = Image.new("RGB", PAGE_SIZE, "white")
    draw = ImageDraw.Draw(image)
    small, body, heading, large = _fonts(font_path)
    facts: list[str]
    if template == "paragraph":
        draw.text((54, 54), "FIELD NOTE", fill="black", font=heading)
        lines = [
            "A quiet observatory recorded three signals.",
            "The final signal was named COBALT RIVER.",
            "Its catalogue number was 4187.",
        ]
        draw.multiline_text(
            (54, 125), "\n\n".join(lines), fill="black", font=body, spacing=12
        )
        facts = ["COBALT RIVER", "4187"]
    elif template == "two_column":
        draw.text((54, 45), "TWO-COLUMN BULLETIN", fill="black", font=heading)
        draw.line((306, 110, 306, 680), fill="gray", width=2)
        draw.multiline_text(
            (54, 130),
            "WEST DESK\n\nCode: AURORA-21\n\nGate: OPEN",
            fill="black",
            font=body,
            spacing=10,
        )
        draw.multiline_text(
            (334, 130),
            "EAST DESK\n\nCode: HELIOS-34\n\nGate: CLOSED",
            fill="black",
            font=body,
            spacing=10,
        )
        facts = ["AURORA-21", "HELIOS-34", "CLOSED"]
    elif template == "table":
        draw.text((54, 45), "INVENTORY", fill="black", font=heading)
        x_points = (54, 240, 408, 558)
        y_points = (120, 180, 240, 300, 360)
        for x in x_points:
            draw.line((x, y_points[0], x, y_points[-1]), fill="black", width=2)
        for y in y_points:
            draw.line((x_points[0], y, x_points[-1], y), fill="black", width=2)
        rows = (
            ("ITEM", "COUNT", "BIN"),
            ("ORANGE", "12", "C4"),
            ("INDIGO", "27", "F9"),
            ("SILVER", "8", "B2"),
        )
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                draw.text(
                    (x_points[column] + 12, y_points[row] + 18),
                    value,
                    fill="black",
                    font=small,
                )
        facts = ["INDIGO", "27", "F9"]
    elif template == "formula":
        draw.text((54, 45), "CALCULATION SHEET", fill="black", font=heading)
        draw.text((100, 180), "q = 7^2 + 13", fill="black", font=large)
        draw.text((100, 280), "Verified result: q = 62", fill="black", font=body)
        facts = ["7^2 + 13", "62"]
    elif template == "header_footer":
        draw.rectangle((36, 28, 576, 75), outline="black", width=2)
        draw.text((54, 40), "HEADER TOKEN: NORTHSTAR", fill="black", font=small)
        draw.multiline_text(
            (70, 170),
            "The body of this page contains\nthe marker LANTERN 503.",
            fill="black",
            font=body,
            spacing=10,
        )
        draw.line((36, 720, 576, 720), fill="black", width=2)
        draw.text((54, 738), "FOOTER TOKEN: SOUTHGATE", fill="black", font=small)
        facts = ["NORTHSTAR", "LANTERN 503", "SOUTHGATE"]
    elif template == "key_value":
        draw.text((54, 45), "SERVICE RECORD", fill="black", font=heading)
        entries = (
            ("DEVICE", "KITE-88"),
            ("OWNER", "MIRA LEE"),
            ("STATUS", "READY"),
            ("PORT", "2046"),
        )
        for row, (key, value) in enumerate(entries):
            y = 130 + row * 75
            draw.text((70, y), key, fill="black", font=body)
            draw.rounded_rectangle(
                (245, y - 8, 540, y + 42), radius=5, outline="black", width=2
            )
            draw.text((265, y), value, fill="black", font=body)
        facts = ["KITE-88", "MIRA LEE", "READY", "2046"]
    elif template == "numbered_list":
        draw.text((54, 45), "CHECKLIST", fill="black", font=heading)
        lines = ("1. Inspect valve B7", "2. Record pressure 91", "3. Sign code MINT-6")
        draw.multiline_text(
            (75, 140), "\n\n".join(lines), fill="black", font=body, spacing=12
        )
        facts = ["valve B7", "pressure 91", "MINT-6"]
    elif template == "mixed_layout":
        draw.text((54, 38), "DAILY REPORT", fill="black", font=heading)
        draw.text(
            (54, 95),
            "Summary: Project VIOLET remains on schedule.",
            fill="black",
            font=body,
        )
        draw.rectangle((54, 160, 558, 300), outline="black", width=2)
        draw.text((75, 185), "Milestone", fill="black", font=small)
        draw.text((330, 185), "Date", fill="black", font=small)
        draw.line((54, 230, 558, 230), fill="black", width=2)
        draw.text((75, 250), "Release candidate", fill="black", font=small)
        draw.text((330, 250), "2042-07-19", fill="black", font=small)
        draw.text((54, 370), "Approval code: PINE-440", fill="black", font=body)
        facts = ["Project VIOLET", "2042-07-19", "PINE-440"]
    else:
        raise AssetError("unknown synthetic document template")

    buffer = io.BytesIO()
    image.save(buffer, format="PDF", resolution=72.0, quality=95)
    payload, replacements = re.subn(
        rb"D:\d{14}Z",
        b"D:20000101000000Z",
        buffer.getvalue(),
    )
    if replacements != 2:
        raise AssetError("Pillow PDF date metadata contract drifted")
    return payload, facts


def build_fixture(font_source_root: Path, output_root: Path) -> dict[str, Any]:
    font_path = font_source_root / FONT_FILE["relative_member"]

    pdf_dir = output_root / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    total_pdf_bytes = 0
    pdf_digest = hashlib.sha256()
    for ordinal, template in enumerate(TEMPLATES):
        payload, facts = _render(template, font_path)
        sample_id = (
            "dsf_"
            + hashlib.sha256(
                f"{FIXED_SEED}|{template}|{ordinal}".encode("ascii")
            ).hexdigest()[:32]
        )
        filename = f"{sample_id}.pdf"
        path = pdf_dir / filename
        path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        inputs.append(
            {
                "sample_id": sample_id,
                "pdf_path": f"pdf/{filename}",
                "instruction": "Convert the page to structured Markdown while preserving all text.",
            }
        )
        references.append({"sample_id": sample_id, "required_facts": facts})
        total_pdf_bytes += len(payload)
        pdf_digest.update(f"{template}\t{len(payload)}\t{digest}\n".encode("ascii"))
    input_rows, input_sha, input_bytes = write_jsonl(
        output_root / "inputs.jsonl", inputs
    )
    reference_rows, reference_sha, reference_bytes = write_jsonl(
        output_root / "references.jsonl", references
    )
    return {
        "input": {
            "relative_path": "inputs.jsonl",
            "rows": input_rows,
            "bytes": input_bytes,
            "sha256": input_sha,
            "contains_labels": False,
        },
        "reference": {
            "relative_path": "references.jsonl",
            "rows": reference_rows,
            "bytes": reference_bytes,
            "sha256": reference_sha,
            "self_check_evaluator_only": True,
        },
        "pdf": {
            "directory": "pdf",
            "files": EXPECTED_ROWS,
            "bytes": total_pdf_bytes,
            "canonical_template_size_sha256_digest": pdf_digest.hexdigest(),
        },
        "statistics": {"template_counts": {template: 1 for template in TEMPLATES}},
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_kind": "optional_self_check_fixture_manifest",
        "dataset_key": DATASET_KEY,
        "status": "PASS_WITH_CAVEAT",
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
            "external_dataset": False,
            "font_archive": dict(FONT_ARCHIVE),
            "font_file": dict(FONT_FILE),
            "font_license": dict(FONT_LICENSE),
        },
        "generation": {
            "implementation": "Pillow deterministic raster-to-single-page-PDF renderer",
            "page_width_points": PAGE_SIZE[0],
            "page_height_points": PAGE_SIZE[1],
            "templates": list(TEMPLATES),
        },
        "self_check": {
            "candidate_visible_fields": ["current one-page PDF", "instruction"],
            "evaluator_only_fields": ["required_facts"],
            "metric": "fixture-only fraction of normalized required facts present",
            "interpretation": "PDF rasterization and document-output pipeline self-check only; not olmOCR-Bench score",
        },
        "processed": processed,
        "caveats": [
            "synthetic pages cover pipeline breakage, not real-document quality",
            "runtime PDF rasterizer and Markdown output normalization remain model-window responsibilities",
        ],
        "privacy": {
            "manifest_contains_pdf_text_or_gold": False,
            "input_and_reference_files_are_separate": True,
            "fixture_gold_is_public_by_generation_rule": True,
        },
        "reproduce": {
            "command": (
                "python scripts/data_assets/build_document_self_check_fixture.py "
                "--font-source-root assets/datasets/_sources/dejavu_fonts_2_37 "
                f"--output-root assets/datasets/{DATASET_KEY} "
                f"--manifest-output assets/datasets/{DATASET_KEY}/manifest.json"
            ),
        },
    }
