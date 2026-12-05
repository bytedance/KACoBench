# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic public-gold OCR fixture for optional harness self-checks."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import tarfile
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from kacobench.data_assets.recipes import load_recipe
from .manifest import (
    AssetError,
    download_verified_file,
    write_atomic,
    write_jsonl,
)
from .self_check_fixtures import FIXED_SEED


DATASET_KEY = "synthetic_ocr_6x4_self_check"
FAMILIES = ("plain_text", "digits", "rotated_text", "key_value", "table", "formula")
VARIANTS_PER_FAMILY = 4
EXPECTED_ROWS = len(FAMILIES) * VARIANTS_PER_FAMILY
IMAGE_SIZE = (640, 384)

_RECIPE = load_recipe("dejavu_fonts")
FONT_ARCHIVE = _RECIPE["font_archive"]
FONT_FILE = _RECIPE["font_file"]
FONT_LICENSE = _RECIPE["font_license"]


def prepare_font_source(root: Path) -> None:
    """Download the pinned font archive and materialize the two required members."""

    archive = root / FONT_ARCHIVE["filename"]
    download_verified_file(
        url=FONT_ARCHIVE["url"],
        target=archive,
    )
    with tarfile.open(archive, mode="r:bz2") as bundle:
        for record in (FONT_FILE, FONT_LICENSE):
            payload = bundle.extractfile(record["relative_member"]).read()
            write_atomic(root / record["relative_member"], payload)


def _draw_centered(
    draw: ImageDraw.ImageDraw, text: str, y: int, font: ImageFont.FreeTypeFont
) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    x = (IMAGE_SIZE[0] - (box[2] - box[0])) // 2
    draw.text((x, y), text, fill="black", font=font)


def _render(family: str, variant: int, font_path: Path) -> tuple[bytes, str, str, str]:
    image = Image.new("RGB", IMAGE_SIZE, "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(str(font_path), 34)
    body_font = ImageFont.truetype(str(font_path), 27)
    mono_font = ImageFont.truetype(str(font_path), 30)
    suffix = ("ALPHA", "BRAVO", "CHARLIE", "DELTA")[variant]

    if family == "plain_text":
        text = f"Public fixture {suffix}\nchecks clear OCR text."
        draw.multiline_text((64, 120), text, fill="black", font=body_font, spacing=16)
        question, answer, check = "Transcribe both lines.", text, "normalized_exact"
    elif family == "digits":
        answer = f"{3141 + variant * 2718:08d}"
        _draw_centered(draw, answer, 145, ImageFont.truetype(str(font_path), 64))
        question, check = "Read the eight-digit number.", "digits_exact"
    elif family == "rotated_text":
        answer = f"TURN {suffix}"
        layer = Image.new("RGBA", (430, 100), (255, 255, 255, 0))
        ImageDraw.Draw(layer).text((15, 20), answer, fill="black", font=title_font)
        angle = (-6, -3, 3, 6)[variant]
        layer = layer.rotate(
            angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white"
        )
        image.paste(layer.convert("RGB"), ((IMAGE_SIZE[0] - layer.width) // 2, 125))
        question, check = "Read the tilted phrase.", "normalized_exact"
    elif family == "key_value":
        key = ("CODE", "ZONE", "BATCH", "LEVEL")[variant]
        answer = f"{suffix}-{17 + variant}"
        draw.text((80, 105), f"{key}:", fill="black", font=title_font)
        draw.rounded_rectangle((260, 95, 570, 165), radius=8, outline="black", width=3)
        draw.text((280, 112), answer, fill="black", font=body_font)
        question, check = f"What is the value for {key}?", "normalized_exact"
    elif family == "table":
        values = ((7, 11), (13, 17), (19, 23), (29, 31))[variant]
        answer = str(values[1])
        x0, y0, width, height = 110, 80, 420, 210
        for x in (x0, x0 + width // 2, x0 + width):
            draw.line((x, y0, x, y0 + height), fill="black", width=3)
        for y in (y0, y0 + 70, y0 + 140, y0 + height):
            draw.line((x0, y, x0 + width, y), fill="black", width=3)
        cells = (("ITEM", "VALUE"), ("A", str(values[0])), ("B", str(values[1])))
        for row, pair in enumerate(cells):
            for column, text in enumerate(pair):
                draw.text(
                    (x0 + column * width // 2 + 30, y0 + row * 70 + 18),
                    text,
                    fill="black",
                    font=mono_font,
                )
        question, check = "What is the value in row B?", "digits_exact"
    elif family == "formula":
        a, b = ((3, 5), (4, 7), (6, 8), (9, 2))[variant]
        answer = str(a * a + b)
        formula = f"y = {a}^2 + {b}"
        _draw_centered(draw, formula, 125, ImageFont.truetype(str(font_path), 54))
        draw.text((205, 225), "Compute y.", fill="black", font=body_font)
        question, check = "Return the integer value of y.", "integer_exact"
    else:
        raise AssetError("unknown synthetic OCR family")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=9)
    return buffer.getvalue(), question, answer, check


def build_fixture(font_source_root: Path, output_root: Path) -> dict[str, Any]:
    font_path = font_source_root / FONT_FILE["relative_member"]

    image_dir = output_root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    image_digest = hashlib.sha256()
    total_image_bytes = 0
    for family in FAMILIES:
        family_counts[family] = 0
        for variant in range(VARIANTS_PER_FAMILY):
            payload, question, answer, check = _render(family, variant, font_path)
            sample_id = (
                "osf_"
                + hashlib.sha256(
                    f"{FIXED_SEED}|{family}|{variant}".encode("ascii")
                ).hexdigest()[:32]
            )
            filename = f"{sample_id}.png"
            path = image_dir / filename
            path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            inputs.append(
                {
                    "sample_id": sample_id,
                    "image_path": f"images/{filename}",
                    "question": question,
                }
            )
            references.append(
                {"sample_id": sample_id, "answer": answer, "check": check}
            )
            family_counts[family] += 1
            total_image_bytes += len(payload)
            image_digest.update(
                f"{family}\t{variant}\t{len(payload)}\t{digest}\n".encode("ascii")
            )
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
        "images": {
            "directory": "images",
            "files": EXPECTED_ROWS,
            "bytes": total_image_bytes,
            "canonical_family_variant_size_sha256_digest": image_digest.hexdigest(),
        },
        "statistics": {"family_counts": family_counts},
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
            "external_dataset": False,
            "font_archive": dict(FONT_ARCHIVE),
            "font_file": dict(FONT_FILE),
            "font_license": dict(FONT_LICENSE),
            "font_project": "DejaVu Fonts 2.37",
        },
        "generation": {
            "implementation": "Pillow deterministic raster renderer",
            "image_mode": "RGB",
            "image_width": IMAGE_SIZE[0],
            "image_height": IMAGE_SIZE[1],
            "families": list(FAMILIES),
            "variants_per_family": VARIANTS_PER_FAMILY,
        },
        "self_check": {
            "candidate_visible_fields": ["current RGB PNG", "question"],
            "evaluator_only_fields": ["answer", "check"],
            "metric": "fixture-only normalized exact, digit exact, or integer exact",
            "interpretation": "image processor and OCR pipeline self-check only; not OCRBench or olmOCR score",
        },
        "processed": processed,
        "privacy": {
            "manifest_contains_images_questions_or_gold": False,
            "input_and_reference_files_are_separate": True,
            "fixture_gold_is_public_by_generation_rule": True,
        },
        "reproduce": {
            "command": (
                "python scripts/data_assets/build_ocr_self_check_fixture.py "
                "--font-source-root assets/datasets/_sources/dejavu_fonts_2_37 "
                f"--output-root assets/datasets/{DATASET_KEY} "
                f"--manifest-output assets/datasets/{DATASET_KEY}/manifest.json"
            ),
        },
    }
