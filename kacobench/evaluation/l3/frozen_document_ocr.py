# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen single-page PDF raster, primitive markdown carrier, and fact-score boundary."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Sequence

from kacobench import runtime_env
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenDocumentOCRError(ValueError):
    pass


@dataclass(frozen=True)
class PublicDocumentInput:
    sample_id: str
    image: Any
    prompt: str


@dataclass(frozen=True)
class TrustedDocumentFacts:
    sample_ids: tuple[str, ...]
    categories: tuple[str, ...]
    facts: tuple[tuple[Mapping[str, Any], ...], ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenDocumentOCRError("frozen document leaf row/schema differs"),
    )


def rasterize_single_page_pdf(path: Path, *, dpi: int = 144) -> Any:
    from PIL import Image

    if type(dpi) is not int or not 72 <= dpi <= 300:
        raise FrozenDocumentOCRError("PDF raster DPI differs")
    path = Path(path)
    executable_text = shutil.which("pdftoppm")
    poppler_env = None
    if not executable_text:
        local = runtime_env.poppler_environment()
        if local is not None:
            executable_text = local["pdftoppm"]
            poppler_env = os.environ.copy()
            poppler_env["LD_LIBRARY_PATH"] = os.pathsep.join(
                value
                for value in (
                    local["LD_LIBRARY_PATH"],
                    poppler_env.get("LD_LIBRARY_PATH", ""),
                )
                if value
            )
    if not executable_text:
        raise FrozenDocumentOCRError(
            "pdftoppm is unavailable in the frozen evaluator runtime"
        )
    executable = Path(executable_text)
    if (
        not executable.is_absolute()
        or not executable.is_file()
        or not os.access(executable, os.X_OK)
    ):
        raise FrozenDocumentOCRError(
            "pdftoppm must resolve to an absolute executable file"
        )
    with tempfile.TemporaryDirectory(prefix="kaco-olmocr-raster-") as temporary:
        prefix = Path(temporary) / "page"
        result = subprocess.run(
            [
                str(executable),
                "-f",
                "1",
                "-l",
                "1",
                "-singlefile",
                "-r",
                str(dpi),
                "-png",
                str(path),
                str(prefix),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=poppler_env,
        )
        if result.returncode != 0:
            raise FrozenDocumentOCRError("bounded PDF rasterization failed")
        output = prefix.with_suffix(".png")
        if not output.is_file() or output.stat().st_size > 40_000_000:
            raise FrozenDocumentOCRError("bounded PDF raster output differs")
        with Image.open(output) as image:
            decoded = image.convert("RGB")
            if decoded.width * decoded.height > 50_000_000:
                raise FrozenDocumentOCRError("bounded PDF raster pixels differ")
            return decoded.copy()


def prepare_documents(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
    dpi: int = 144,
) -> tuple[tuple[PublicDocumentInput, ...], TrustedDocumentFacts]:
    root = Path(root)
    inputs = _jsonl(root / input_binding["relative_path"], input_binding)
    refs = _jsonl(root / reference_binding["relative_path"], reference_binding)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenDocumentOCRError("max_examples is outside frozen document panel")
    public, ids, categories, facts = [], [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("sample_id")
        if (
            sample_id != ref.get("sample_id")
            or type(sample_id) is not str
            or type(ref.get("category")) is not str
            or type(ref.get("facts")) is not list
        ):
            raise FrozenDocumentOCRError("document input/reference identity differs")
        if index >= cap:
            continue
        path = root / item.get("pdf_path", "")
        public.append(
            PublicDocumentInput(
                sample_id,
                rasterize_single_page_pdf(path, dpi=dpi),
                "<image>\nFree OCR. ",
            )
        )
        ids.append(sample_id)
        categories.append(ref["category"])
        facts.append(tuple(dict(value) for value in ref["facts"]))
    return tuple(public), TrustedDocumentFacts(
        tuple(ids), tuple(categories), tuple(facts)
    )


def run_document_ocr(
    public: Sequence[PublicDocumentInput],
    generate: Callable[[PublicDocumentInput], str],
) -> bytes:
    rows = []
    for item in public:
        text = generate(item)
        if type(text) is not str or len(text.encode("utf-8")) > 2_000_000:
            raise FrozenDocumentOCRError("document worker markdown differs")
        rows.append({"sample_id": item.sample_id, "markdown": text})
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()


def trusted_fact_score(
    state: TrustedDocumentFacts,
    payload: bytes,
    run_official_facts: Callable[[str, Sequence[Mapping[str, Any]]], Sequence[bool]],
) -> dict[str, Any]:
    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenDocumentOCRError("document carrier cardinality differs")
    correct = total = 0
    categories: dict[str, list[int]] = {}
    for sample_id, category, facts, row in zip(
        state.sample_ids, state.categories, state.facts, rows, strict=True
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "markdown"}
            or row["sample_id"] != sample_id
            or type(row["markdown"]) is not str
        ):
            raise FrozenDocumentOCRError("document carrier schema/identity differs")
        outcomes = run_official_facts(row["markdown"], facts)
        if (
            type(outcomes) not in {list, tuple}
            or len(outcomes) != len(facts)
            or any(type(value) is not bool for value in outcomes)
        ):
            raise FrozenDocumentOCRError("official document fact scorer output differs")
        passed = sum(outcomes)
        correct += passed
        total += len(outcomes)
        values = categories.setdefault(category, [0, 0])
        values[0] += passed
        values[1] += len(outcomes)
    if total == 0:
        raise FrozenDocumentOCRError("document fact panel is empty")
    category_scores = {
        name: values[0] / values[1] for name, values in sorted(categories.items())
    }
    return {
        "metric": "official_category_macro_fact_pass_rate",
        "score": sum(category_scores.values()) / len(category_scores),
        "correct": correct,
        "facts": total,
        "documents": len(rows),
        "categories": category_scores,
    }


__all__ = [
    "FrozenDocumentOCRError",
    "PublicDocumentInput",
    "TrustedDocumentFacts",
    "rasterize_single_page_pdf",
    "prepare_documents",
    "run_document_ocr",
    "trusted_fact_score",
]
