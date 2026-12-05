# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared ASR text validation and corpus word-error scoring.

Normalization, tokenization and micro aggregation preserve the frozen scoring protocol.
Model loading, checkpoints and generated token handling belong to the formal route.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

MAX_TRANSCRIPT_UTF8_BYTES = 65_536
MAX_PREDICTION_UTF8_BYTES = 65_536


class ASRContractError(ValueError):
    """Base error for strict ASR text scoring validation."""


class DecodedTextError(ASRContractError):
    """Trusted-orchestrator prediction text violated the exact text wire."""


def _validate_text(
    value: Any,
    *,
    name: str,
    byte_budget: int,
    allow_empty_normalized: bool,
    error_type: type[ASRContractError],
) -> str:
    if type(value) is not str:
        raise error_type(f"{name} must be an exact str")
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise error_type(f"{name} must be strict UTF-8 scalar Unicode") from exc
    if len(encoded) > byte_budget:
        raise error_type(f"{name} exceeds its {byte_budget}-byte UTF-8 budget")
    for index, character in enumerate(value):
        category = unicodedata.category(character)
        if category in {"Cc", "Cf", "Cs"}:
            raise error_type(
                f"{name}[{index}] has forbidden Unicode category {category}"
            )
    normalized = " ".join(value.upper().split())
    if not allow_empty_normalized and not normalized:
        raise error_type(f"{name} must contain at least one normalized reference word")
    return value


@dataclass(frozen=True, slots=True)
class CorpusWERStatistics:
    word_errors: int
    reference_words: int
    wer: float
    exact_match_count: int
    total: int


def word_levenshtein(
    reference_words: tuple[str, ...], prediction_words: tuple[str, ...]
) -> int:
    """Dependency-free unit-cost word Levenshtein distance."""

    if type(reference_words) is not tuple or type(prediction_words) is not tuple:
        raise DecodedTextError("word sequences must be exact tuples")
    if any(
        type(word) is not str or not word for word in reference_words + prediction_words
    ):
        raise DecodedTextError("word sequences must contain non-empty exact strings")
    previous = list(range(len(prediction_words) + 1))
    for row_index, reference_word in enumerate(reference_words, start=1):
        current = [row_index]
        for column_index, prediction_word in enumerate(prediction_words, start=1):
            substitution = previous[column_index - 1] + (
                reference_word != prediction_word
            )
            deletion = previous[column_index] + 1
            insertion = current[column_index - 1] + 1
            current.append(min(substitution, deletion, insertion))
        previous = current
    return previous[-1]


def corpus_word_error_statistics(
    references: tuple[str, ...],
    predictions: tuple[str, ...],
) -> CorpusWERStatistics:
    """Compute deterministic micro corpus WER and normalized exact-match count."""

    if type(references) is not tuple or type(predictions) is not tuple:
        raise DecodedTextError("references and predictions must be exact tuples")
    if not references or len(references) != len(predictions):
        raise DecodedTextError(
            "references/predictions must be non-empty and have equal length"
        )
    word_errors = 0
    reference_words = 0
    exact_matches = 0
    for index, (reference, prediction) in enumerate(zip(references, predictions)):
        _validate_text(
            reference,
            name=f"references[{index}]",
            byte_budget=MAX_TRANSCRIPT_UTF8_BYTES,
            allow_empty_normalized=False,
            error_type=DecodedTextError,
        )
        _validate_text(
            prediction,
            name=f"predictions[{index}]",
            byte_budget=MAX_PREDICTION_UTF8_BYTES,
            allow_empty_normalized=True,
            error_type=DecodedTextError,
        )
        normalized_reference = " ".join(reference.upper().split())
        normalized_prediction = " ".join(prediction.upper().split())
        reference_tuple = tuple(normalized_reference.split(" "))
        prediction_tuple = (
            tuple(normalized_prediction.split(" ")) if normalized_prediction else ()
        )
        word_errors += word_levenshtein(reference_tuple, prediction_tuple)
        reference_words += len(reference_tuple)
        exact_matches += int(normalized_reference == normalized_prediction)
    if reference_words <= 0:
        raise DecodedTextError(
            "corpus WER requires at least one normalized reference word"
        )
    return CorpusWERStatistics(
        word_errors=word_errors,
        reference_words=reference_words,
        wer=word_errors / reference_words,
        exact_match_count=exact_matches,
        total=len(references),
    )


__all__ = [
    "ASRContractError",
    "CorpusWERStatistics",
    "DecodedTextError",
    "MAX_PREDICTION_UTF8_BYTES",
    "MAX_TRANSCRIPT_UTF8_BYTES",
    "corpus_word_error_statistics",
    "word_levenshtein",
]
