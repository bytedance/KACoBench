# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared trusted macro-per-assay Spearman evaluator for the frozen DMS panel."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Sequence

from .data import FrozenDMSSelection, FrozenProteinGymDataset


@dataclass(frozen=True)
class VariantPrediction:
    variant_id: str
    score: float


def _average_ranks(values: Sequence[float]) -> tuple[float, ...]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for offset in range(start, end):
            ranks[indexed[offset][0]] = rank
        start = end
    return tuple(ranks)


def _spearman(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Spearman inputs must have the same length of at least two")
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    numerator = sum(
        (x - left_mean) * (y - right_mean) for x, y in zip(left_ranks, right_ranks)
    )
    left_norm = sum((x - left_mean) ** 2 for x in left_ranks)
    right_norm = sum((y - right_mean) ** 2 for y in right_ranks)
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("Spearman is undefined for a constant assay vector")
    result = numerator / math.sqrt(left_norm * right_norm)
    if not math.isfinite(result):
        raise ValueError("Spearman result is non-finite")
    return result


def score_macro_spearman(
    dataset: FrozenProteinGymDataset | FrozenDMSSelection,
    predictions: Sequence[VariantPrediction],
) -> dict[str, int | float]:
    if len(predictions) != len(dataset.inputs):
        raise ValueError("prediction count must equal selected dataset count")
    by_id: dict[str, float] = {}
    for row in predictions:
        if type(row) is not VariantPrediction:
            raise TypeError("predictions must contain exact VariantPrediction values")
        if row.variant_id in by_id:
            raise ValueError("duplicate prediction variant_id")
        if type(row.score) is not float or not math.isfinite(row.score):
            raise ValueError("prediction scores must be exact finite floats")
        by_id[row.variant_id] = row.score
    expected_ids = {row.variant_id for row in dataset.inputs}
    if set(by_id) != expected_ids:
        raise ValueError("prediction id universe differs from selected dataset")

    assay_values: dict[str, tuple[list[float], list[float]]] = {}
    for item, reference in zip(dataset.inputs, dataset.references):
        experimental, predicted = assay_values.setdefault(item.assay_id, ([], []))
        experimental.append(reference.dms_score)
        predicted.append(by_id[item.variant_id])
    correlations = [
        _spearman(experimental, predicted)
        for experimental, predicted in assay_values.values()
    ]
    return {
        "macro_mean_spearman": sum(correlations) / len(correlations),
        "macro_median_spearman": statistics.median(correlations),
        "assay_count": len(correlations),
        "variant_count": len(predictions),
    }
