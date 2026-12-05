# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Aggregate Case results through Problem, Family, Level, and benchmark scores."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Iterable


SPEEDUP_RATE_P = 2.0


def _text(value: object) -> str:
    return "" if value is None else str(value)


def _number(value: object, *, default: float = 0.0) -> float:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _format(value: float) -> str:
    return f"{value:.6g}"


def _geometric_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return math.exp(sum(math.log(max(1.0, value)) for value in values) / len(values))


def _effective_speedup(row: dict[str, Any]) -> float:
    if _text(row.get("status")) != "passed":
        return 1.0
    return max(1.0, _number(row.get("speedup_score"), default=1.0))


def case_scores(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert one result row per Case into fallback-aware Case scores."""

    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        identity = (
            _text(row.get("level")),
            _text(row.get("family")),
            _text(row.get("problem_id")),
            _text(row.get("case_id")),
        )
        if not all(identity):
            raise ValueError(f"incomplete Case identity: {identity}")
        if identity in seen:
            raise ValueError(f"duplicate Case result: {'/'.join(identity)}")
        seen.add(identity)
        output.append(
            {
                "level": identity[0],
                "family": identity[1],
                "problem_id": identity[2],
                "case_id": identity[3],
                "status": _text(row.get("status")) or "failed",
                "case_score": _format(_effective_speedup(row)),
            }
        )
    return sorted(
        output,
        key=lambda row: (
            row["level"],
            row["family"],
            row["problem_id"],
            row["case_id"],
        ),
    )


def problem_scores(case_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in case_rows:
        grouped[
            (
                _text(row.get("level")),
                _text(row.get("family")),
                _text(row.get("problem_id")),
            )
        ].append(row)
    output = []
    for (level, family, problem_id), members in sorted(grouped.items()):
        values = [_number(row.get("case_score"), default=1.0) for row in members]
        output.append(
            {
                "level": level,
                "family": family,
                "problem_id": problem_id,
                "num_cases": len(members),
                "num_baseline_cases": sum(value <= 1.0 for value in values),
                "problem_score": _format(_geometric_mean(values)),
            }
        )
    return output


def family_scores(problem_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in problem_rows:
        grouped[(_text(row.get("level")), _text(row.get("family")))].append(row)
    output = []
    for (level, family), members in sorted(grouped.items()):
        values = [_number(row.get("problem_score"), default=1.0) for row in members]
        output.append(
            {
                "level": level,
                "family": family,
                "num_problems": len(members),
                "num_baseline_problems": sum(value <= 1.0 for value in values),
                "family_score": _format(_geometric_mean(values)),
            }
        )
    return output


def level_scores(family_rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in family_rows:
        grouped[_text(row.get("level"))].append(
            _number(row.get("family_score"), default=1.0)
        )
    return {level: _geometric_mean(values) for level, values in grouped.items()}


def speedup_rate(rows: Iterable[dict[str, Any]], p: float = SPEEDUP_RATE_P) -> float:
    rows = list(rows)
    passing = sum(
        _text(row.get("status")) == "passed" and _number(row.get("speedup_score")) >= p
        for row in rows
    )
    return passing / len(rows) if rows else 0.0


def aggregate(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    cases = case_scores(rows)
    problems = problem_scores(cases)
    families = family_scores(problems)
    levels = level_scores(families)
    return {
        "case_scores": cases,
        "problem_scores": problems,
        "family_scores": families,
        "level_scores": levels,
        "final_score": _geometric_mean(list(levels.values())),
        "quality_pass_rate": (
            sum(_text(row.get("status")) == "passed" for row in rows) / len(rows)
            if rows
            else 0.0
        ),
        "speedup_rate": speedup_rate(rows),
        "speedup_rate_p": SPEEDUP_RATE_P,
    }
