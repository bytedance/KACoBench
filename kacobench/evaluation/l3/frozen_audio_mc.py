# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Contains a modified MMAU answer-matching implementation (official_string_match).
# Source: Sakshi113/MMAU, revision 110127f54c0dfba3faa5ec9feee4a7e4148679c5.
# Modified for KACoBench: typed matching helper; execution and aggregation are separate.
# Apache-2.0: see THIRD_PARTY_LICENSES/MMAU.txt and THIRD_PARTY_NOTICES.md.

"""Frozen audio multiple-choice loader, primitive carrier, and trusted reducer."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenAudioMCError(ValueError):
    pass


@dataclass(frozen=True)
class PublicAudioMCInput:
    sample_id: str
    waveform: Any
    sample_rate: int
    question: str
    choices: tuple[str, ...]


@dataclass(frozen=True)
class TrustedAudioMC:
    sample_ids: tuple[str, ...]
    answers: tuple[str, ...]
    choices: tuple[tuple[str, ...], ...]
    tasks: tuple[str, ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenAudioMCError("frozen audio-MC leaf row/schema differs"),
    )


def prepare_audio_mc(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
) -> tuple[tuple[PublicAudioMCInput, ...], TrustedAudioMC]:
    import numpy as np
    import soundfile as sf

    root = Path(root)
    inputs = _jsonl(root / input_binding["relative_path"], input_binding)
    refs = _jsonl(root / reference_binding["relative_path"], reference_binding)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenAudioMCError("max_examples is outside the frozen audio-MC panel")
    public, ids, answers, all_choices, tasks = [], [], [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("row_id")
        choices = item.get("choices")
        if sample_id != ref.get("row_id") or type(sample_id) is not str:
            raise FrozenAudioMCError("audio-MC input/reference ids differ")
        if (
            type(choices) is not list
            or not 2 <= len(choices) <= 8
            or any(type(choice) is not str or not choice for choice in choices)
        ):
            raise FrozenAudioMCError("audio-MC choices differ")
        if (
            choices != ref.get("choices")
            or ref.get("answer") not in choices
            or type(ref.get("task")) is not str
        ):
            raise FrozenAudioMCError("audio-MC trusted reference differs")
        if index >= cap:
            continue
        audio = item.get("audio")
        if type(audio) is not dict:
            raise FrozenAudioMCError("audio-MC audio binding differs")
        blob = root / audio.get("relative_path", "")
        waveform, sample_rate = sf.read(blob, dtype="float32", always_2d=False)
        # soundfile represents multichannel audio as [frames, channels], while
        # the official Voxtral processor accepts one mono stream. Channel
        # mixing is input preprocessing, not an evaluator-side restriction.
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1, dtype=np.float32)
        if waveform.ndim != 1:
            raise FrozenAudioMCError(
                "selected audio-MC waveform cannot be converted to mono"
            )
        waveform = np.ascontiguousarray(waveform, dtype=np.float32)
        if not np.isfinite(waveform).all():
            raise FrozenAudioMCError("selected audio-MC waveform is non-finite")
        question = item.get("question")
        if type(question) is not str or not question:
            raise FrozenAudioMCError("audio-MC question differs")
        public.append(
            PublicAudioMCInput(
                sample_id, waveform, sample_rate, question, tuple(choices)
            )
        )
        ids.append(sample_id)
        answers.append(ref["answer"])
        all_choices.append(tuple(choices))
        tasks.append(ref["task"])
    return tuple(public), TrustedAudioMC(
        tuple(ids), tuple(answers), tuple(all_choices), tuple(tasks)
    )


def fixed_prompt(question: str, choices: Sequence[str]) -> str:
    if type(question) is not str or not question or not 2 <= len(choices) <= 8:
        raise FrozenAudioMCError("audio-MC prompt input differs")
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    options = "\n".join(
        f"{labels[index]}. {choice}" for index, choice in enumerate(choices)
    )
    return (
        "Answer the multiple-choice question using the audio. Return only the exact text of one choice.\nQuestion: "
        + question
        + "\nChoices:\n"
        + options
    )


def official_string_match(answer: str, prediction: str, choices: Sequence[str]) -> bool:
    """Exact MMAU official lowercase Unicode word-token-set matcher."""

    tokenize = lambda text: set(re.findall(r"\b\w+\b", text.lower()))
    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)
    if not prediction_tokens:
        return False
    incorrect_tokens: set[str] = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)
    return answer_tokens.issubset(prediction_tokens) and prediction_tokens.isdisjoint(
        incorrect_tokens
    )


def trusted_accuracy(state: TrustedAudioMC, payload: bytes) -> dict[str, Any]:
    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenAudioMCError("audio-MC carrier cardinality differs")
    task_totals: dict[str, list[int]] = {}
    correct = 0
    for sample_id, answer, choices, task, row in zip(
        state.sample_ids, state.answers, state.choices, state.tasks, rows, strict=True
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "text"}
            or row["sample_id"] != sample_id
            or type(row["text"]) is not str
        ):
            raise FrozenAudioMCError("audio-MC carrier schema/identity differs")
        matched = official_string_match(answer, row["text"], choices)
        correct += int(matched)
        values = task_totals.setdefault(task, [0, 0])
        values[0] += int(matched)
        values[1] += 1
    return {
        "metric": "accuracy",
        "score": correct / len(rows),
        "correct": correct,
        "count": len(rows),
        "components": {
            task: values[0] / values[1] for task, values in sorted(task_totals.items())
        },
    }


__all__ = [
    "FrozenAudioMCError",
    "PublicAudioMCInput",
    "TrustedAudioMC",
    "prepare_audio_mc",
    "fixed_prompt",
    "official_string_match",
    "trusted_accuracy",
]
