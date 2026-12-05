# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen speech-to-speech carrier and trusted ASR-BLEU reducer."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenS2STError(ValueError):
    pass


@dataclass(frozen=True)
class PublicSpeechInput:
    sample_id: str
    waveform: Any
    sample_rate: int
    source_language: str
    target_language: str


@dataclass(frozen=True)
class TrustedSpeechReferences:
    sample_ids: tuple[str, ...]
    references: tuple[str, ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenS2STError("frozen S2ST leaf row/schema differs"),
    )


def prepare_speech_panel(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
) -> tuple[tuple[PublicSpeechInput, ...], TrustedSpeechReferences]:
    import numpy as np
    import soundfile as sf

    root = Path(root)
    inputs = _jsonl(root / input_binding["relative_path"], input_binding)
    refs = _jsonl(root / reference_binding["relative_path"], reference_binding)
    panel_root = root / Path(input_binding["relative_path"]).parent
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenS2STError("max_examples is outside the frozen S2ST panel")
    public, ids, references = [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id = item.get("sample_id")
        if (
            sample_id != ref.get("sample_id")
            or type(sample_id) is not str
            or type(ref.get("english_reference")) is not str
        ):
            raise FrozenS2STError("S2ST input/reference identity differs")
        if item.get("source_language") != "deu" or item.get("target_language") != "eng":
            raise FrozenS2STError("S2ST frozen language direction differs")
        if index >= cap:
            continue
        audio_path = item.get("audio_path")
        if type(audio_path) is not str or Path(audio_path).parent.name != "audio":
            raise FrozenS2STError("S2ST audio path differs")
        waveform, sample_rate = sf.read(
            panel_root / audio_path, dtype="float32", always_2d=False
        )
        if (
            waveform.ndim != 1
            or sample_rate != 16000
            or not np.isfinite(waveform).all()
        ):
            raise FrozenS2STError("S2ST source waveform differs")
        public.append(PublicSpeechInput(sample_id, waveform, sample_rate, "deu", "eng"))
        ids.append(sample_id)
        references.append(ref["english_reference"])
    return tuple(public), TrustedSpeechReferences(tuple(ids), tuple(references))


def run_speech_generation(
    public: Sequence[PublicSpeechInput],
    generate: Callable[[PublicSpeechInput], tuple[int, Sequence[float]]],
) -> bytes:
    rows = []
    for item in public:
        result = generate(item)
        if type(result) is not tuple or len(result) != 2:
            raise FrozenS2STError("S2ST worker result differs")
        sample_rate, waveform = result
        if (
            type(sample_rate) is not int
            or not 8000 <= sample_rate <= 48000
            or type(waveform) not in {list, tuple}
            or not 1 <= len(waveform) <= 4_800_000
        ):
            raise FrozenS2STError("S2ST generated waveform geometry differs")
        values = [float(value) for value in waveform]
        if any(not math.isfinite(value) or abs(value) > 1.0 for value in values):
            raise FrozenS2STError("S2ST generated waveform values differ")
        rows.append(
            {
                "sample_id": item.sample_id,
                "sample_rate": sample_rate,
                "waveform": values,
            }
        )
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()


def trusted_asr_bleu(
    state: TrustedSpeechReferences,
    payload: bytes,
    transcribe: Callable[[Sequence[Sequence[float]], Sequence[int]], Sequence[str]],
) -> dict[str, Any]:
    import sacrebleu

    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenS2STError("S2ST carrier cardinality differs")
    waveforms = []
    sample_rates = []
    for sample_id, row in zip(state.sample_ids, rows, strict=True):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "sample_rate", "waveform"}
            or row["sample_id"] != sample_id
        ):
            raise FrozenS2STError("S2ST carrier schema/identity differs")
        waveform, sample_rate = row["waveform"], row["sample_rate"]
        if (
            type(sample_rate) is not int
            or type(waveform) is not list
            or not waveform
            or any(
                type(value) not in {int, float} or not math.isfinite(float(value))
                for value in waveform
            )
        ):
            raise FrozenS2STError("S2ST carrier waveform differs")
        waveforms.append([float(value) for value in waveform])
        sample_rates.append(sample_rate)
    hypotheses = transcribe(waveforms, sample_rates)
    if (
        type(hypotheses) not in {list, tuple}
        or len(hypotheses) != len(rows)
        or any(type(text) is not str for text in hypotheses)
    ):
        raise FrozenS2STError("trusted ASR output differs")
    score = sacrebleu.corpus_bleu(
        hypotheses, [list(state.references)], tokenize="13a"
    ).score
    return {
        "metric": "asr_bleu",
        "score": score / 100.0,
        "bleu": score,
        "count": len(rows),
        "tokenize": "13a",
    }


__all__ = [
    "FrozenS2STError",
    "PublicSpeechInput",
    "TrustedSpeechReferences",
    "prepare_speech_panel",
    "run_speech_generation",
    "trusted_asr_bleu",
]
