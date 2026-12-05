# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal, local-only frozen Whisper / LibriSpeech test-clean L3 route.

The trusted evaluator owns the frozen audio sidecar, transcript gold, Whisper preprocessing,
token decoding, and corpus WER.  The candidate sees one current label-free ``input_features``
tensor (plus an optional attention mask) and public generation bounds, and returns only bounded
generated token ids.  Checkpoint and dataset resolution are offline and use pinned resource versions.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import CheckpointMissing, ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_io import as_model_recipe, required_hf_snapshot


FAMILY = "seq2seq_asr"
TASK = "librispeech_whisper_asr"
DATASET_TASK = "librispeech_asr"
LARGE_V3_MODEL_ID = "openai/whisper-large-v3"
LARGE_V3_MODEL_REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
SAMPLE_RATE = 16_000
INPUT_FEATURE_SHAPE = (1, 128, 3000)
VOCAB_SIZE = 51_866
MAX_GENERATED_TOKENS = 448
LARGE_V3_DECODER_TOTAL_CAP = 448
LARGE_V3_DECODER_PREFIX_TOKENS = 4
LARGE_V3_MAX_NEW_TOKENS = LARGE_V3_DECODER_TOTAL_CAP - LARGE_V3_DECODER_PREFIX_TOKENS
LARGE_V3_FORCED_DECODER_IDS = [[1, 50259], [2, 50360], [3, 50364]]


class WhisperASRRouteError(RuntimeError):
    """The retained Whisper route or an untrusted output violated its frozen contract."""


@dataclass(frozen=True)
class WhisperEvalHelper:
    processor: Any
    decode_audio: Any


def _model_recipe(recipe: ModelRecipe | Mapping[str, Any]) -> ModelRecipe:
    value = as_model_recipe(recipe)
    allowed = {
        (LARGE_V3_MODEL_ID, LARGE_V3_MODEL_REVISION, "fp16"),
    }
    if (value.model, value.revision, value.dtype.lower()) not in allowed:
        raise WhisperASRRouteError(
            "Whisper route requires the exact frozen revision and official execution dtype"
        )
    return value


def _checkpoint_root(recipe: ModelRecipe) -> Path:
    return required_hf_snapshot(
        recipe.model,
        recipe.revision,
        CheckpointMissing(
            "KACO_CHECKPOINT_CACHE must name the prepared checkpoint root"
        ),
    )


def _load_processor(recipe: ModelRecipe | Mapping[str, Any]) -> Any:
    checked = _model_recipe(recipe)
    root = _checkpoint_root(checked)
    try:
        from transformers import WhisperProcessor

        return WhisperProcessor.from_pretrained(
            str(root), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        raise CheckpointMissing(
            "could not instantiate the local Whisper processor"
        ) from exc


def _load_model(recipe: ModelRecipe | Mapping[str, Any], *, device: str) -> Any:
    checked = _model_recipe(recipe)
    root = _checkpoint_root(checked)
    try:
        from transformers import WhisperForConditionalGeneration

        return (
            WhisperForConditionalGeneration.from_pretrained(
                str(root),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=_torch_dtype(checked.dtype),
            )
            .to(device)
            .eval()
        )
    except Exception as exc:
        raise CheckpointMissing(
            "could not instantiate the local Whisper model"
        ) from exc


def load_whisper_librispeech_examples(
    meta: Mapping[str, Any], *, max_examples: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Verify the frozen split leaves before applying an optional debug cap."""
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if not asset:
        raise WhisperASRRouteError(
            "Whisper-large-v3 requires its frozen split dataset asset"
        )
    return _load_split_asset_examples(asset, max_examples=max_examples)


def _load_split_asset_examples(
    asset: Mapping[str, Any], *, max_examples: int | None
) -> dict[str, list[dict[str, Any]]]:
    """Join the frozen split leaves only inside the trusted evaluator.

    The returned rows may contain references because they never cross the candidate boundary;
    :func:`_prepared_audio` emits only the current feature tensor to the worker.
    """
    data_root = asset_paths.dataset_cache()
    root = data_root / str(asset.get("dataset_key", ""))

    def read(binding: Mapping[str, Any], *, array: bool = False) -> Any:
        path = root / str(binding.get("relative_path", ""))
        raw = path.read_bytes()
        value = (
            json.loads(raw)
            if array
            else [json.loads(line) for line in raw.splitlines()]
        )
        expected = int(binding.get("records" if array else "rows", -1))
        observed = value.get("records") if array and type(value) is dict else value
        if type(observed) is not list or len(observed) != expected:
            raise WhisperASRRouteError("frozen Whisper leaf row count differs")
        return observed

    inputs = read(asset["input"])
    references = read(asset["reference"])
    audio_rows = read(asset["audio_sidecar"], array=True)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or isinstance(cap, bool) or not 1 <= cap <= len(inputs):
        raise WhisperASRRouteError("max_examples is outside the frozen Whisper panel")
    joined = []
    for index, (public, reference, audio) in enumerate(
        zip(inputs, references, audio_rows, strict=True)
    ):
        sample_id = public.get("row_id")
        if (
            sample_id != reference.get("row_id")
            or sample_id != audio.get("record_key")
            or public.get("audio_sidecar_ordinal") != index
            or audio.get("ordinal") != index
            or public.get("audio_sha256") != audio.get("sha256")
            or public.get("audio_num_samples") != audio.get("num_samples")
        ):
            raise WhisperASRRouteError("frozen Whisper split identities differ")
        if index < cap:
            joined.append(
                {
                    "sample_id": sample_id,
                    "text": reference.get("transcript"),
                    "_frozen_audio_root": str(root),
                    "_frozen_audio": dict(audio),
                }
            )
    return {DATASET_TASK: joined}


def load_whisper_eval_helper(
    recipe: ModelRecipe | Mapping[str, Any], *, allow_download: bool = True
) -> WhisperEvalHelper:
    """Bind the exact local processor to the exact projected LibriSpeech sidecar."""
    del allow_download
    checked = _model_recipe(recipe)
    processor = _load_processor(checked)

    def split_leaf_only(_example: Mapping[str, Any]) -> tuple[Any, int]:
        raise WhisperASRRouteError(
            "Whisper-large-v3 audio must resolve through the prepared split leaf"
        )

    return WhisperEvalHelper(processor=processor, decode_audio=split_leaf_only)


def build_whisper_asr_case_input(
    meta: Mapping[str, Any],
    root: Any,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    """Build a small processor-produced public input around the exact local model."""
    del root, allow_download
    model_config = (meta.get("parameters") or {}).get("model_config") or {}
    if model_config.get("task") != TASK:
        raise WhisperASRRouteError(f"Whisper model_config.task must be {TASK!r}")
    recipe = _model_recipe(
        ModelRecipe.from_mapping(dict(meta.get("model_recipe") or {}))
    )
    model = _load_model(recipe, device=device)
    config = getattr(model, "config", None)
    vocab_size = int(getattr(config, "vocab_size", 0))
    expected_vocab = VOCAB_SIZE
    if vocab_size != expected_vocab:
        raise WhisperASRRouteError(
            f"Whisper checkpoint vocab_size {vocab_size} != frozen {expected_vocab}"
        )
    import numpy as np

    generation = {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": LARGE_V3_MAX_NEW_TOKENS,
        "forced_decoder_ids": LARGE_V3_FORCED_DECODER_IDS,
    }
    feature_size = 128
    max_generated_tokens = LARGE_V3_DECODER_TOTAL_CAP
    sample_count = 3 * SAMPLE_RATE
    time = np.arange(sample_count, dtype=np.float32) / SAMPLE_RATE
    envelope = (
        np.sin(np.pi * np.arange(sample_count, dtype=np.float32) / sample_count) ** 2
    )
    waveform = envelope * (
        0.12
        * np.sin(2 * np.pi * (145.0 + 22.0 * np.sin(2 * np.pi * 1.7 * time)) * time)
        + 0.04 * np.sin(2 * np.pi * 290.0 * time)
        + 0.02 * np.sin(2 * np.pi * 435.0 * time)
    )
    helper = WhisperEvalHelper(
        processor=_load_processor(recipe),
        decode_audio=lambda _example: (waveform.astype(np.float32), SAMPLE_RATE),
    )
    public_tensors = _prepared_audio(
        {},
        helper,
        device=device,
        feature_size=feature_size,
        dtype=_torch_dtype(recipe.dtype),
    )
    return {
        **public_tensors,
        "attention_mask": public_tensors.get("attention_mask"),
        "module": model,
        "gen_kwargs": generation,
        "vocab_size": expected_vocab,
        "max_generated_tokens": max_generated_tokens,
        "feature_size": feature_size,
        "sampling_rate": SAMPLE_RATE,
        "model_kind": "whisper_seq2seq_asr",
        "_dtype": _torch_dtype(recipe.dtype),
    }


def whisper_asr_baseline(case_input: Mapping[str, Any]) -> Any:
    kwargs = dict(case_input["gen_kwargs"])
    kwargs["input_features"] = case_input["input_features"]
    mask = case_input.get("attention_mask")
    if mask is not None:
        kwargs["attention_mask"] = mask
    return case_input["module"].generate(**kwargs)


def make_whisper_asr_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return whisper_asr_baseline


def validate_whisper_generated_ids(
    output: Any,
    *,
    expected_batch: int = 1,
    max_tokens: int = MAX_GENERATED_TOKENS,
    vocab_size: int = VOCAB_SIZE,
) -> Any:
    """Return an independent CPU int64 generated-id wire; never coerce floats/wrappers."""
    import torch

    integer_types = (torch.uint8, torch.int16, torch.int32, torch.int64)
    if (
        type(output) is not torch.Tensor
        or object.__getattribute__(output, "__dict__")
        or output.layout is not torch.strided
        or output.ndim != 2
        or tuple(output.shape[:1]) != (expected_batch,)
        or not 1 <= int(output.shape[1]) <= int(max_tokens)
        or output.dtype not in integer_types
    ):
        raise WhisperASRRouteError(
            "Whisper output must be bounded base integer [B,T] token ids"
        )
    clean = output.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if bool((clean < 0).any()) or bool((clean >= int(vocab_size)).any()):
        raise WhisperASRRouteError(
            "Whisper generated token id is outside the frozen vocabulary"
        )
    return clean


def _prepared_audio(
    example: Mapping[str, Any],
    helper: WhisperEvalHelper,
    *,
    device: str,
    feature_size: int = 128,
    dtype: Any = None,
) -> dict[str, Any]:
    import torch

    if "_frozen_audio" in example:
        import soundfile as sf

        audio = example["_frozen_audio"]
        blob = Path(str(example["_frozen_audio_root"])) / str(audio.get("blob", ""))
        waveform, sampling_rate = sf.read(blob, dtype="float32", always_2d=False)
        if getattr(waveform, "ndim", None) != 1 or len(waveform) != audio.get(
            "num_samples"
        ):
            raise WhisperASRRouteError(
                "selected frozen Whisper waveform geometry differs"
            )
    else:
        waveform, sampling_rate = helper.decode_audio(example)
    if int(sampling_rate) != SAMPLE_RATE:
        raise WhisperASRRouteError("LibriSpeech sidecar audio must be native 16 kHz")
    encoded = helper.processor.feature_extractor(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )
    features = encoded["input_features"]
    model_dtype = torch.float32 if dtype is None else dtype
    if (
        type(features) is not torch.Tensor
        or features.dtype is not torch.float32
        or tuple(features.shape) != (1, int(feature_size), 3000)
        or not bool(torch.isfinite(features).all())
    ):
        raise WhisperASRRouteError(
            "Whisper processor violated the frozen "
            f"[1,{int(feature_size)},3000] preprocessing ABI before the "
            f"{model_dtype} model-execution cast"
        )
    tensors = {
        "input_features": features.contiguous().to(device=device, dtype=model_dtype)
    }
    mask = encoded.get("attention_mask")
    if mask is not None:
        if type(mask) is not torch.Tensor or mask.ndim != 2 or int(mask.shape[0]) != 1:
            raise WhisperASRRouteError("Whisper attention_mask has invalid geometry")
        mask = mask.to(dtype=torch.int64).contiguous()
        if bool(((mask != 0) & (mask != 1)).any()):
            raise WhisperASRRouteError("Whisper attention_mask must be binary")
        tensors["attention_mask"] = mask.to(device)
    return tensors


def _decoded_text(helper: WhisperEvalHelper, generated_ids: Any) -> str:
    values = helper.processor.batch_decode(generated_ids, skip_special_tokens=True)
    if (
        type(values) not in (list, tuple)
        or len(values) != 1
        or type(values[0]) is not str
    ):
        raise WhisperASRRouteError(
            "Whisper trusted decoder must return exactly one string"
        )
    return values[0]


def _score_whisper_texts(
    examples: Sequence[Mapping[str, Any]],
    predictions: Sequence[str],
    *,
    task: str = DATASET_TASK,
) -> dict[str, Any]:
    if not examples or len(examples) != len(predictions):
        raise WhisperASRRouteError("Whisper transcript/reference cardinality differs")
    references: list[str] = []
    for example in examples:
        transcript = example.get("text")
        if type(transcript) is not str or not transcript.strip():
            raise WhisperASRRouteError("trusted LibriSpeech row has no transcript")
        references.append(transcript)
    if any(type(value) is not str for value in predictions):
        raise WhisperASRRouteError("Whisper prediction must be text")

    from kacobench.evaluation.l3.seq2seq_asr import corpus_word_error_statistics

    stats = corpus_word_error_statistics(tuple(references), tuple(predictions))
    quality = float(stats.wer)
    return {
        "task": task,
        "metric": "corpus_WER",
        "acc": quality,
        "quality": quality,
        "wer": float(stats.wer),
        "word_errors": int(stats.word_errors),
        "reference_words": int(stats.reference_words),
        "exact_match_count": int(stats.exact_match_count),
        "n": int(stats.total),
    }


def evaluate_whisper_asr(
    forward_fn: Any,
    examples: Sequence[Mapping[str, Any]],
    *,
    helper: WhisperEvalHelper,
    case_input: Mapping[str, Any],
    device: str,
    task: str = DATASET_TASK,
) -> dict[str, Any]:
    if not examples:
        raise WhisperASRRouteError("Whisper evaluation requires a non-empty panel")
    predictions: list[str] = []
    for example in examples:
        tensors = _prepared_audio(
            example,
            helper,
            device=device,
            feature_size=int(case_input.get("feature_size", 128)),
            dtype=case_input.get("_dtype"),
        )
        call_input = dict(case_input)
        call_input.update(tensors)
        if "attention_mask" not in tensors:
            call_input["attention_mask"] = None
        generated = validate_whisper_generated_ids(
            forward_fn(call_input),
            expected_batch=1,
            max_tokens=int(case_input["max_generated_tokens"]),
            vocab_size=int(case_input["vocab_size"]),
        )
        predictions.append(_decoded_text(helper, generated))
    return _score_whisper_texts(examples, predictions, task=task)


def eval_whisper_asr_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: WhisperEvalHelper,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {DATASET_TASK}:
        raise WhisperASRRouteError("Whisper route accepts only LibriSpeech test-clean")
    row = evaluate_whisper_asr(
        forward_fn,
        by_task[DATASET_TASK],
        helper=helper,
        case_input=case_input,
        device=device,
    )
    return float(row["quality"]), [row]


def prepare_whisper_asr_timing(
    *,
    scored_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    helper: WhisperEvalHelper,
    case_input: Mapping[str, Any],
    params: Mapping[str, Any],
    ref_dtype: Any,
    baseline_fn: Any,
    device: str,
    timed_input_seed: int | None = None,
    n_prompts: int | None = None,
) -> tuple[Any, Any, str]:
    """Prepare distinct real, gold-free audio features off clock for ASR timing."""
    del params, ref_dtype, baseline_fn
    examples = list(scored_by_task.get(DATASET_TASK) or [])
    count = int(n_prompts or 1)
    if count <= 0 or len(examples) < count:
        raise WhisperASRRouteError(
            f"Whisper timing needs {count} distinct real utterances, found {len(examples)}"
        )
    order = list(range(len(examples)))
    random.Random(0 if timed_input_seed is None else int(timed_input_seed)).shuffle(
        order
    )
    prepared = tuple(
        _prepared_audio(
            examples[index],
            helper,
            device=device,
            feature_size=int(case_input.get("feature_size", 128)),
            dtype=case_input.get("_dtype"),
        )
        for index in order[:count]
    )

    def input_for(index: int) -> dict[str, Any]:
        if not 0 <= int(index) < len(prepared):
            raise IndexError("Whisper timing stream exhausted")
        ci = dict(case_input)
        ci.update(
            {name: tensor.clone() for name, tensor in prepared[int(index)].items()}
        )
        if "attention_mask" not in prepared[int(index)]:
            ci["attention_mask"] = None
        ci["gen_kwargs"] = dict(case_input["gen_kwargs"])
        return ci

    return (lambda forward: lambda ci: forward(ci)), input_for, "forward"


def isolated_whisper_asr_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: WhisperEvalHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    """Ship one current no-gold feature tensor; retain transcript/decode/WER here."""
    if not examples:
        raise WhisperASRRouteError(
            "Whisper isolated evaluation requires a non-empty panel"
        )
    predictions: list[str] = []
    for example in examples:
        tensors = _prepared_audio(
            example,
            helper,
            device=device,
            feature_size=int(case_input.get("feature_size", 128)),
            dtype=case_input.get("_dtype"),
        )
        generated = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[
                {
                    "expected_batch": 1,
                    "max_tokens": int(case_input["max_generated_tokens"]),
                    "vocab_size": int(case_input["vocab_size"]),
                }
            ],
        )
        ids = validate_whisper_generated_ids(
            generated,
            expected_batch=1,
            max_tokens=int(case_input["max_generated_tokens"]),
            vocab_size=int(case_input["vocab_size"]),
        )
        predictions.append(_decoded_text(helper, ids))

    row = _score_whisper_texts(examples, predictions)
    return float(row["quality"]), [row]


__all__ = [
    "FAMILY",
    "TASK",
    "DATASET_TASK",
    "VOCAB_SIZE",
    "MAX_GENERATED_TOKENS",
    "WhisperASRRouteError",
    "WhisperEvalHelper",
    "build_whisper_asr_case_input",
    "load_whisper_eval_helper",
    "load_whisper_librispeech_examples",
    "whisper_asr_baseline",
    "make_whisper_asr_baseline_fn",
    "validate_whisper_generated_ids",
    "eval_whisper_asr_accuracy",
    "prepare_whisper_asr_timing",
    "isolated_whisper_asr_accuracy",
]
