# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified SeamlessM4T-v2/FLEURS speech-to-speech route and trusted ASR-BLEU scorer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_s2st import (
    PublicSpeechInput,
    TrustedSpeechReferences,
    prepare_speech_panel,
    run_speech_generation,
    trusted_asr_bleu,
)
from kacobench.evaluation.l3.frozen_io import (
    as_model_recipe as _recipe,
    find_local_snapshot,
)


FAMILY = "frozen_speech_to_speech_generate"
TASK = "FLEURS_deu_to_eng_speech_translation"
MODEL_ID = "facebook/seamless-m4t-v2-large"
MODEL_REVISION = "5f8cc790b19fc3f67a61c105133b20b34e3dcb76"
ASR_ID = "openai/whisper-large-v3"
ASR_REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
INPUT_KEYS = ("input_features", "attention_mask")
MAX_NEW_TOKENS = 256
ASR_DECODER_TOTAL_CAP = 448
ASR_DECODER_PREFIX_TOKENS = 4
ASR_MAX_NEW_TOKENS = ASR_DECODER_TOTAL_CAP - ASR_DECODER_PREFIX_TOKENS
ASR_FORCED_DECODER_IDS = [[1, 50259], [2, 50360], [3, 50364]]
ASR_BATCH_SIZE = 4
MAX_WAVEFORM_SAMPLES = 4_800_000
SAMPLE_RATE = 16_000


def _snapshot(model: str, revision: str) -> Path:
    return find_local_snapshot(
        model,
        revision,
        required=("config.json",),
        missing=f"exact local snapshot missing for {model}@{revision}",
    )


def _model_root() -> Path:
    return _snapshot(MODEL_ID, MODEL_REVISION)


def _asr_root() -> Path:
    return _snapshot(ASR_ID, ASR_REVISION)


@dataclass(frozen=True)
class S2STHelper:
    source_processor: Any
    asr_processor: Any
    asr_module: Any
    asr_device: str


def load_seamless_s2st_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
    load_asr: bool = True,
) -> S2STHelper:
    del recipe, allow_download
    import torch
    from transformers import (
        AutoProcessor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    source = AutoProcessor.from_pretrained(_model_root(), local_files_only=True)
    if not load_asr:
        # L2 capture only prepares Seamless inputs; Whisper is a grading model.
        return S2STHelper(source, None, None, "cpu")
    asr_processor = WhisperProcessor.from_pretrained(_asr_root(), local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr_module = (
        WhisperForConditionalGeneration.from_pretrained(
            _asr_root(),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.float32,
        )
        .to(device)
        .eval()
    )
    return S2STHelper(source, asr_processor, asr_module, device)


def build_seamless_s2st_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    import numpy as np
    from transformers import AutoProcessor, SeamlessM4Tv2Model

    recipe = _recipe(meta.get("model_recipe") or {})
    module = (
        SeamlessM4Tv2Model.from_pretrained(
            _model_root(),
            local_files_only=True,
            torch_dtype=_torch_dtype(recipe.dtype),
        )
        .to(device)
        .eval()
    )
    sample_count = 3 * SAMPLE_RATE
    time = np.arange(sample_count, dtype=np.float32) / SAMPLE_RATE
    envelope = (
        np.sin(np.pi * np.arange(sample_count, dtype=np.float32) / sample_count) ** 2
    )
    waveform = envelope * (
        0.12
        * np.sin(2 * np.pi * (135.0 + 18.0 * np.sin(2 * np.pi * 2.1 * time)) * time)
        + 0.04 * np.sin(2 * np.pi * 270.0 * time)
        + 0.02 * np.sin(2 * np.pi * 405.0 * time)
    )
    processor = AutoProcessor.from_pretrained(_model_root(), local_files_only=True)
    public_tensors = prepare_seamless_s2st_tensors(
        {"waveform": waveform.astype(np.float32), "sample_rate": SAMPLE_RATE},
        S2STHelper(processor, None, None, "cpu"),
        {"_dtype": _torch_dtype(recipe.dtype)},
        device=device,
    )
    return {
        **public_tensors,
        "module": module,
        "gen_kwargs": {
            "tgt_lang": "eng",
            "generate_speech": True,
            "do_sample": False,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "sample_rate": SAMPLE_RATE,
        "phase": "speech_to_speech_generate",
        "model_kind": FAMILY,
        "_dtype": _torch_dtype(recipe.dtype),
    }


def _waveform(output: Any) -> Any:
    import torch

    if hasattr(output, "waveform"):
        waveform = output.waveform
        lengths = getattr(output, "waveform_lengths", None)
    elif type(output) in (tuple, list) and len(output) == 2:
        waveform, lengths = output
    else:
        waveform, lengths = output, None
    if (
        type(waveform) is not torch.Tensor
        or not waveform.dtype.is_floating_point
        or waveform.layout is not torch.strided
        or waveform.dim() != 2
        or waveform.shape[0] != 1
        or not 1 <= waveform.shape[1] <= MAX_WAVEFORM_SAMPLES
        or not bool(torch.isfinite(waveform).all())
        or bool((waveform.abs() > 1).any())
    ):
        raise ValueError("SeamlessM4T output must be finite floating waveform [1,T]")
    if lengths is not None:
        length = int(lengths.reshape(-1)[0].item())
        if not 1 <= length <= waveform.shape[1]:
            raise ValueError("SeamlessM4T waveform length differs")
        waveform = waveform[:, :length]
    return waveform.detach().to(dtype=torch.float32).contiguous()


def seamless_s2st_baseline(case_input: Mapping[str, Any]) -> Any:
    result = case_input["module"].generate(
        input_features=case_input["input_features"],
        attention_mask=case_input["attention_mask"],
        **dict(case_input["gen_kwargs"]),
    )
    return _waveform(result)


def make_seamless_s2st_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return seamless_s2st_baseline


def load_seamless_s2st_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "fleurs_de_en_alignment":
        raise ValueError("A3 requires the frozen FLEURS de-en asset")
    root = asset_paths.dataset_cache() / asset["dataset_key"]
    public, state = prepare_speech_panel(
        root,
        input_binding=asset["input"],
        reference_binding=asset["reference"],
        max_examples=max_examples,
    )
    return {
        TASK: [
            {
                "sample_id": item.sample_id,
                "waveform": item.waveform,
                "sample_rate": item.sample_rate,
                "source_language": item.source_language,
                "target_language": item.target_language,
                "reference": reference,
            }
            for item, reference in zip(public, state.references, strict=True)
        ]
    }


def prepare_seamless_s2st_tensors(
    example: Mapping[str, Any],
    helper: S2STHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    import torch

    encoded = helper.source_processor(
        audio=example["waveform"],
        sampling_rate=int(example["sample_rate"]),
        return_tensors="pt",
    )
    if set(encoded) != set(INPUT_KEYS):
        raise ValueError(
            "SeamlessM4T processor must return features and attention mask"
        )
    features, mask = encoded["input_features"], encoded["attention_mask"]
    if (
        type(features) is not torch.Tensor
        or features.dtype is not torch.float32
        or features.dim() != 3
        or features.shape[0] != 1
        or features.shape[2] != 160
        or not 1 <= features.shape[1] <= 20000
        or not bool(torch.isfinite(features).all())
    ):
        raise ValueError("SeamlessM4T processor feature ABI differs")
    if (
        type(mask) is not torch.Tensor
        or mask.dtype not in {torch.int32, torch.int64}
        or tuple(mask.shape) != tuple(features.shape[:2])
        or bool(((mask != 0) & (mask != 1)).any())
    ):
        raise ValueError("SeamlessM4T processor attention mask differs")
    return {
        "input_features": features.to(
            device=device, dtype=case_input["_dtype"]
        ).contiguous(),
        "attention_mask": mask.to(device=device).contiguous(),
    }


def _transcribe(
    helper: S2STHelper,
    waveforms: Sequence[Sequence[float]],
    sample_rates: Sequence[int],
) -> list[str]:
    import torch

    if len(waveforms) != len(sample_rates):
        raise ValueError("trusted Whisper input cardinality differs")
    texts: list[str] = []
    for start in range(0, len(waveforms), ASR_BATCH_SIZE):
        batch_waveforms = list(waveforms[start : start + ASR_BATCH_SIZE])
        batch_rates = list(sample_rates[start : start + ASR_BATCH_SIZE])
        if not batch_waveforms or any(rate != SAMPLE_RATE for rate in batch_rates):
            raise ValueError("trusted Whisper sample rate differs")
        encoded = helper.asr_processor.feature_extractor(
            batch_waveforms, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        )
        features = encoded["input_features"]
        if type(features) is not torch.Tensor or tuple(features.shape) != (
            len(batch_waveforms),
            128,
            3000,
        ):
            raise ValueError("trusted Whisper processor feature ABI differs")
        ids = helper.asr_module.generate(
            input_features=features.to(helper.asr_device),
            do_sample=False,
            num_beams=1,
            max_new_tokens=ASR_MAX_NEW_TOKENS,
            forced_decoder_ids=ASR_FORCED_DECODER_IDS,
        )
        batch_texts = helper.asr_processor.batch_decode(ids, skip_special_tokens=True)
        if (
            type(batch_texts) not in (list, tuple)
            or len(batch_texts) != len(batch_waveforms)
            or any(type(text) is not str for text in batch_texts)
        ):
            raise ValueError("trusted Whisper transcription differs")
        texts.extend(batch_texts)
    return texts


def _score(
    examples: Sequence[Mapping[str, Any]], waveforms: Sequence[Any], helper: S2STHelper
) -> dict[str, Any]:
    public = tuple(
        PublicSpeechInput(
            str(row["sample_id"]),
            row["waveform"],
            int(row["sample_rate"]),
            str(row["source_language"]),
            str(row["target_language"]),
        )
        for row in examples
    )
    state = TrustedSpeechReferences(
        tuple(item.sample_id for item in public),
        tuple(str(row["reference"]) for row in examples),
    )
    by_id = {
        item.sample_id: waveform
        for item, waveform in zip(public, waveforms, strict=True)
    }
    carrier = run_speech_generation(
        public,
        lambda item: (
            SAMPLE_RATE,
            by_id[item.sample_id].detach().cpu().reshape(-1).tolist(),
        ),
    )
    return trusted_asr_bleu(
        state, carrier, lambda waveforms, rates: _transcribe(helper, waveforms, rates)
    )


def eval_seamless_s2st_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: S2STHelper,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError("A3 accepts only non-empty frozen FLEURS de-en")
    waveforms = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(
            prepare_seamless_s2st_tensors(example, helper, case_input, device=device)
        )
        waveforms.append(_waveform(forward_fn(ci)))
    result = _score(by_task[TASK], waveforms, helper)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_seamless_s2st_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: S2STHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    waveforms = []
    for example in examples:
        tensors = prepare_seamless_s2st_tensors(
            example, helper, case_input, device=device
        )
        output = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[{"expected_batch": 1, "max_samples": MAX_WAVEFORM_SAMPLES}],
        )
        waveforms.append(_waveform(output))
    result = _score(examples, waveforms, helper)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_seamless_s2st_timing(
    *,
    scored_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    helper: S2STHelper,
    case_input: Mapping[str, Any],
    params: Mapping[str, Any],
    ref_dtype: Any,
    baseline_fn: Any,
    device: str,
    timed_input_seed: int | None = None,
    n_prompts: int | None = None,
) -> tuple[Any, Any, str]:
    del params, ref_dtype, baseline_fn, n_prompts
    examples = scored_by_task.get(TASK) or []
    if not examples:
        raise ValueError("A3 timing requires FLEURS input")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int) -> dict[str, Any]:
        ci = dict(case_input)
        ci.update(
            prepare_seamless_s2st_tensors(
                examples[(offset + int(index)) % len(examples)],
                helper,
                case_input,
                device=device,
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "speech_to_speech_generate"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "S2STHelper",
    "build_seamless_s2st_case_input",
    "load_seamless_s2st_helper",
    "load_seamless_s2st_examples",
    "seamless_s2st_baseline",
    "make_seamless_s2st_baseline_fn",
    "prepare_seamless_s2st_tensors",
    "eval_seamless_s2st_accuracy",
    "isolated_seamless_s2st_accuracy",
    "prepare_seamless_s2st_timing",
]
