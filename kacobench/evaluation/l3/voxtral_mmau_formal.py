# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified Voxtral/MMAU loader, audio tensor transport, and trusted scorer."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_audio_mc import (
    TrustedAudioMC,
    fixed_prompt,
    prepare_audio_mc,
    trusted_accuracy,
)
from kacobench.evaluation.l3.frozen_io import (
    as_model_recipe as _recipe,
    find_local_snapshot,
)


FAMILY = "frozen_audio_mc_generate"
TASK = "MMAU_test_mini"
MODEL_ID = "mistralai/Voxtral-Mini-3B-2507"
MODEL_REVISION = "3060fe34b35ba5d44202ce9ff3c097642914f8f3"
TRANSFORMERS_VERSION = "5.12.1"
MISTRAL_COMMON_VERSION = "1.10.0"
SOXR_VERSION = "0.5.0.post1"
MAX_NEW_TOKENS = 32
VOCAB_SIZE = 131072
INPUT_KEYS = ("input_ids", "attention_mask", "input_features")


def _validate_checkpoint_config(config: Mapping[str, Any]) -> None:
    if (
        config.get("model_type") != "voxtral"
        or config.get("audio_token_id") != 24
        or (config.get("text_config") or {}).get("vocab_size") != VOCAB_SIZE
    ):
        raise RuntimeError("Voxtral checkpoint architecture/config differs")


def _checkpoint_root() -> Path:
    return find_local_snapshot(
        MODEL_ID,
        MODEL_REVISION,
        required=(
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "preprocessor_config.json",
            "tekken.json",
        ),
        validate_config=_validate_checkpoint_config,
        missing="exact Voxtral checkpoint snapshot is not mounted",
    )


def _exact_processor() -> Any:
    """Load the source-pinned official Tekken processor, never a converted fast tokenizer."""

    import importlib.metadata
    import transformers
    from transformers import AutoProcessor

    versions = {
        "transformers": transformers.__version__,
        "mistral-common": importlib.metadata.version("mistral-common"),
        "soxr": importlib.metadata.version("soxr"),
    }
    expected = {
        "transformers": TRANSFORMERS_VERSION,
        "mistral-common": MISTRAL_COMMON_VERSION,
        "soxr": SOXR_VERSION,
    }
    if versions != expected:
        raise RuntimeError(
            f"Voxtral processor runtime differs: {versions!r} != {expected!r}"
        )
    processor = AutoProcessor.from_pretrained(_checkpoint_root(), local_files_only=True)
    if (
        type(processor).__name__ != "VoxtralProcessor"
        or type(processor.tokenizer).__name__ != "MistralCommonBackend"
    ):
        raise RuntimeError(
            "Voxtral processor did not use the official mistral-common Tekken tokenizer"
        )
    return processor


def _processor_conversation(
    waveform: Any, sample_rate: int, prompt: str
) -> list[dict[str, Any]]:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, waveform, int(sample_rate), format="WAV", subtype="PCM_16")
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio",
                    "base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]


def _prepare_exact(
    processor: Any, waveform: Any, sample_rate: int, prompt: str
) -> dict[str, Any]:
    return dict(
        processor.apply_chat_template(
            _processor_conversation(waveform, sample_rate, prompt),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    )


@dataclass
class VoxtralProcessorHelper:
    processor: Any
    _prepared: dict[str, dict[str, Any]] = field(default_factory=dict)
    _decoded: dict[tuple[int, ...], str] = field(default_factory=dict)

    def prepare(self, waveform: Any, sample_rate: int, prompt: str) -> dict[str, Any]:
        import numpy as np

        audio = np.asarray(waveform, dtype=np.float32)
        key = hashlib.sha256(
            audio.tobytes() + str(sample_rate).encode() + prompt.encode("utf-8")
        ).hexdigest()
        if key not in self._prepared:
            prepared = _prepare_exact(self.processor, audio, int(sample_rate), prompt)
            self._prepared[key] = _validated_processor_tensors(prepared)
        return {name: value.clone() for name, value in self._prepared[key].items()}

    def decode(self, ids: Any) -> str:
        values = tuple(
            int(value) for value in ids.detach().to("cpu").reshape(-1).tolist()
        )
        if values not in self._decoded:
            text = self.processor.batch_decode(
                [list(values)], skip_special_tokens=True
            )[0]
            if type(text) is not str or len(text.encode("utf-8")) > 4096:
                raise ValueError("Voxtral decoded text carrier differs")
            self._decoded[values] = text
        return self._decoded[values]


def _validated_processor_tensors(value: Any) -> dict[str, Any]:
    import torch

    if type(value) is not dict or set(value) != set(INPUT_KEYS):
        raise ValueError("Voxtral processor must return exactly three public tensors")
    ids, mask, features = (value[name] for name in INPUT_KEYS)
    if (
        type(ids) is not torch.Tensor
        or ids.dtype is not torch.int64
        or ids.layout is not torch.strided
        or ids.dim() != 2
        or ids.shape[0] != 1
        or not 1 <= ids.shape[1] <= 4096
        or not ids.is_contiguous()
        or bool((ids < 0).any())
        or bool((ids >= VOCAB_SIZE).any())
    ):
        raise ValueError("Voxtral processor input_ids differ")
    if (
        type(mask) is not torch.Tensor
        or mask.dtype is not torch.int64
        or mask.shape != ids.shape
        or not mask.is_contiguous()
        or bool(((mask != 0) & (mask != 1)).any())
    ):
        raise ValueError("Voxtral processor attention_mask differs")
    if (
        type(features) is not torch.Tensor
        or features.dtype is not torch.float32
        or features.layout is not torch.strided
        or features.dim() != 3
        or not 1 <= features.shape[0] <= 8
        or tuple(features.shape[1:]) != (128, 3000)
        or not features.is_contiguous()
        or not bool(torch.isfinite(features).all())
    ):
        raise ValueError("Voxtral processor input_features differ")
    return {name: value[name].detach().to("cpu").contiguous() for name in INPUT_KEYS}


def load_voxtral_mmau_helper(
    recipe: ModelRecipe | Mapping[str, Any], *, allow_download: bool = True
) -> VoxtralProcessorHelper:
    del recipe, allow_download
    return VoxtralProcessorHelper(_exact_processor())


def build_voxtral_mmau_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    import numpy as np
    from transformers import VoxtralForConditionalGeneration

    recipe = _recipe(meta.get("model_recipe") or {})
    module = (
        VoxtralForConditionalGeneration.from_pretrained(
            _checkpoint_root(),
            local_files_only=True,
            torch_dtype=_torch_dtype(recipe.dtype),
        )
        .to(device)
        .eval()
    )
    sample_rate = 16_000
    time = np.arange(2 * sample_rate, dtype=np.float32) / sample_rate
    waveform = (
        0.10 * np.sin(2 * np.pi * 220 * time) + 0.05 * np.sin(2 * np.pi * 440 * time)
    ).astype(np.float32)
    helper = load_voxtral_mmau_helper(recipe, allow_download=False)
    public_tensors = prepare_voxtral_mmau_tensors(
        {
            "waveform": waveform,
            "sample_rate": sample_rate,
            "question": "Which description best matches the audio?",
            "choices": ("A steady low tone", "Silence", "Spoken dialogue"),
        },
        helper,
        {"_dtype": _torch_dtype(recipe.dtype)},
        device=device,
    )
    return {
        **public_tensors,
        "module": module,
        "gen_kwargs": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
        "phase": "audio_mc_generate",
        "model_kind": FAMILY,
        "model_config": {"vocab_size": VOCAB_SIZE},
        "_dtype": _torch_dtype(recipe.dtype),
    }


def voxtral_mmau_baseline(case_input: Mapping[str, Any]) -> Any:
    return case_input["module"].generate(
        input_ids=case_input["input_ids"],
        attention_mask=case_input["attention_mask"],
        input_features=case_input["input_features"],
        **dict(case_input["gen_kwargs"]),
    )


def make_voxtral_mmau_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return voxtral_mmau_baseline


def load_voxtral_mmau_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "mmau_v05_15_25_test_mini_full":
        raise ValueError("Voxtral requires the frozen MMAU test-mini asset")
    data_root = asset_paths.dataset_cache() / asset["dataset_key"]
    public, state = prepare_audio_mc(
        data_root,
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
                "question": item.question,
                "choices": item.choices,
                "answer": answer,
                "component": component,
            }
            for item, answer, component in zip(
                public, state.answers, state.tasks, strict=True
            )
        ]
    }


def prepare_voxtral_mmau_tensors(
    example: Mapping[str, Any],
    helper: VoxtralProcessorHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    prompt = fixed_prompt(str(example["question"]), tuple(example["choices"]))
    prepared = helper.prepare(example["waveform"], int(example["sample_rate"]), prompt)
    out = {}
    for name, tensor in prepared.items():
        dtype = case_input.get("_dtype") if name == "input_features" else tensor.dtype
        out[name] = tensor.to(device=device, dtype=dtype).contiguous()
    return out


def _decode_generated(
    helper: VoxtralProcessorHelper,
    output: Any,
    input_ids: Any,
) -> str:
    import torch

    ids = output.sequences if hasattr(output, "sequences") else output
    prompt_len = int(input_ids.shape[1])
    if (
        type(ids) is not torch.Tensor
        or ids.dtype not in {torch.int16, torch.int32, torch.int64, torch.uint8}
        or ids.layout is not torch.strided
        or ids.dim() != 2
        or ids.shape[0] != 1
        or not prompt_len < ids.shape[1] <= prompt_len + MAX_NEW_TOKENS
        or not ids.is_contiguous()
        or bool((ids < 0).any())
        or bool((ids >= VOCAB_SIZE).any())
        or not torch.equal(ids[:, :prompt_len].to(input_ids.device), input_ids)
    ):
        raise ValueError("Voxtral generated-id carrier differs from the current prompt")
    return helper.decode(ids[:, prompt_len:])


def _trusted_result(
    examples: Sequence[Mapping[str, Any]], texts: Sequence[str]
) -> dict[str, Any]:
    state = TrustedAudioMC(
        tuple(str(row["sample_id"]) for row in examples),
        tuple(str(row["answer"]) for row in examples),
        tuple(tuple(row["choices"]) for row in examples),
        tuple(str(row["component"]) for row in examples),
    )
    payload = json.dumps(
        [
            {"sample_id": row["sample_id"], "text": text}
            for row, text in zip(examples, texts, strict=True)
        ],
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return trusted_accuracy(state, payload)


def eval_voxtral_mmau_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: VoxtralProcessorHelper,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError("Voxtral accepts only non-empty frozen MMAU test-mini")
    texts = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(
            prepare_voxtral_mmau_tensors(example, helper, case_input, device=device)
        )
        texts.append(_decode_generated(helper, forward_fn(ci), ci["input_ids"]))
    result = _trusted_result(by_task[TASK], texts)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_voxtral_mmau_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: VoxtralProcessorHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    texts = []
    for example in examples:
        tensors = prepare_voxtral_mmau_tensors(
            example, helper, case_input, device=device
        )
        ids = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[{"expected_batch": 1, "max_tokens": MAX_NEW_TOKENS}],
        )
        texts.append(_decode_generated(helper, ids, tensors["input_ids"]))
    result = _trusted_result(examples, texts)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_voxtral_mmau_timing(
    *,
    scored_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    helper: VoxtralProcessorHelper,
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
        raise ValueError("Voxtral timing requires MMAU input")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int) -> dict[str, Any]:
        example = examples[(offset + int(index)) % len(examples)]
        ci = dict(case_input)
        ci.update(
            prepare_voxtral_mmau_tensors(example, helper, case_input, device=device)
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "audio_mc_generate"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "VoxtralProcessorHelper",
    "build_voxtral_mmau_case_input",
    "load_voxtral_mmau_helper",
    "load_voxtral_mmau_examples",
    "voxtral_mmau_baseline",
    "make_voxtral_mmau_baseline_fn",
    "prepare_voxtral_mmau_tensors",
    "eval_voxtral_mmau_accuracy",
    "isolated_voxtral_mmau_accuracy",
    "prepare_voxtral_mmau_timing",
]
