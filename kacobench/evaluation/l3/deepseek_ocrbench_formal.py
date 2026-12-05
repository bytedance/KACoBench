# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified DeepSeek-VL OCRBench loader, tensor carrier, and trusted scorer."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_ocrbench import (
    TrustedOCRReferences,
    deepseek_vl_conversation,
    official_match,
    prepare_ocrbench,
    trusted_score,
)
from kacobench.evaluation.l3.generation_timing import TimedTextQualityVerifier
from kacobench.evaluation.l3.frozen_io import (
    as_model_recipe as _recipe,
    find_local_snapshot,
)


FAMILY = "frozen_multimodal_generate"
TASK = "OCRBench_v1"
MODEL_ID = "deepseek-ai/deepseek-vl-1.3b-base"
MODEL_REVISION = "3729510359afff41411fc11fa4f487fd5b5a610c"
SOURCE_REVISION = "681bffb4519856ad27cc17531aacde31ddf6f1a7"
IMAGE_SIZE = 384
IMAGE_TOKENS = 576
MAX_NEW_TOKENS = 128
INPUT_KEYS = (
    "input_ids",
    "pixel_values",
    "attention_mask",
    "images_seq_mask",
    "images_emb_mask",
)
SELF_CHECK_FIXTURE_DIR = "deepseek_vl_selfcheck"
SELF_CHECK_ROWS = (0, 4, 8, 12, 16, 20)


def _source_root() -> Path:
    candidates: list[Path] = []
    source_cache = asset_paths.source_cache()
    candidates.append(source_cache / f"DeepSeek-VL-{SOURCE_REVISION}")
    for path in candidates:
        if (path / "deepseek_vl/models/processing_vlm.py").is_file():
            try:
                import subprocess

                revision = subprocess.run(
                    ["git", "-C", str(path), "rev-parse", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            except Exception as exc:
                # Preflight exports may deliberately omit .git while retaining
                # the exact revision in the immutable snapshot directory name.
                # Accept only the full (not abbreviated) pinned revision here;
                # the official modules are still imported and exercised by the
                # real model load below.
                if path.name != f"DeepSeek-VL-{SOURCE_REVISION}":
                    raise RuntimeError(
                        "DeepSeek-VL official source revision cannot be verified"
                    ) from exc
                return path
            if revision != SOURCE_REVISION:
                raise RuntimeError("DeepSeek-VL official source revision differs")
            return path
    raise RuntimeError(
        "prepare sources/DeepSeek-VL-<revision> at official DeepSeek-VL commit "
        + SOURCE_REVISION
    )


def _validate_checkpoint_config(config: Mapping[str, Any]) -> None:
    if config.get("model_type") != "multi_modality":
        raise RuntimeError("DeepSeek-VL checkpoint architecture differs")


def _checkpoint_root() -> Path:
    return find_local_snapshot(
        MODEL_ID,
        MODEL_REVISION,
        required=(
            "config.json",
            "model.safetensors",
            "processor_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
        validate_config=_validate_checkpoint_config,
        missing="exact DeepSeek-VL checkpoint snapshot is not mounted",
    )


def _official_models() -> tuple[Any, Any]:
    source = str(_source_root())
    if source not in sys.path:
        sys.path.insert(0, source)
    # The official attrdict dependency predates Python's collections ABC move.
    import collections
    import collections.abc

    for name in ("Mapping", "MutableMapping", "Sequence"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    return MultiModalityCausalLM, VLChatProcessor


def load_deepseek_ocrbench_helper(
    recipe: ModelRecipe | Mapping[str, Any], *, allow_download: bool = True
) -> Any:
    del recipe, allow_download
    try:
        _, processor_cls = _official_models()
        return processor_cls.from_pretrained(_checkpoint_root(), local_files_only=True)
    except (ImportError, TypeError, ValueError):
        # Transformers 5 cannot import the checkpoint's 4.38-only model config,
        # but the official processor remains usable. Load only its two source
        # modules under a temporary package and restore sys.modules afterwards;
        # the model builder still requires the pinned 4.38 runtime.
        source = _source_root()
        source_text = str(source)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
        import deepseek_vl  # noqa: F401

        prefix = "deepseek_vl.models"
        # The failed full-model import may have left partial modules; do not
        # restore those poisoned entries after the processor-only load.
        for key in list(sys.modules):
            if key == prefix or key.startswith(prefix + "."):
                sys.modules.pop(key, None)
        package = types.ModuleType(prefix)
        package.__path__ = [str(source / "deepseek_vl/models")]
        sys.modules[prefix] = package
        try:
            from deepseek_vl.models.processing_vlm import VLChatProcessor

            return VLChatProcessor.from_pretrained(
                _checkpoint_root(), local_files_only=True
            )
        finally:
            for key in list(sys.modules):
                if key == prefix or key.startswith(prefix + "."):
                    sys.modules.pop(key, None)


def load_deepseek_ocrbench_self_check_examples(
    root: str | Path,
) -> list[dict[str, Any]]:
    """Load one public generated example from each OCR fixture family."""

    from PIL import Image

    fixture = Path(root) / SELF_CHECK_FIXTURE_DIR
    rows = [
        json.loads(line)
        for line in (fixture / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    references = [
        json.loads(line)
        for line in (fixture / "references.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(rows) != 24 or len(references) != len(rows):
        raise ValueError(
            "DeepSeek-VL public self-check fixture must contain 24 aligned rows"
        )
    gold = {row["sample_id"]: row for row in references}
    if len(gold) != len(references):
        raise ValueError("DeepSeek-VL public self-check reference ids are not unique")
    examples = []
    for index in SELF_CHECK_ROWS:
        row = rows[index]
        reference = gold.get(row.get("sample_id"))
        if reference is None:
            raise ValueError("DeepSeek-VL public self-check fixture ids are misaligned")
        with Image.open(fixture / row["image_path"]) as image:
            rgb = image.convert("RGB")
        examples.append(
            {
                "sample_id": row["sample_id"],
                "image": rgb,
                "question": row["question"],
                "answer": reference["answer"],
            }
        )
    return examples


def score_deepseek_ocrbench_public_self_check(
    examples: Sequence[Mapping[str, Any]],
    texts: Sequence[str],
) -> float:
    """Score public synthetic answers with the formal OCRBench matching rule."""

    if not examples or len(examples) != len(texts):
        raise ValueError("DeepSeek-VL public OCR output cardinality differs")

    # Generated examples are not HME100k handwritten formula samples, so use
    # OCRBench's ordinary text-answer rule, including for numeric answers.
    correct = sum(
        official_match(
            [str(example["answer"])], str(text), dataset="synthetic_public_ocr"
        )
        for example, text in zip(examples, texts, strict=True)
    )
    return correct / len(examples)


class DeepSeekVLPublicSelfCheckVerifier(TimedTextQualityVerifier):
    """Evaluate timed outputs against the six-family public synthetic OCR fixture."""

    def __init__(
        self,
        *,
        examples: Sequence[Mapping[str, Any]],
        helper: Any,
        max_relative_drop: float,
    ) -> None:
        super().__init__(
            examples=examples,
            timed_input_seed=0,
            max_relative_drop=max_relative_drop,
            higher_is_better=True,  # OCRBench score
            decode=lambda output: _decode(helper, output),
            score=score_deepseek_ocrbench_public_self_check,
            method="public synthetic OCR quality using official OCRBench matching",
        )


def build_deepseek_ocrbench_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del allow_download
    from PIL import Image, ImageDraw
    from transformers import AutoModelForCausalLM

    recipe = _recipe(meta.get("model_recipe") or {})
    _official_models()  # registers the official config/model classes before AutoModel loading
    module = (
        AutoModelForCausalLM.from_pretrained(
            _checkpoint_root(),
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=_torch_dtype(recipe.dtype),
        )
        .to(device)
        .eval()
    )
    fixture = Path(root) / SELF_CHECK_FIXTURE_DIR
    if fixture.is_dir():
        public_example = load_deepseek_ocrbench_self_check_examples(root)[0]
    else:
        image = Image.new("RGB", (512, 256), "white")
        ImageDraw.Draw(image).text((40, 100), "KACO 2026", fill="black")
        public_example = {
            "sample_id": "synthetic-self-check",
            "image": image,
            "question": "Read the text in this image.",
        }
    helper = load_deepseek_ocrbench_helper(recipe, allow_download=False)
    public_tensors = prepare_deepseek_ocrbench_tensors(
        public_example,
        helper,
        {"_dtype": _torch_dtype(recipe.dtype)},
        device=device,
    )
    return {
        **public_tensors,
        "module": module,
        "gen_kwargs": {
            "do_sample": False,
            "use_cache": True,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "pad_token_id": 100001,
        "bos_token_id": 100000,
        "eos_token_id": 100001,
        "phase": "multimodal_generate",
        "model_kind": FAMILY,
        "_dtype": _torch_dtype(recipe.dtype),
    }


def prepare_deepseek_ocrbench_self_check_inputs(
    meta: Mapping[str, Any],
    root: str | Path,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> list[dict[str, Any]]:
    """Process the six public fixture geometries with the official processor."""

    helper = load_deepseek_ocrbench_helper(
        _recipe(meta.get("model_recipe") or {}), allow_download=False
    )
    inputs = []
    for example in load_deepseek_ocrbench_self_check_examples(root):
        current = dict(case_input)
        current.update(
            prepare_deepseek_ocrbench_tensors(
                example, helper, case_input, device=device
            )
        )
        inputs.append(current)
    return inputs


def deepseek_ocrbench_baseline(case_input: Mapping[str, Any]) -> Any:
    module = case_input["module"]
    prepared = {key: case_input[key] for key in INPUT_KEYS}
    inputs_embeds = module.prepare_inputs_embeds(**prepared)
    return module.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=case_input["attention_mask"],
        pad_token_id=int(case_input["pad_token_id"]),
        bos_token_id=int(case_input["bos_token_id"]),
        eos_token_id=int(case_input["eos_token_id"]),
        **dict(case_input["gen_kwargs"]),
    )


def make_deepseek_ocrbench_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return deepseek_ocrbench_baseline


def load_deepseek_ocrbench_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "ocrbench_v1_full_1000":
        raise ValueError("OCRBench frozen dataset key differs")
    data_root = asset_paths.dataset_cache() / asset["dataset_key"]
    public, state = prepare_ocrbench(
        data_root,
        input_binding=asset["input"],
        reference_binding=asset["reference"],
        max_examples=max_examples,
    )
    rows = [
        {
            "sample_id": item.sample_id,
            "image": item.image,
            "question": item.question,
            "answers": answers,
            "dataset": dataset,
            "question_type": question_type,
        }
        for item, answers, dataset, question_type in zip(
            public, state.answers, state.datasets, state.question_types, strict=True
        )
    ]
    return {TASK: rows}


def prepare_deepseek_ocrbench_tensors(
    example: Mapping[str, Any],
    helper: Any,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    import torch
    from kacobench.evaluation.l3.frozen_ocrbench import PublicOCRInput

    item = PublicOCRInput(example["sample_id"], example["image"], example["question"])
    prepared = helper(
        conversations=list(deepseek_vl_conversation(item)),
        images=[item.image],
        force_batchify=True,
    )
    tensors = {key: prepared[key] for key in INPUT_KEYS}
    expected = {
        "input_ids": torch.int64,
        "pixel_values": torch.float32,
        "attention_mask": torch.int64,
        "images_seq_mask": torch.bool,
        "images_emb_mask": torch.bool,
    }
    for key, dtype in expected.items():
        if type(tensors[key]) is not torch.Tensor or tensors[key].dtype is not dtype:
            raise ValueError(f"DeepSeek-VL processor {key} dtype differs")
    ids = tensors["input_ids"]
    if ids.dim() != 2 or ids.shape[0] != 1 or not 1 <= ids.shape[1] <= 4096:
        raise ValueError("DeepSeek-VL processor token geometry differs")
    if tuple(tensors["pixel_values"].shape) != (1, 1, 3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("DeepSeek-VL processor pixel geometry differs")
    if (
        tensors["attention_mask"].shape != ids.shape
        or tensors["images_seq_mask"].shape != ids.shape
    ):
        raise ValueError("DeepSeek-VL processor sequence masks differ")
    if tuple(tensors["images_emb_mask"].shape) != (1, 1, IMAGE_TOKENS):
        raise ValueError("DeepSeek-VL processor image embedding mask differs")
    out = {}
    for key, value in tensors.items():
        dtype = case_input.get("_dtype") if key == "pixel_values" else value.dtype
        out[key] = value.to(device=device, dtype=dtype).contiguous()
    return out


def _decode(helper: Any, ids: Any) -> str:
    import torch

    if (
        type(ids) is not torch.Tensor
        or ids.dtype is not torch.int64
        or ids.dim() != 2
        or ids.shape[0] != 1
        or not 1 <= ids.shape[1] <= MAX_NEW_TOKENS
        or bool((ids < 0).any())
        or bool((ids >= len(helper.tokenizer)).any())
    ):
        raise ValueError("DeepSeek-VL generated-id carrier differs")
    return helper.tokenizer.batch_decode(ids, skip_special_tokens=True)[0]


def _trusted_result(
    examples: Sequence[Mapping[str, Any]], texts: Sequence[str]
) -> dict[str, Any]:
    state = TrustedOCRReferences(
        tuple(str(row["sample_id"]) for row in examples),
        tuple(tuple(row["answers"]) for row in examples),
        tuple(str(row["dataset"]) for row in examples),
        tuple(str(row["question_type"]) for row in examples),
    )
    payload = json.dumps(
        [
            {"sample_id": row["sample_id"], "text": text}
            for row, text in zip(examples, texts, strict=True)
        ],
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return trusted_score(state, payload)


def eval_deepseek_ocrbench_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError("DeepSeek-VL accepts only non-empty frozen OCRBench")
    texts = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(
            prepare_deepseek_ocrbench_tensors(
                example, helper, case_input, device=device
            )
        )
        texts.append(_decode(helper, forward_fn(ci)))
    result = _trusted_result(by_task[TASK], texts)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_deepseek_ocrbench_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: Any,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    texts = []
    for example in examples:
        tensors = prepare_deepseek_ocrbench_tensors(
            example, helper, case_input, device=device
        )
        ids = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[{"expected_batch": 1, "max_tokens": MAX_NEW_TOKENS}],
        )
        texts.append(_decode(helper, ids))
    result = _trusted_result(examples, texts)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_deepseek_ocrbench_timing(
    *,
    scored_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    helper: Any,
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
        raise ValueError("DeepSeek-VL timing requires OCRBench input")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int) -> dict[str, Any]:
        example = examples[(offset + int(index)) % len(examples)]
        ci = dict(case_input)
        ci.update(
            prepare_deepseek_ocrbench_tensors(
                example, helper, case_input, device=device
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "multimodal_generate"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "build_deepseek_ocrbench_case_input",
    "load_deepseek_ocrbench_helper",
    "load_deepseek_ocrbench_examples",
    "load_deepseek_ocrbench_self_check_examples",
    "deepseek_ocrbench_baseline",
    "make_deepseek_ocrbench_baseline_fn",
    "prepare_deepseek_ocrbench_tensors",
    "eval_deepseek_ocrbench_accuracy",
    "prepare_deepseek_ocrbench_self_check_inputs",
    "isolated_deepseek_ocrbench_accuracy",
    "prepare_deepseek_ocrbench_timing",
    "DeepSeekVLPublicSelfCheckVerifier",
    "score_deepseek_ocrbench_public_self_check",
]
