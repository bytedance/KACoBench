# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified Kosmos-2/COCO caption route with generated-id carrier and trusted CIDEr."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_captioning import (
    PublicCaptionInput,
    TrustedCaptions,
    prepare_coco_captioning,
    run_captioning,
    trusted_cider,
)
from kacobench.evaluation.l3.frozen_io import (
    as_model_recipe as _recipe,
    find_local_snapshot,
)


FAMILY = "frozen_multimodal_caption"
TASK = "coco_captioning"
MODEL_ID = "microsoft/kosmos-2-patch14-224"
MODEL_REVISION = "e91cfbcb4ce051b6a55bfb5f96165a3bbf5eb82c"
PROMPT = "<grounding>An image of"
IMAGE_SIZE = 224
VOCAB_SIZE = 65037
MAX_NEW_TOKENS = 64
INPUT_KEYS = (
    "pixel_values",
    "input_ids",
    "attention_mask",
    "image_embeds_position_mask",
)


def _validate_checkpoint_config(config: Mapping[str, Any]) -> None:
    if config.get("model_type") != "kosmos-2":
        raise RuntimeError("Kosmos-2 checkpoint architecture differs")


def _checkpoint_root() -> Path:
    return find_local_snapshot(
        MODEL_ID,
        MODEL_REVISION,
        required=(
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
        ),
        validate_config=_validate_checkpoint_config,
        missing=f"exact local snapshot missing for {MODEL_ID}@{MODEL_REVISION}",
    )


def load_kosmos2_caption_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
) -> Any:
    del recipe, allow_download
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(_checkpoint_root(), local_files_only=True)


def build_kosmos2_caption_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    from PIL import Image
    from transformers import Kosmos2ForConditionalGeneration

    recipe = _recipe(meta.get("model_recipe") or {})
    module = (
        Kosmos2ForConditionalGeneration.from_pretrained(
            _checkpoint_root(),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=_torch_dtype(recipe.dtype),
        )
        .to(device=device, dtype=_torch_dtype(recipe.dtype))
        .eval()
    )
    processor = load_kosmos2_caption_helper(recipe, allow_download=False)
    encoded = processor(
        text=PROMPT,
        images=Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)),
        return_tensors="pt",
    )
    public_tensors = prepare_kosmos2_caption_tensors(
        {"model_input": encoded},
        processor,
        {"_dtype": _torch_dtype(recipe.dtype)},
        device=device,
    )
    return {
        **public_tensors,
        "module": module,
        "gen_kwargs": {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": MAX_NEW_TOKENS,
            "use_cache": True,
        },
        "phase": "multimodal_generate",
        "model_kind": FAMILY,
        "_dtype": _torch_dtype(recipe.dtype),
    }


def kosmos2_caption_baseline(case_input: Mapping[str, Any]) -> Any:
    return case_input["module"].generate(
        pixel_values=case_input["pixel_values"],
        input_ids=case_input["input_ids"],
        attention_mask=case_input["attention_mask"],
        image_embeds=None,
        image_embeds_position_mask=case_input["image_embeds_position_mask"],
        **dict(case_input["gen_kwargs"]),
    )


def make_kosmos2_caption_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return kosmos2_caption_baseline


def load_kosmos2_caption_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "coco_caption_panels":
        raise ValueError("M1-2 frozen COCO caption asset differs")
    data_root = asset_paths.dataset_cache()
    helper = load_kosmos2_caption_helper(
        meta.get("model_recipe") or {}, allow_download=False
    )
    public, state = prepare_coco_captioning(
        data_root / asset["dataset_key"],
        data_root / asset["image_root"],
        input_binding=asset["input"],
        reference_binding=asset["reference"],
        process=lambda image, text: helper(
            text=text, images=image, return_tensors="pt"
        ),
        prompt=PROMPT,
        max_examples=max_examples,
    )
    return {
        TASK: [
            {
                "sample_id": item.sample_id,
                "model_input": item.model_input,
                "captions": captions,
            }
            for item, captions in zip(public, state.captions, strict=True)
        ]
    }


def prepare_kosmos2_caption_tensors(
    example: Mapping[str, Any],
    helper: Any,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    import torch

    if "model_input" in example:
        encoded = example["model_input"]
    else:
        from PIL import Image

        with Image.open(example["image_path"]) as image:
            encoded = helper(
                text=PROMPT, images=image.convert("RGB"), return_tensors="pt"
            )
    if not isinstance(encoded, Mapping) or set(encoded) != set(INPUT_KEYS):
        raise ValueError("Kosmos-2 processor output keys differ")
    pixels, ids, attention, image_mask = (encoded[key] for key in INPUT_KEYS)
    if (
        type(pixels) is not torch.Tensor
        or pixels.dtype is not torch.float32
        or tuple(pixels.shape) != (1, 3, IMAGE_SIZE, IMAGE_SIZE)
        or not bool(torch.isfinite(pixels).all())
    ):
        raise ValueError("Kosmos-2 pixel ABI differs")
    if (
        type(ids) is not torch.Tensor
        or ids.dtype is not torch.int64
        or ids.dim() != 2
        or ids.shape[0] != 1
        or not 1 <= ids.shape[1] <= 4096
        or bool((ids < 0).any())
        or bool((ids >= VOCAB_SIZE).any())
    ):
        raise ValueError("Kosmos-2 token ABI differs")
    if (
        type(attention) is not torch.Tensor
        or attention.dtype is not torch.int64
        or attention.shape != ids.shape
        or bool(((attention != 0) & (attention != 1)).any())
        or type(image_mask) is not torch.Tensor
        or image_mask.dtype is not torch.int64
        or image_mask.shape != ids.shape
        or bool(((image_mask != 0) & (image_mask != 1)).any())
    ):
        raise ValueError("Kosmos-2 processor mask ABI differs")
    return {
        "pixel_values": pixels.to(
            device=device, dtype=case_input["_dtype"]
        ).contiguous(),
        "input_ids": ids.to(device=device).contiguous(),
        "attention_mask": attention.to(device=device).contiguous(),
        "image_embeds_position_mask": image_mask.to(device=device).contiguous(),
    }


def _decode_caption(helper: Any, output: Any, input_ids: Any) -> str:
    import torch

    if (
        type(output) is not torch.Tensor
        or output.dtype is not torch.int64
        or output.layout is not torch.strided
        or output.dim() != 2
        or output.shape[0] != 1
        or not output.is_contiguous()
        or output.shape[1] < input_ids.shape[1]
        or output.shape[1] > input_ids.shape[1] + MAX_NEW_TOKENS
        or bool((output < 0).any())
        or bool((output >= VOCAB_SIZE).any())
        or not torch.equal(output[:, : input_ids.shape[1]].cpu(), input_ids.cpu())
    ):
        raise ValueError("Kosmos-2 generated-id carrier differs")
    decoded = helper.batch_decode(output.detach().cpu(), skip_special_tokens=True)
    if (
        type(decoded) not in (list, tuple)
        or len(decoded) != 1
        or type(decoded[0]) is not str
    ):
        raise ValueError("Kosmos-2 tokenizer decode differs")
    processed = helper.post_process_generation(decoded[0])
    if type(processed) not in (list, tuple) or len(processed) != 2:
        raise ValueError("Kosmos-2 official postprocessor output differs")
    caption = processed[0]
    if (
        type(caption) is not str
        or not caption
        or len(caption.encode("utf-8")) > 1_000_000
    ):
        raise ValueError("Kosmos-2 official caption output differs")
    return caption


def _score(
    examples: Sequence[Mapping[str, Any]], captions: Sequence[str]
) -> dict[str, Any]:
    public = tuple(
        PublicCaptionInput(str(row["sample_id"]), row.get("model_input"))
        for row in examples
    )
    state = TrustedCaptions(
        tuple(item.sample_id for item in public),
        tuple(tuple(row["captions"]) for row in examples),
    )
    outputs = iter(captions)
    carrier = run_captioning(public, lambda model_input, recipe: next(outputs), {})
    return trusted_cider(state, carrier)


def eval_kosmos2_caption_accuracy(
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
        raise ValueError("M1-2 accepts only non-empty frozen COCO captioning")
    captions = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        tensors = prepare_kosmos2_caption_tensors(
            example, helper, case_input, device=device
        )
        ci.update(tensors)
        caption = _decode_caption(helper, forward_fn(ci), tensors["input_ids"])
        captions.append(caption)
    result = _score(by_task[TASK], captions)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_kosmos2_caption_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: Any,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    captions = []
    for example in examples:
        tensors = prepare_kosmos2_caption_tensors(
            example, helper, case_input, device=device
        )
        output = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[{"expected_batch": 1, "max_tokens": 4096 + MAX_NEW_TOKENS}],
        )
        caption = _decode_caption(helper, output, tensors["input_ids"])
        captions.append(caption)
    result = _score(examples, captions)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_kosmos2_caption_timing(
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
        raise ValueError("M1-2 timing requires frozen caption input")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int) -> dict[str, Any]:
        example = examples[(offset + int(index)) % len(examples)]
        ci = dict(case_input)
        tensors = prepare_kosmos2_caption_tensors(
            example,
            helper,
            case_input,
            device=device,
        )
        ci.update(tensors)
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "multimodal_generate"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "build_kosmos2_caption_case_input",
    "load_kosmos2_caption_helper",
    "load_kosmos2_caption_examples",
    "kosmos2_caption_baseline",
    "make_kosmos2_caption_baseline_fn",
    "prepare_kosmos2_caption_tensors",
    "eval_kosmos2_caption_accuracy",
    "isolated_kosmos2_caption_accuracy",
    "prepare_kosmos2_caption_timing",
]
