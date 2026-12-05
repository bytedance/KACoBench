# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified Stable Diffusion v1.4 generation and trusted CLIPScore route."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_t2i import (
    PublicT2IInput,
    TrustedT2IState,
    hidden_latent,
    prepare_t2i_panel,
    run_t2i,
    trusted_clipscore,
)
from kacobench.evaluation.l3.frozen_io import (
    as_model_recipe as _recipe,
    find_local_snapshot,
)

FAMILY = "frozen_diffusion_generate"
TASK = "COCO_caption_text_to_image"
MODEL_ID = "CompVis/stable-diffusion-v1-4"
MODEL_REVISION = "133a221b8aa7292a167afc5127cb63fb5005638b"
SCORER_ID = "openai/clip-vit-large-patch14"
SCORER_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
INPUT_KEYS = ("prompt_utf8", "latents")


def _snapshot(model: str, revision: str) -> Path:
    return find_local_snapshot(
        model,
        revision,
        any_of=("config.json", "model_index.json"),
        missing=f"exact local snapshot is missing for {model}@{revision}",
    )


def _pipeline_root() -> Path:
    return _snapshot(MODEL_ID, MODEL_REVISION)


def _scorer_root() -> Path:
    return _snapshot(SCORER_ID, SCORER_REVISION)


@dataclass(frozen=True)
class CLIPScoreHelper:
    processor: Any
    module: Any
    device: str


def load_stable_diffusion_clipscore_helper(
    recipe: ModelRecipe | Mapping[str, Any], *, allow_download: bool = True
) -> CLIPScoreHelper:
    del recipe, allow_download
    from transformers import AutoProcessor, CLIPModel

    root = _scorer_root()
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    module = CLIPModel.from_pretrained(root, local_files_only=True).eval()
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    return CLIPScoreHelper(processor, module.to(device), device)


def build_stable_diffusion_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    import torch
    from diffusers import StableDiffusionPipeline

    recipe = _recipe(meta.get("model_recipe") or {})
    module = StableDiffusionPipeline.from_pretrained(
        _pipeline_root(),
        local_files_only=True,
        torch_dtype=_torch_dtype(recipe.dtype),
        variant="fp16",
    ).to(device)
    module.set_progress_bar_config(disable=True)
    prompt = "A red bicycle beside a tree on a sunny street"
    return {
        "prompt_utf8": torch.tensor(
            list(prompt.encode("utf-8")), dtype=torch.uint8, device=device
        ),
        "latents": hidden_latent(20260902).to(device).contiguous(),
        "module": module,
        "gen_kwargs": {
            "height": 512,
            "width": 512,
            "num_inference_steps": 50,
            "guidance_scale": 7.5,
        },
        "phase": "pipeline_generate",
        "model_kind": FAMILY,
        "_dtype": _torch_dtype(recipe.dtype),
    }


def _prompt(tensor: Any) -> str:
    import torch

    if (
        type(tensor) is not torch.Tensor
        or tensor.dtype is not torch.uint8
        or tensor.dim() != 1
        or not 1 <= tensor.numel() <= 4096
    ):
        raise ValueError("V5 prompt carrier must be bounded uint8")
    try:
        text = bytes(tensor.detach().cpu().tolist()).decode("utf-8")
    except Exception as exc:
        raise ValueError("V5 prompt carrier is not UTF-8") from exc
    if not text:
        raise ValueError("V5 prompt is empty")
    return text


def stable_diffusion_baseline(case_input: Mapping[str, Any]) -> Any:
    import torch

    # The evaluator freezes/ships the hidden latent in fp32 for deterministic
    # CPU generation.  Diffusers does not cast a caller-supplied latent to the
    # fp16 UNet dtype, so bind it at the model boundary explicitly.
    model_latents = case_input["latents"].to(dtype=case_input["_dtype"])
    result = case_input["module"](
        prompt=_prompt(case_input["prompt_utf8"]),
        latents=model_latents,
        output_type="pt",
        **dict(case_input["gen_kwargs"]),
    )
    images = result.images
    if type(images) is not torch.Tensor or tuple(images.shape) != (1, 3, 512, 512):
        raise ValueError("Stable Diffusion must return [1,3,512,512] tensor images")
    if not bool(torch.isfinite(images).all()):
        raise ValueError("Stable Diffusion image contains NaN/Inf")
    return (
        (images.detach().clamp(0, 1).permute(0, 2, 3, 1) * 255)
        .round()
        .to(torch.uint8)
        .contiguous()
    )


def make_stable_diffusion_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return stable_diffusion_baseline


def load_stable_diffusion_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") not in {
        "coco_caption_panels",
        "coco_t2i_clipscore",
    }:
        raise ValueError("V5 frozen dataset key differs")
    root = asset_paths.dataset_cache() / asset["dataset_key"]
    selected = asset
    public, state = prepare_t2i_panel(
        root,
        input_binding=selected["input"],
        reference_binding=selected["reference"],
        max_examples=max_examples,
    )
    return {
        TASK: [
            {"sample_id": item.sample_id, "prompt": item.prompt, "seed": seed}
            for item, seed in zip(public, state.seeds, strict=True)
        ]
    }


def prepare_stable_diffusion_tensors(
    example: Mapping[str, Any], *, device: str
) -> dict[str, Any]:
    import torch

    raw = str(example["prompt"]).encode("utf-8")
    if not 1 <= len(raw) <= 4096:
        raise ValueError("V5 prompt byte length differs")
    return {
        "prompt_utf8": torch.tensor(list(raw), dtype=torch.uint8, device=device),
        "latents": hidden_latent(int(example["seed"])).to(device).contiguous(),
    }


def _image(tensor: Any) -> Any:
    import torch
    from PIL import Image

    if (
        type(tensor) is not torch.Tensor
        or tensor.dtype is not torch.uint8
        or tuple(tensor.shape) != (1, 512, 512, 3)
    ):
        raise ValueError("V5 image carrier must be uint8 [1,512,512,3]")
    return Image.fromarray(tensor[0].detach().cpu().numpy(), mode="RGB")


def _clipscore(helper: CLIPScoreHelper, image: Any, prompt: str) -> float:
    import torch

    batch = helper.processor(
        text=[prompt], images=[image], return_tensors="pt", padding=True
    )
    batch = {key: value.to(helper.device) for key, value in batch.items()}
    with torch.no_grad():
        image_features = helper.module.get_image_features(
            pixel_values=batch["pixel_values"]
        )
        text_features = helper.module.get_text_features(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
    image_features = torch.nn.functional.normalize(image_features.float(), dim=-1)
    text_features = torch.nn.functional.normalize(text_features.float(), dim=-1)
    return float((image_features * text_features).sum().clamp_min(0).item() * 100.0)


def _score(
    examples: Sequence[Mapping[str, Any]],
    images: Sequence[Any],
    helper: CLIPScoreHelper,
) -> dict[str, Any]:
    public = tuple(
        PublicT2IInput(str(row["sample_id"]), str(row["prompt"])) for row in examples
    )
    state = TrustedT2IState(
        tuple(row.sample_id for row in public),
        tuple(row.prompt for row in public),
        tuple(int(row["seed"]) for row in examples),
    )
    image_map = {
        item.sample_id: image for item, image in zip(public, images, strict=True)
    }
    carrier = run_t2i(public, state, lambda item, latent: image_map[item.sample_id])
    return trusted_clipscore(
        state, carrier, lambda image, prompt: _clipscore(helper, image, prompt)
    )


def eval_stable_diffusion_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: CLIPScoreHelper,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
):
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError("V5 accepts only frozen COCO caption T2I")
    images = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(prepare_stable_diffusion_tensors(example, device=device))
        images.append(_image(forward_fn(ci)))
    result = _score(by_task[TASK], images, helper)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_stable_diffusion_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: CLIPScoreHelper,
    *,
    device: str,
):
    images = [
        _image(
            proxy.run_accuracy(
                family=FAMILY,
                case_input_tensors=prepare_stable_diffusion_tensors(row, device=device),
                rows=None,
            )
        )
        for row in examples
    ]
    result = _score(examples, images, helper)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_stable_diffusion_timing(
    *,
    scored_by_task,
    helper,
    case_input,
    params,
    ref_dtype,
    baseline_fn,
    device,
    timed_input_seed=None,
    n_prompts=None,
):
    del helper, params, ref_dtype, baseline_fn, n_prompts
    examples = scored_by_task.get(TASK) or []
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index):
        ci = dict(case_input)
        ci.update(
            prepare_stable_diffusion_tensors(
                examples[(offset + int(index)) % len(examples)], device=device
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "pipeline_generate"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "CLIPScoreHelper",
    "build_stable_diffusion_case_input",
    "load_stable_diffusion_clipscore_helper",
    "load_stable_diffusion_examples",
    "stable_diffusion_baseline",
    "make_stable_diffusion_baseline_fn",
    "eval_stable_diffusion_accuracy",
    "isolated_stable_diffusion_accuracy",
    "prepare_stable_diffusion_timing",
    "prepare_stable_diffusion_tensors",
]
