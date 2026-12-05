# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""DINOv2/CIFAR-100 and EXAONE-Path/PCAM embedding and trusted kNN routes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence
from functools import lru_cache

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import (
    CHECKPOINT_CACHE_DIR,
    ModelRecipe,
    _torch_dtype,
)
from kacobench.evaluation.l3.frozen_io import (
    as_model_recipe,
    parse_jsonl,
    require_object_rows,
    required_hf_snapshot,
)


FAMILY = "frozen_image_knn"
TASK = "cifar100_knn"
MODEL_ID = "facebook/dinov2-giant"
MODEL_REVISION = "611a9d42f2335e0f921f1e313ad3c1b7178d206d"
EMBEDDING_DIM = 1536
IMAGE_SIZE = 224
PATH_FAMILY = "frozen_pathology_knn"
PATH_TASK = "pcam_tumor_knn"
PATH_MODEL_ID = "LGAI-EXAONE/EXAONE-Path-2.0"
PATH_MODEL_REVISION = "dfa9c5f85e193bdee4429115fd96b55fe5d5ae7a"
PATH_EMBEDDING_DIM = 768
PATH_IMAGE_SIZE = 256


def _recipe(recipe: ModelRecipe | Mapping[str, Any]) -> ModelRecipe:
    value = as_model_recipe(recipe)
    if (value.model, value.revision) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("frozen image kNN requires the exact DINOv2 giant revision")
    return value


def load_frozen_image_knn_helper(
    recipe: ModelRecipe | Mapping[str, Any], *, allow_download: bool = True
) -> Any:
    from transformers import AutoImageProcessor

    checked = _recipe(recipe)
    return AutoImageProcessor.from_pretrained(
        checked.model,
        revision=checked.revision,
        cache_dir=str(CHECKPOINT_CACHE_DIR),
        local_files_only=not allow_download,
        trust_remote_code=checked.trust_remote_code,
    )


def build_frozen_image_knn_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root
    from PIL import Image, ImageDraw
    from transformers import AutoModel

    recipe = _recipe(meta.get("model_recipe") or {})
    module = (
        AutoModel.from_pretrained(
            recipe.model,
            revision=recipe.revision,
            cache_dir=str(CHECKPOINT_CACHE_DIR),
            local_files_only=not allow_download,
            trust_remote_code=recipe.trust_remote_code,
            torch_dtype=_torch_dtype(recipe.dtype),
        )
        .to(device)
        .eval()
    )
    hidden = int(getattr(getattr(module, "config", None), "hidden_size", 0))
    if hidden != EMBEDDING_DIM:
        raise ValueError(f"DINOv2 hidden size {hidden} != frozen {EMBEDDING_DIM}")
    image = Image.new("RGB", (320, 240), (42, 76, 112))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 72, 284, 210), fill=(186, 154, 92))
    draw.ellipse((112, 28, 208, 124), fill=(224, 82, 68))
    processor = load_frozen_image_knn_helper(recipe, allow_download=False)
    encoded = processor(images=image, return_tensors="pt")
    pixels = (
        encoded["pixel_values"]
        if isinstance(encoded, Mapping)
        else encoded.pixel_values
    )
    if tuple(pixels.shape) != (1, 3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("DINOv2 public processor output geometry differs")
    return {
        "pixel_values": pixels.to(
            device=device, dtype=__import__("torch").float32
        ).contiguous(),
        "module": module,
        "embedding_dim": EMBEDDING_DIM,
        "batch_size": 1,
        "model_kind": "dinov2_cls_embedding",
        "_dtype": _torch_dtype(recipe.dtype),
    }


def frozen_image_knn_baseline(case_input: Mapping[str, Any]) -> Any:
    output = case_input["module"](pixel_values=case_input["pixel_values"])
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None or hidden.ndim != 3:
        raise ValueError("DINOv2 forward must return last_hidden_state [B,T,D]")
    return hidden[:, 0, :]


def make_frozen_image_knn_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return frozen_image_knn_baseline


def _read_jsonl(root: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    path = root / str(binding.get("path", ""))
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        int(binding.get("rows", -1)),
        ValueError("frozen image kNN leaf row count/schema differs"),
    )


def load_frozen_image_knn_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "cifar100_knn":
        raise ValueError("frozen image kNN dataset key differs")
    root = asset_paths.dataset_cache() / asset["dataset_key"]
    requested = None if max_examples is None else int(max_examples)
    if requested is not None and requested <= 0:
        raise ValueError("max_examples must be positive")
    final_structure = ((meta.get("eval") or {}).get("final_panel") or {}).get(
        "panel_structure"
    ) or {}
    result: list[dict[str, Any]] = []
    for role, binding in (
        ("bank", asset["reference_bank"]),
        ("test", asset["scoring"]),
    ):
        inputs = _read_jsonl(root, binding["input"])
        references = _read_jsonl(root, binding["reference"])
        labels = [reference.get("fine_label") for reference in references]
        if requested is None and final_structure:
            per_class = int(
                final_structure[
                    "reference_bank_per_class"
                    if role == "bank"
                    else "scoring_per_class"
                ]
            )
            selected: set[int] = set()
            counts = {label: 0 for label in range(100)}
            for index, label in enumerate(labels):
                if type(label) is int and label in counts and counts[label] < per_class:
                    selected.add(index)
                    counts[label] += 1
            if any(count != per_class for count in counts.values()):
                raise ValueError("frozen image kNN final panel lacks a fine class")
        else:
            cap = (
                len(inputs)
                if requested is None
                else (max(20, requested) if role == "bank" else requested)
            )
            selected = set(range(cap))
        for index, (public, reference) in enumerate(
            zip(inputs, references, strict=True)
        ):
            sample_id = public.get("sample_id")
            label = reference.get("fine_label")
            if sample_id != reference.get("sample_id") or type(sample_id) is not str:
                raise ValueError("frozen image kNN input/reference ids differ")
            if (
                type(label) is not int
                or isinstance(label, bool)
                or not 0 <= label < 100
            ):
                raise ValueError("frozen image kNN trusted label differs")
            if index in selected:
                result.append(
                    {
                        "sample_id": sample_id,
                        "role": role,
                        "label": label,
                        "image": dict(public),
                        "asset_root": str(root),
                    }
                )
    return {TASK: result}


def _pixel_values(example: Mapping[str, Any], processor: Any, *, device: str) -> Any:
    from PIL import Image

    public = example["image"]
    digest = str(public["image_sha256"])
    suffix = {"png": ".png", "jpg": ".jpg", "jpeg": ".jpg"}[
        str(public.get("format", "")).lower()
    ]
    blob = Path(str(example["asset_root"])) / "images" / digest[:2] / (digest + suffix)
    with Image.open(blob) as image:
        image = image.convert("RGB")
        if image.size != (public.get("width"), public.get("height")):
            raise ValueError("selected frozen image kNN dimensions differ")
        encoded = processor(images=image, return_tensors="pt")
    pixels = (
        encoded["pixel_values"]
        if isinstance(encoded, Mapping)
        else encoded.pixel_values
    )
    if tuple(pixels.shape) != (1, 3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("DINOv2 processor output geometry differs")
    return pixels.to(device=device, dtype=__import__("torch").float32).contiguous()


def _embedding(output: Any, *, dimension: int = EMBEDDING_DIM) -> Any:
    import torch

    if (
        type(output) is not torch.Tensor
        or output.layout is not torch.strided
        or not output.is_floating_point()
        or output.is_complex()
        or tuple(output.shape) != (1, dimension)
    ):
        raise ValueError(f"DINOv2 embedding must be dense floating [1,{dimension}]")
    work = output.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(work).all()):
        raise ValueError("DINOv2 embedding contains NaN/Inf")
    norm = torch.linalg.vector_norm(work, ord=2, dim=1, keepdim=True)
    if bool((norm <= 1e-12).any()):
        raise ValueError("DINOv2 embedding contains a zero row")
    return (work / norm).contiguous()


def _trusted_score(
    examples: Sequence[Mapping[str, Any]], embeddings: Sequence[Any]
) -> dict[str, Any]:
    from kacobench.evaluation.l3 import frozen_knn

    bank_rows = [
        (row, value)
        for row, value in zip(examples, embeddings, strict=True)
        if row["role"] == "bank"
    ]
    test_rows = [
        (row, value)
        for row, value in zip(examples, embeddings, strict=True)
        if row["role"] == "test"
    ]

    def state_and_carrier(rows):
        state = frozen_knn.TrustedLabels(
            tuple(row["sample_id"] for row, _ in rows),
            tuple(int(row["label"]) for row, _ in rows),
        )
        carrier = json.dumps(
            [
                {"sample_id": row["sample_id"], "embedding": value.reshape(-1).tolist()}
                for row, value in rows
            ],
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        return state, carrier

    bank_state, bank_carrier = state_and_carrier(bank_rows)
    test_state, test_carrier = state_and_carrier(test_rows)
    return frozen_knn.trusted_knn_accuracy(
        bank_state, bank_carrier, test_state, test_carrier, k=20, temperature=0.07
    )


def eval_frozen_image_knn_accuracy(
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
        raise ValueError(f"frozen image kNN accepts only non-empty {TASK}")
    embeddings = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci["pixel_values"] = _pixel_values(example, helper, device=device)
        embeddings.append(_embedding(forward_fn(ci)))
    result = _trusted_score(by_task[TASK], embeddings)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_frozen_image_knn_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: Any,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    embeddings = []
    for example in examples:
        stat = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors={
                "pixel_values": _pixel_values(example, helper, device=device)
            },
            rows=[{"expected_batch": 1, "embedding_dim": EMBEDDING_DIM}],
        )
        embeddings.append(_embedding(stat))
    result = _trusted_score(examples, embeddings)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_frozen_image_knn_timing(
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
    del params, ref_dtype, baseline_fn, n_prompts
    import torch

    examples = scored_by_task.get(TASK) or []
    if not examples:
        raise ValueError("frozen image kNN timing requires a frozen image")
    prototype = _pixel_values(examples[0], helper, device=device)

    def input_for(index: int):
        if timed_input_seed is None:
            return prototype
        seed = (int(timed_input_seed) + 1 + int(index)) % (2**63 - 1)
        generator = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(
            tuple(prototype.shape),
            generator=generator,
            device=device,
            dtype=prototype.dtype,
        )

    def make_call(fn):
        def call(pixels):
            ci = dict(case_input)
            ci["pixel_values"] = pixels
            return fn(ci)

        return call

    return make_call, input_for, "forward"


def _path_recipe(recipe: ModelRecipe | Mapping[str, Any]) -> ModelRecipe:
    value = as_model_recipe(recipe)
    if (value.model, value.revision, value.dtype.lower()) != (
        PATH_MODEL_ID,
        PATH_MODEL_REVISION,
        "bf16",
    ):
        raise ValueError(
            "frozen pathology kNN requires the exact EXAONE-Path revision in BF16 autocast"
        )
    return value


def _path_checkpoint_root(recipe: ModelRecipe) -> Path:
    return required_hf_snapshot(
        PATH_MODEL_ID,
        recipe.revision,
        ValueError("set KACO_CHECKPOINT_CACHE to the prepared checkpoint root"),
    )


def load_frozen_pathology_knn_helper(
    recipe: ModelRecipe | Mapping[str, Any], *, allow_download: bool = True
) -> Any:
    del allow_download
    _path_recipe(recipe)
    from kacobench.evaluation.l3.frozen_knn import process_exaone_path_patch

    return process_exaone_path_patch


def build_frozen_pathology_knn_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    from PIL import Image, ImageDraw
    import torch

    recipe = _path_recipe(meta.get("model_recipe") or {})
    snapshot = _path_checkpoint_root(recipe)
    source = snapshot / "exaonepath.py"
    weight = snapshot / "pytorch_model.bin"
    if not source.is_file() or not weight.is_file():
        raise ValueError("pinned EXAONE-Path source or weight is absent")
    # Known risk: this executes cached exaonepath.py and its sibling imports;
    # their contents are not hash-verified here. A revision-named directory does
    # not authenticate its contents, and a modified cache can execute arbitrary code.
    # Accepted for the intended operator-managed setup: the operator must obtain
    # the specified upstream revision from a trusted source and keep the entire
    # source cache and path overrides outside candidate/untrusted-user control.
    # We retain upstream loading to use its model implementation without vendoring
    # a separate copy. These are deployment assumptions, not checks enforced here;
    # loading an untrusted or attacker-writable source cache is outside this trust model.
    spec = importlib.util.spec_from_file_location("kaco_frozen_exaonepath", source)
    if spec is None or spec.loader is None:
        raise ValueError("could not bind pinned EXAONE-Path source")
    module_code = importlib.util.module_from_spec(spec)
    # The upstream source uses absolute sibling imports such as ``from networks...``.
    # Resolve them from the selected snapshot while initializing the model class.
    snapshot_text = str(snapshot.resolve())
    inserted_snapshot = snapshot_text not in sys.path
    if inserted_snapshot:
        sys.path.insert(0, snapshot_text)
    try:
        spec.loader.exec_module(module_code)
        module = module_code.EXAONEPathV20()
    finally:
        if inserted_snapshot:
            sys.path.remove(snapshot_text)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    module.load_state_dict(state, strict=True)
    module.to(device).eval()
    image = Image.new("RGB", (320, 256), (232, 196, 210))
    draw = ImageDraw.Draw(image)
    draw.ellipse((54, 38, 174, 174), fill=(126, 42, 96))
    draw.ellipse((148, 92, 284, 226), fill=(82, 34, 112))
    pixels = load_frozen_pathology_knn_helper(recipe, allow_download=False)(image)
    if tuple(pixels.shape) != (1, 3, PATH_IMAGE_SIZE, PATH_IMAGE_SIZE):
        raise ValueError("EXAONE-Path public processor output geometry differs")
    return {
        "pixel_values": pixels.to(device=device, dtype=torch.bfloat16).contiguous(),
        "module": module,
        "embedding_dim": PATH_EMBEDDING_DIM,
        "batch_size": 1,
        "model_kind": "exaone_path_stage1_embedding",
        "_dtype": torch.bfloat16,
        "_autocast_dtype": torch.bfloat16,
        "_autocast_device_type": "cuda",
    }


def frozen_pathology_knn_baseline(case_input: Mapping[str, Any]) -> Any:
    from contextlib import nullcontext
    import torch

    pixels = case_input["pixel_values"]
    context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if pixels.device.type == "cuda"
        else nullcontext()
    )
    with context:
        return case_input["module"].model_first_stg(pixels)


def make_frozen_pathology_knn_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return frozen_pathology_knn_baseline


def _balanced_prefix(labels: Sequence[int], per_class: int) -> list[int]:
    chosen: list[int] = []
    counts = {0: 0, 1: 0}
    for index, label in enumerate(labels):
        if label in counts and counts[label] < per_class:
            chosen.append(index)
            counts[label] += 1
        if all(value == per_class for value in counts.values()):
            return chosen
    raise ValueError("frozen pathology split lacks both binary classes")


def load_frozen_pathology_knn_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    from kacobench.evaluation.l3.frozen_knn import _jsonl

    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "pcam_knn_train10000_test5000":
        raise ValueError("frozen pathology dataset key differs")
    root = asset_paths.dataset_cache() / asset["dataset_key"]
    requested = None if max_examples is None else int(max_examples)
    if requested is not None and requested <= 0:
        raise ValueError("max_examples must be positive")
    result: list[dict[str, Any]] = []
    for role, binding in (
        ("bank", asset["reference_bank"]),
        ("test", asset["scoring"]),
    ):
        inputs = _jsonl(
            root / binding["input"]["path"], rows=int(binding["input"]["rows"])
        )
        references = _jsonl(
            root / binding["reference"]["path"], rows=int(binding["reference"]["rows"])
        )
        image_path = root / str(binding["images"]["path"])
        _mmap_images(str(image_path), tuple(binding["images"]["shape"]))
        labels: list[int] = []
        for index, (public, reference) in enumerate(
            zip(inputs, references, strict=True)
        ):
            sample_id = public.get("row_id")
            label = reference.get("label")
            if (
                sample_id != reference.get("row_id")
                or public.get("array_row") != index
                or type(sample_id) is not str
                or type(label) is not int
                or isinstance(label, bool)
                or label not in {0, 1}
            ):
                raise ValueError("frozen pathology input/reference identity differs")
            labels.append(label)
        final_structure = ((meta.get("eval") or {}).get("final_panel") or {}).get(
            "panel_structure"
        ) or {}
        if requested is None and final_structure:
            selected = _balanced_prefix(
                labels,
                int(
                    final_structure[
                        "reference_bank_per_class"
                        if role == "bank"
                        else "scoring_per_class"
                    ]
                ),
            )
        elif requested is None:
            selected = range(len(inputs))
        else:
            selected = _balanced_prefix(labels, 10 if role == "bank" else 1)
        for index in selected:
            result.append(
                {
                    "sample_id": inputs[index]["row_id"],
                    "role": role,
                    "label": labels[index],
                    "array_row": index,
                    "image_path": str(image_path),
                    "image_shape": tuple(binding["images"]["shape"]),
                }
            )
    return {PATH_TASK: result}


@lru_cache(maxsize=4)
def _mmap_images(path: str, shape: tuple[int, ...]):
    import numpy as np

    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if tuple(values.shape) != tuple(shape) or str(values.dtype) != "uint8":
        raise ValueError("frozen pathology NumPy image schema differs")
    return values


def _path_pixels(
    example: Mapping[str, Any], processor: Any, *, device: str, dtype: Any
) -> Any:
    from PIL import Image
    import numpy as np

    images = _mmap_images(str(example["image_path"]), tuple(example["image_shape"]))
    image = Image.fromarray(np.asarray(images[int(example["array_row"])]), mode="RGB")
    pixels = processor(image)
    if tuple(pixels.shape) != (1, 3, PATH_IMAGE_SIZE, PATH_IMAGE_SIZE):
        raise ValueError("EXAONE-Path processor output geometry differs")
    return pixels.to(device=device, dtype=dtype).contiguous()


def _trusted_path_score(
    examples: Sequence[Mapping[str, Any]], embeddings: Sequence[Any]
) -> dict[str, Any]:
    from kacobench.evaluation.l3 import frozen_knn

    def state_and_carrier(role: str):
        rows = [
            (row, value)
            for row, value in zip(examples, embeddings, strict=True)
            if row["role"] == role
        ]
        state = frozen_knn.TrustedLabels(
            tuple(row["sample_id"] for row, _ in rows),
            tuple(int(row["label"]) for row, _ in rows),
        )
        carrier = json.dumps(
            [
                {"sample_id": row["sample_id"], "embedding": value.reshape(-1).tolist()}
                for row, value in rows
            ],
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        return state, carrier

    bank_state, bank_carrier = state_and_carrier("bank")
    test_state, test_carrier = state_and_carrier("test")
    return frozen_knn.trusted_knn_auroc(
        bank_state, bank_carrier, test_state, test_carrier, k=20, temperature=0.07
    )


def eval_frozen_pathology_knn_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {PATH_TASK} or not by_task[PATH_TASK]:
        raise ValueError(f"frozen pathology kNN accepts only non-empty {PATH_TASK}")
    embeddings = []
    for example in by_task[PATH_TASK]:
        ci = dict(case_input)
        ci["pixel_values"] = _path_pixels(
            example, helper, device=device, dtype=case_input["_dtype"]
        )
        embedding = _embedding(forward_fn(ci), dimension=PATH_EMBEDDING_DIM)
        embeddings.append(embedding)
    result = _trusted_path_score(by_task[PATH_TASK], embeddings)
    score = float(result["score"])
    return score, [{"task": PATH_TASK, "acc": score, **result}]


def isolated_frozen_pathology_knn_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: Any,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    embeddings = []
    for example in examples:
        stat = proxy.run_accuracy(
            family=PATH_FAMILY,
            case_input_tensors={
                "pixel_values": _path_pixels(
                    example, helper, device=device, dtype=case_input["_dtype"]
                )
            },
            rows=[{"expected_batch": 1, "embedding_dim": PATH_EMBEDDING_DIM}],
        )
        embedding = _embedding(stat, dimension=PATH_EMBEDDING_DIM)
        embeddings.append(embedding)
    result = _trusted_path_score(examples, embeddings)
    score = float(result["score"])
    return score, [{"task": PATH_TASK, "acc": score, **result}]


def prepare_frozen_pathology_knn_timing(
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
    del params, ref_dtype, baseline_fn, n_prompts
    examples = scored_by_task.get(PATH_TASK) or []
    if not examples:
        raise ValueError("frozen pathology timing requires an image")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int):
        return _path_pixels(
            examples[(offset + int(index)) % len(examples)],
            helper,
            device=device,
            dtype=case_input["_dtype"],
        )

    def make_call(fn):
        def call(pixels):
            ci = dict(case_input)
            ci["pixel_values"] = pixels
            return fn(ci)

        return call

    return make_call, input_for, "forward"


__all__ = [
    "FAMILY",
    "TASK",
    "build_frozen_image_knn_case_input",
    "load_frozen_image_knn_helper",
    "load_frozen_image_knn_examples",
    "frozen_image_knn_baseline",
    "make_frozen_image_knn_baseline_fn",
    "eval_frozen_image_knn_accuracy",
    "isolated_frozen_image_knn_accuracy",
    "prepare_frozen_image_knn_timing",
    "PATH_FAMILY",
    "PATH_TASK",
    "build_frozen_pathology_knn_case_input",
    "load_frozen_pathology_knn_helper",
    "load_frozen_pathology_knn_examples",
    "frozen_pathology_knn_baseline",
    "make_frozen_pathology_knn_baseline_fn",
    "eval_frozen_pathology_knn_accuracy",
    "isolated_frozen_pathology_knn_accuracy",
    "prepare_frozen_pathology_knn_timing",
]
