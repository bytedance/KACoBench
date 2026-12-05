# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified LongVILA/MSR-VTT route with official preprocessing and trusted CIDEr."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import importlib
from importlib.machinery import ModuleSpec
import json
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_video_captioning import (
    PublicVideoInput,
    TrustedVideoCaptions,
    decode_uniform_frames,
    prepare_video_caption_panel,
    run_video_captioning,
    trusted_cider,
)
from kacobench.evaluation.l3.generation_timing import TimedTextQualityVerifier
from kacobench.evaluation.l3.frozen_io import as_model_recipe, find_local_snapshot


FAMILY = "frozen_video_generate"
TASK = "MSR_VTT_1K_A_captioning"
MODEL_ID = "Efficient-Large-Model/qwen2-1.5b-longvila-256f"
MODEL_REVISION = "4f639d8e2b2d16f70d5b4600b05b33b0c87ead25"
SOURCE_REVISION = "36f6adcd11a10be1580caeb7e647e1b6f8517f89"
PROMPT = "Describe the video in one concise sentence."
FRAME_COUNT = 256
IMAGE_SIZE = 384
MAX_NEW_TOKENS = 20
PUBLIC_SELF_CHECK_COUNT = 3
INPUT_TOKEN_COUNT = 282
TOKENIZER_SIZE = 151651
INPUT_KEYS = ("input_ids", "pixel_values")


@dataclass(frozen=True)
class LongVILAHelper:
    tokenizer: Any
    image_processor: Any
    process_images: Any
    extract_media: Any
    tokenize_conversation: Any
    config: Any


def _recipe(value: Mapping[str, Any] | ModelRecipe) -> ModelRecipe:
    recipe = as_model_recipe(value)
    if recipe.dtype not in {"fp16", "float16"}:
        raise ValueError("VD1 requires the frozen fp16 official-source loader")
    return recipe


def _validate_checkpoint_config(config: Mapping[str, Any]) -> None:
    if (
        config.get("model_type") != "llava_llama"
        or config.get("image_aspect_ratio") != "resize"
        or config.get("num_video_frames") != FRAME_COUNT
        or config.get("s2") is not False
        or (config.get("vision_tower_cfg") or {}).get("image_size") != IMAGE_SIZE
    ):
        raise RuntimeError("LongVILA checkpoint architecture differs")


def _checkpoint_root() -> Path:
    return find_local_snapshot(
        MODEL_ID,
        MODEL_REVISION,
        required=(
            "config.json",
            "llm/config.json",
            "llm/model.safetensors",
            "llm/tokenizer_config.json",
            "vision_tower/config.json",
            "vision_tower/preprocessor_config.json",
            "vision_tower/model.safetensors",
            "mm_projector/config.json",
            "mm_projector/model.safetensors",
        ),
        validate_config=_validate_checkpoint_config,
        missing=f"exact local snapshot missing for {MODEL_ID}@{MODEL_REVISION}",
    )


def _source_root() -> Path:
    candidates = []
    source_cache = asset_paths.source_cache()
    candidates.append(source_cache / "NVlabs-VILA-36f6adcd")
    required = {
        "llava/model/builder.py",
        "llava/mm_utils.py",
        "llava/utils/media.py",
        "llava/utils/tokenizer.py",
    }
    for path in candidates:
        if path.is_dir() and all((path / name).is_file() for name in required):
            return path
    raise RuntimeError(
        f"exact official LongVILA source missing at revision {SOURCE_REVISION}"
    )


@contextmanager
def _unused_optional_dependencies() -> Any:
    # This frozen checkpoint explicitly has ``s2: false``, but VILA imports the
    # Git-only s2wrapper dependency at module scope even for the ordinary vision
    # tower.  Keep that unused branch importable without making clean/offline
    # setup depend on a second source repository.  If upstream unexpectedly
    # calls the S2 path, fail instead of substituting a different algorithm.
    inserted: list[str] = []
    try:
        import s2wrapper  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "s2wrapper":
            raise
        s2wrapper = types.ModuleType("s2wrapper")

        def _disabled_s2_forward(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise RuntimeError(
                "LongVILA S2 execution is disabled by the frozen checkpoint"
            )

        s2wrapper.forward = _disabled_s2_forward
        sys.modules["s2wrapper"] = s2wrapper
        inserted.append("s2wrapper")

    # The inference model imports VILA's sequence-parallel training globals,
    # whose module scope imports DeepSpeed.  This frozen single-GPU route never
    # initializes a process-group manager.  Stub that narrow VILA boundary so
    # Transformers still correctly observes that DeepSpeed is not installed.
    globals_name = "llava.train.sequence_parallel.globals"
    if globals_name not in sys.modules:
        sequence_globals = types.ModuleType(globals_name)
        sequence_globals.__file__ = "<unused LongVILA sequence-parallel placeholder>"
        sequence_globals.__package__ = "llava.train.sequence_parallel"
        sequence_globals.__spec__ = ModuleSpec(globals_name, loader=None)

        def _get_pg_manager() -> None:
            return None

        def _set_pg_manager(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise RuntimeError(
                "LongVILA sequence parallelism is disabled for single-GPU inference"
            )

        sequence_globals.get_pg_manager = _get_pg_manager
        sequence_globals.set_pg_manager = _set_pg_manager
        for name in (
            "get_ring_sp_pg",
            "get_ring_type",
            "get_ulysses_seq_len",
            "get_ulysses_sp_pg",
            "get_ulysses_sp_rank",
            "get_ulysses_sp_size",
        ):
            setattr(sequence_globals, name, _set_pg_manager)
        sys.modules[globals_name] = sequence_globals
        inserted.append(globals_name)
    try:
        yield
    finally:
        for name in inserted:
            sys.modules.pop(name, None)


def _official_imports() -> tuple[Any, Any, Any, Any]:
    source = _source_root().resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    with _unused_optional_dependencies():
        from llava.mm_utils import process_images
        from llava.utils.media import extract_media
        from llava.utils.tokenizer import infer_stop_tokens, tokenize_conversation
    return process_images, extract_media, infer_stop_tokens, tokenize_conversation


def _official_model_builder() -> Any:
    """Load only the official model class used by the frozen checkpoint.

    VILA's ``llava.model`` package initializer also imports experimental FP8
    model families.  Those registrations pull training/debug dependencies such
    as TransformerEngine and matplotlib even though the ordinary
    ``llava_llama`` checkpoint and builder never use them.
    """
    source = _source_root().resolve()
    model_package_name = "llava.model"
    model_package = sys.modules.get(model_package_name)
    if model_package is None:
        import llava

        model_package = types.ModuleType(model_package_name)
        model_path = source / "llava" / "model"
        model_package.__file__ = str(model_path / "__init__.py")
        model_package.__package__ = model_package_name
        model_package.__path__ = [str(model_path)]
        model_package.__spec__ = ModuleSpec(
            model_package_name,
            loader=None,
            is_package=True,
        )
        model_package.__spec__.submodule_search_locations = [str(model_path)]
        sys.modules[model_package_name] = model_package
        llava.model = model_package

    # The official multimodal builder imports every supported vision family at
    # module scope.  VD1 is frozen to the ordinary SigLIP tower, so expose that
    # exact official class without importing unrelated RADIO/InternViT tooling.
    vision_builder_name = "llava.model.multimodal_encoder.builder"
    if vision_builder_name not in sys.modules:
        from transformers import AutoConfig

        siglip_encoder = importlib.import_module(
            "llava.model.multimodal_encoder.siglip_encoder"
        )
        vision_builder = types.ModuleType(vision_builder_name)
        vision_builder.__file__ = str(
            source / "llava" / "model" / "multimodal_encoder" / "builder.py"
        )
        vision_builder.__package__ = "llava.model.multimodal_encoder"
        vision_builder.__spec__ = ModuleSpec(vision_builder_name, loader=None)

        def _build_siglip_vision_tower(
            model_name_or_path: Any,
            config: Any,
        ) -> Any:
            if model_name_or_path is None:
                return None
            if getattr(config, "s2", False) or getattr(config, "dynamic_s2", False):
                raise RuntimeError("VD1 frozen checkpoint must use ordinary SigLIP")
            vision_tower_name = model_name_or_path
            if getattr(config, "resume_path", None):
                path = Path(model_name_or_path)
                if not path.exists():
                    raise FileNotFoundError(
                        f"LongVILA vision tower path does not exist: {path}"
                    )
                tower_config = AutoConfig.from_pretrained(
                    path,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                vision_tower_name = tower_config.architectures[0].lower()
            if "siglip" not in vision_tower_name.lower():
                raise RuntimeError(
                    f"VD1 frozen checkpoint requires SigLIP, got {vision_tower_name}"
                )
            tower = siglip_encoder.SiglipVisionTower(model_name_or_path, config)
            config.mm_hidden_size = tower.config.hidden_size
            return tower

        vision_builder.build_vision_tower = _build_siglip_vision_tower
        sys.modules[vision_builder_name] = vision_builder

    language_model = importlib.import_module("llava.model.language_model.llava_llama")
    model_package.LlavaLlamaConfig = language_model.LlavaLlamaConfig
    model_package.LlavaLlamaModel = language_model.LlavaLlamaModel
    builder = importlib.import_module("llava.model.builder")
    return builder.load_pretrained_model


def load_longvila_video_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
) -> LongVILAHelper:
    del recipe, allow_download
    from transformers import AutoImageProcessor, AutoTokenizer
    from transformers.configuration_utils import PretrainedConfig

    checkpoint = _checkpoint_root()
    process_images, extract_media, infer_stop_tokens, tokenize_conversation = (
        _official_imports()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint / "llm",
        padding_side="right",
        use_fast=False,
        legacy=False,
        local_files_only=True,
    )
    # Preserve the exact official builder order: infer the stop token (which adds the
    # sentinel), then add the two media tokens.
    from llava.constants import MEDIA_TOKENS

    tokenizer.stop_tokens = infer_stop_tokens(tokenizer)
    tokenizer.stop_token_ids = tokenizer.convert_tokens_to_ids(tokenizer.stop_tokens)
    tokenizer.media_tokens = MEDIA_TOKENS
    tokenizer.media_token_ids = {}
    for name, token in MEDIA_TOKENS.items():
        tokenizer.add_tokens([token], special_tokens=True)
        tokenizer.media_token_ids[name] = tokenizer.convert_tokens_to_ids(token)
    if len(tokenizer) != TOKENIZER_SIZE or tokenizer.stop_token_ids != [151645]:
        raise RuntimeError("LongVILA tokenizer/media-token ABI differs")

    image_processor = AutoImageProcessor.from_pretrained(
        checkpoint / "vision_tower",
        local_files_only=True,
    )
    # Transformers 5 added a nullable crop_size attribute to SiglipImageProcessor.
    # LongVILA's pinned source checks attribute presence (the 4.44.2 processor has no
    # such attribute), so remove only the new null compatibility artifact.
    if getattr(image_processor, "crop_size", object()) is None:
        delattr(image_processor, "crop_size")
    if image_processor.size != {"height": IMAGE_SIZE, "width": IMAGE_SIZE}:
        raise RuntimeError("LongVILA image-processor geometry differs")
    config = PretrainedConfig.from_dict(
        json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    )
    return LongVILAHelper(
        tokenizer,
        image_processor,
        process_images,
        extract_media,
        tokenize_conversation,
        config,
    )


def build_longvila_video_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    from PIL import Image
    import torch

    recipe = _recipe(meta.get("model_recipe") or {})
    with _unused_optional_dependencies():
        _official_imports()
        load_pretrained_model = _official_model_builder()
        checkpoint = _checkpoint_root()
        # The official builder adds three tokenizer entries and resizes the
        # checkpoint's 151648-row embedding to 151651 rows. Transformers
        # initializes those added rows stochastically, so independently loaded
        # baseline/candidate modules otherwise produce different greedy output.
        # Pin only that construction scope and restore the caller's RNG state.
        cuda_devices: list[int] = []
        if str(device).startswith("cuda") and torch.cuda.is_available():
            index = torch.device(device).index
            cuda_devices = [torch.cuda.current_device() if index is None else index]
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(0)
            tokenizer, module, image_processor, context_length = load_pretrained_model(
                str(checkpoint),
                checkpoint.name,
                device_map={"": device},
                device=device,
            )
    if len(tokenizer) != TOKENIZER_SIZE:
        raise RuntimeError("loaded LongVILA tokenizer ABI differs")
    dtype = _torch_dtype(recipe.dtype)
    process_images, extract_media, _infer_stop_tokens, tokenize_conversation = (
        _official_imports()
    )
    helper = LongVILAHelper(
        tokenizer,
        image_processor,
        process_images,
        extract_media,
        tokenize_conversation,
        module.config,
    )
    frames = tuple(
        Image.new(
            "RGB",
            (96, 64),
            ((index * 17) % 256, (index * 31) % 256, (index * 47) % 256),
        )
        for index in range(FRAME_COUNT)
    )
    encoded = _encode_public(
        PublicVideoInput("synthetic-self-check", frames, PROMPT),
        helper,
    )
    public_tensors = prepare_longvila_video_tensors(
        {"model_input": encoded},
        helper,
        {"_dtype": dtype},
        device=device,
    )
    return {
        **public_tensors,
        "module": module.eval(),
        "gen_kwargs": {
            "do_sample": False,
            "use_cache": True,
            "max_new_tokens": MAX_NEW_TOKENS,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "bos_token_id": tokenizer.bos_token_id or tokenizer.eos_token_id,
            "eos_token_id": tokenizer.stop_token_ids,
        },
        "context_length": int(context_length),
        "phase": "video_generate",
        "model_kind": FAMILY,
        "_dtype": dtype,
    }


def longvila_video_baseline(case_input: Mapping[str, Any]) -> Any:
    pixels = case_input["pixel_values"]
    return case_input["module"].generate(
        input_ids=case_input["input_ids"],
        media={"image": [image for image in pixels]},
        media_config=defaultdict(dict),
        **dict(case_input["gen_kwargs"]),
    )


def make_longvila_video_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return longvila_video_baseline


def _encode_public(item: PublicVideoInput, helper: LongVILAHelper) -> dict[str, Any]:
    conversation = [{"from": "human", "value": [*item.frames, item.prompt]}]
    media = helper.extract_media(conversation, helper.config)
    if set(media) != {"image"} or len(media["image"]) != FRAME_COUNT:
        raise ValueError("LongVILA official media extraction differs")
    pixels = (
        helper.process_images(
            media["image"],
            helper.image_processor,
            helper.config,
        )
        .half()
        .contiguous()
    )
    ids = (
        helper.tokenize_conversation(
            conversation,
            helper.tokenizer,
            add_generation_prompt=True,
        )
        .unsqueeze(0)
        .contiguous()
    )
    return {"input_ids": ids, "pixel_values": pixels}


def load_longvila_video_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "msrvtt_test_1k_full_train_proxy_128":
        raise ValueError("VD1 frozen MSR-VTT asset differs")
    data_root = asset_paths.dataset_cache()
    helper = load_longvila_video_helper(
        meta.get("model_recipe") or {}, allow_download=False
    )
    public, state = prepare_video_caption_panel(
        data_root / asset["dataset_key"],
        input_binding=asset["input"],
        reference_binding=asset["reference"],
        max_examples=max_examples,
        frame_count=FRAME_COUNT,
    )
    return {
        TASK: [
            {
                "sample_id": item.sample_id,
                "model_input": _encode_public(item, helper),
                "captions": captions,
            }
            for item, captions in zip(public, state.captions, strict=True)
        ]
    }


def prepare_longvila_video_tensors(
    example: Mapping[str, Any],
    helper: LongVILAHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    del helper
    import torch

    encoded = example.get("model_input")
    if not isinstance(encoded, Mapping) or set(encoded) != set(INPUT_KEYS):
        raise ValueError("LongVILA processor output keys differ")
    ids, pixels = encoded["input_ids"], encoded["pixel_values"]
    if (
        type(ids) is not torch.Tensor
        or ids.dtype is not torch.int64
        or ids.layout is not torch.strided
        or tuple(ids.shape) != (1, INPUT_TOKEN_COUNT)
        or not ids.is_contiguous()
        or bool((ids < 0).any())
        or bool((ids >= TOKENIZER_SIZE).any())
    ):
        raise ValueError("LongVILA token ABI differs")
    if (
        type(pixels) is not torch.Tensor
        or pixels.dtype is not torch.float16
        or pixels.layout is not torch.strided
        or tuple(pixels.shape) != (FRAME_COUNT, 3, IMAGE_SIZE, IMAGE_SIZE)
        or not pixels.is_contiguous()
        or not bool(torch.isfinite(pixels).all())
    ):
        raise ValueError("LongVILA frame tensor ABI differs")
    return {
        "input_ids": ids.to(device=device).contiguous(),
        "pixel_values": pixels.to(
            device=device, dtype=case_input["_dtype"]
        ).contiguous(),
    }


def load_longvila_video_self_check_examples(
    workspace: str | Path,
    helper: LongVILAHelper,
) -> list[dict[str, Any]]:
    """Load and preprocess the first three public MSR-VTT train-proxy rows."""

    root = Path(workspace) / "longvila_selfcheck"
    proxy_path = root / "proxy.jsonl"
    rows = [
        json.loads(line) for line in proxy_path.read_text(encoding="utf-8").splitlines()
    ]
    if len(rows) != PUBLIC_SELF_CHECK_COUNT:
        raise ValueError(
            f"LongVILA public self-check requires {PUBLIC_SELF_CHECK_COUNT} rows"
        )
    examples = []
    for row in rows:
        sample_id = row.get("row_id")
        video = row.get("video")
        captions = row.get("captions")
        if (
            not isinstance(sample_id, str)
            or not isinstance(video, Mapping)
            or not isinstance(captions, list)
            or len(captions) != 20
            or any(not isinstance(text, str) or not text for text in captions)
        ):
            raise ValueError("LongVILA public self-check row schema differs")
        relative = video.get("relative_path")
        if not isinstance(relative, str) or not relative.startswith("videos/"):
            raise ValueError("LongVILA public self-check video binding differs")
        path = root / relative
        public = PublicVideoInput(
            sample_id,
            decode_uniform_frames(path, frame_count=FRAME_COUNT),
            PROMPT,
        )
        examples.append(
            {
                "sample_id": sample_id,
                "model_input": _encode_public(public, helper),
                "captions": tuple(captions),
            }
        )
    return examples


def prepare_longvila_video_self_check_inputs(
    examples: Sequence[Mapping[str, Any]],
    helper: LongVILAHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> list[dict[str, Any]]:
    inputs = []
    for example in examples:
        current = dict(case_input)
        current.update(
            prepare_longvila_video_tensors(
                example,
                helper,
                case_input,
                device=device,
            )
        )
        inputs.append(current)
    return inputs


def _decode_caption(helper: LongVILAHelper, output: Any) -> str:
    import torch

    if (
        type(output) is not torch.Tensor
        or output.dtype is not torch.int64
        or output.layout is not torch.strided
        or output.dim() != 2
        or output.shape[0] != 1
        or not 1 <= output.shape[1] <= MAX_NEW_TOKENS
        or not output.is_contiguous()
        or bool((output < 0).any())
        or bool((output >= TOKENIZER_SIZE).any())
    ):
        raise ValueError("LongVILA generated-id carrier differs")
    decoded = helper.tokenizer.batch_decode(
        output.detach().cpu(),
        skip_special_tokens=True,
    )
    if (
        type(decoded) not in (list, tuple)
        or len(decoded) != 1
        or type(decoded[0]) is not str
        or not decoded[0].strip()
        or len(decoded[0].encode("utf-8")) > 4096
    ):
        raise ValueError("LongVILA official caption decode differs")
    return decoded[0]


def _score(
    examples: Sequence[Mapping[str, Any]],
    captions: Sequence[str],
) -> dict[str, Any]:
    public = tuple(
        PublicVideoInput(str(row["sample_id"]), (), PROMPT) for row in examples
    )
    state = TrustedVideoCaptions(
        tuple(item.sample_id for item in public),
        tuple(tuple(row["captions"]) for row in examples),
    )
    outputs = iter(captions)
    carrier = run_video_captioning(public, lambda item: next(outputs))
    return trusted_cider(state, carrier)


class LongVILAPublicSelfCheckVerifier(TimedTextQualityVerifier):
    def __init__(
        self,
        *,
        examples: Sequence[Mapping[str, Any]],
        helper: LongVILAHelper,
        max_relative_drop: float,
    ) -> None:
        super().__init__(
            examples=examples,
            timed_input_seed=0,
            max_relative_drop=max_relative_drop,
            higher_is_better=True,  # CIDEr
            decode=lambda output: _decode_caption(helper, output),
            score=lambda rows, texts: float(_score(rows, texts)["score"]),
            method="public MSR-VTT train-proxy CIDEr comparison",
        )


def eval_longvila_video_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: LongVILAHelper,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError("VD1 accepts only non-empty frozen MSR-VTT captioning")
    captions = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        tensors = prepare_longvila_video_tensors(
            example,
            helper,
            case_input,
            device=device,
        )
        ci.update(tensors)
        captions.append(_decode_caption(helper, forward_fn(ci)))
    result = _score(by_task[TASK], captions)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_longvila_video_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: LongVILAHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    captions = []
    for example in examples:
        tensors = prepare_longvila_video_tensors(
            example,
            helper,
            case_input,
            device=device,
        )
        output = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[{"expected_batch": 1, "max_tokens": MAX_NEW_TOKENS}],
        )
        captions.append(_decode_caption(helper, output))
    result = _score(examples, captions)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_longvila_video_timing(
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
        raise ValueError("VD1 timing requires frozen video input")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int) -> dict[str, Any]:
        ci = dict(case_input)
        ci.update(
            prepare_longvila_video_tensors(
                examples[(offset + int(index)) % len(examples)],
                helper,
                case_input,
                device=device,
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "video_generate"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "LongVILAHelper",
    "build_longvila_video_case_input",
    "load_longvila_video_helper",
    "load_longvila_video_examples",
    "longvila_video_baseline",
    "make_longvila_video_baseline_fn",
    "prepare_longvila_video_tensors",
    "eval_longvila_video_accuracy",
    "isolated_longvila_video_accuracy",
    "prepare_longvila_video_timing",
    "load_longvila_video_self_check_examples",
    "prepare_longvila_video_self_check_inputs",
    "LongVILAPublicSelfCheckVerifier",
]
