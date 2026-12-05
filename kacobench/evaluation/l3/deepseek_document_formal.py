# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified DeepSeek-OCR/olmOCR loader, primitive markdown carrier, and trusted scorer."""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from kacobench import asset_paths, runtime_env
from kacobench.evaluation.checkpoint import ModelRecipe, _torch_dtype
from kacobench.evaluation.l3.frozen_document_ocr import (
    PublicDocumentInput,
    TrustedDocumentFacts,
    prepare_documents,
    run_document_ocr,
    trusted_fact_score,
)
from kacobench.evaluation.l3.generation_timing import TimedTextQualityVerifier
from kacobench.evaluation.l3.frozen_io import (
    as_model_recipe as _recipe,
    find_local_snapshot,
)


FAMILY = "frozen_document_generate"
TASK = "olmOCR_Bench_official_full"
MODEL_ID = "deepseek-ai/DeepSeek-OCR"
MODEL_REVISION = "9f30c71f441d010e5429c532364a86705536c53a"
SCORER_REVISION = "f7cfe4c22098b154c76b6ec950d1c0a464eecf8d"
PROMPT = "<image>\nFree OCR. "
INPUT_KEYS = ("image_rgb", "prompt_utf8")
MAX_IMAGE_PIXELS = 50_000_000
MAX_MARKDOWN_BYTES = 2_000_000
MAX_NEW_TOKENS = 2_048
SELF_CHECK_FIXTURE_DIR = "deepseek_document_selfcheck"
_EOS = "<｜end▁of▁sentence｜>"
_SCORER_FILES = (
    "olmocr/bench/tests.py",
    "olmocr/repeatdetect.py",
    "olmocr/bench/katex/render.py",
    "olmocr/bench/table_parsing.py",
    "olmocr/bench/katex/katex.min.js",
    "olmocr/bench/katex/katex.min.css",
)


def _model_root() -> Path:
    return find_local_snapshot(
        MODEL_ID,
        MODEL_REVISION,
        required=("config.json",),
        missing=f"exact local snapshot missing for {MODEL_ID}@{MODEL_REVISION}",
    )


def _scorer_root() -> Path:
    candidates = []
    source_cache = asset_paths.source_cache()
    candidates.append(source_cache / "kaco-olmocr-f7cfe4c")
    for root in candidates:
        if not root.is_dir():
            continue
        try:
            revision = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except Exception:
            continue
        if revision != SCORER_REVISION:
            continue
        if all((root / relative).is_file() for relative in _SCORER_FILES):
            return root
    raise RuntimeError(
        "exact allenai/olmocr scorer source is missing; prepare sources/kaco-olmocr-f7cfe4c at "
        + SCORER_REVISION
    )


@dataclass(frozen=True)
class DocumentOCRHelper:
    scorer_root: Path


def load_deepseek_document_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
) -> DocumentOCRHelper:
    del allow_download
    _recipe(recipe)
    return DocumentOCRHelper(_scorer_root())


def _normalize_markdown(value: Any) -> str:
    if type(value) is not str:
        raise ValueError("DeepSeek-OCR official infer must return text")
    text = value.strip()
    while text.endswith(_EOS):
        text = text[: -len(_EOS)].rstrip()
    raw = text.encode("utf-8")
    if not raw or len(raw) > MAX_MARKDOWN_BYTES:
        raise ValueError("DeepSeek-OCR markdown violates the bounded carrier")
    return text


def _text_tensor(text: str, *, device: Any = "cpu") -> Any:
    import torch

    raw = _normalize_markdown(text).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8, device=device).contiguous()


def decode_markdown_tensor(value: Any) -> str:
    import torch

    if (
        type(value) is not torch.Tensor
        or value.dtype is not torch.uint8
        or value.layout is not torch.strided
        or value.dim() != 1
        or not 1 <= value.numel() <= MAX_MARKDOWN_BYTES
        or not value.is_contiguous()
    ):
        raise ValueError("document markdown carrier must be bounded contiguous uint8")
    try:
        return bytes(value.detach().cpu().tolist()).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("document markdown carrier is not UTF-8") from exc


class DeepSeekOCRInferModule:
    """Small public adapter around the checkpoint's exact official ``infer`` API."""

    def __init__(self, model: Any, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer

    def eval(self) -> "DeepSeekOCRInferModule":
        self.model.eval()
        return self

    def __call__(self, *, image_rgb: Any, prompt_utf8: Any) -> Any:
        from PIL import Image

        prompt = bytes(prompt_utf8.detach().cpu().tolist()).decode("utf-8")
        array = image_rgb.detach().cpu().numpy()
        with tempfile.TemporaryDirectory(prefix="kaco-deepseek-ocr-") as temporary:
            image_path = Path(temporary) / "page.png"
            Image.fromarray(array, mode="RGB").save(
                image_path, format="PNG", optimize=False
            )
            original_generate = self.model.generate

            def bounded_generate(*args: Any, **kwargs: Any) -> Any:
                kwargs["max_new_tokens"] = MAX_NEW_TOKENS
                return original_generate(*args, **kwargs)

            self.model.generate = bounded_generate
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    output = self.model.infer(
                        self.tokenizer,
                        prompt=prompt,
                        image_file=str(image_path),
                        output_path=str(Path(temporary) / "output"),
                        base_size=512,
                        image_size=512,
                        crop_mode=False,
                        test_compress=False,
                        save_results=False,
                        eval_mode=True,
                    )
            finally:
                self.model.generate = original_generate
        return _text_tensor(_normalize_markdown(output), device=image_rgb.device)


def build_deepseek_document_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del root, allow_download
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoModel, AutoTokenizer

    recipe = _recipe(meta.get("model_recipe") or {})
    checkpoint = _model_root()
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = (
        AutoModel.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=_torch_dtype(recipe.dtype),
            _attn_implementation="flash_attention_2",
        )
        .to(device=device, dtype=_torch_dtype(recipe.dtype))
        .eval()
    )
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 72), "KACo Benchmark", fill="black")
    draw.text((48, 132), "Invoice total: $128.40", fill="black")
    draw.line((48, 180, 464, 180), fill="black", width=2)
    draw.text((48, 212), "Item A     3 x $42.80", fill="black")
    public_tensors = {
        "image_rgb": torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())
        .to(device=device)
        .contiguous(),
        "prompt_utf8": torch.tensor(
            list(PROMPT.encode("utf-8")), dtype=torch.uint8, device=device
        ).contiguous(),
    }
    return {
        **public_tensors,
        "module": DeepSeekOCRInferModule(model, tokenizer).eval(),
        "phase": "document_generate",
        "model_kind": FAMILY,
        "_dtype": _torch_dtype(recipe.dtype),
    }


def deepseek_document_baseline(case_input: Mapping[str, Any]) -> Any:
    return case_input["module"](
        image_rgb=case_input["image_rgb"], prompt_utf8=case_input["prompt_utf8"]
    )


def make_deepseek_document_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return deepseek_document_baseline


def load_deepseek_document_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    asset = (meta.get("eval") or {}).get("dataset_asset") or {}
    if asset.get("dataset_key") != "olmocr_bench_official_full_1403":
        raise ValueError("M1-1 frozen dataset key differs")
    root = asset_paths.dataset_cache() / asset["dataset_key"]
    public, state = prepare_documents(
        root,
        input_binding=asset["input"],
        reference_binding=asset["reference"],
        max_examples=max_examples,
        dpi=144,
    )
    return {
        TASK: [
            {
                "sample_id": item.sample_id,
                "image": item.image,
                "prompt": item.prompt,
                "category": category,
                "facts": tuple(facts),
            }
            for item, category, facts in zip(
                public, state.categories, state.facts, strict=True
            )
        ]
    }


def _validate_public_tensors(tensors: Mapping[str, Any]) -> None:
    import torch

    if type(tensors) is not dict or set(tensors) != set(INPUT_KEYS):
        raise ValueError("document worker accepts exactly image_rgb and prompt_utf8")
    image, prompt = tensors["image_rgb"], tensors["prompt_utf8"]
    if (
        type(image) is not torch.Tensor
        or image.dtype is not torch.uint8
        or image.layout is not torch.strided
        or image.dim() != 3
        or image.shape[2] != 3
        or not 1 <= image.shape[0] * image.shape[1] <= MAX_IMAGE_PIXELS
        or not image.is_contiguous()
    ):
        raise ValueError("document image must be bounded contiguous RGB uint8 HWC")
    if (
        type(prompt) is not torch.Tensor
        or prompt.dtype is not torch.uint8
        or prompt.layout is not torch.strided
        or prompt.dim() != 1
        or not prompt.is_contiguous()
        or prompt.numel() != len(PROMPT.encode())
        or bytes(prompt.detach().cpu().tolist()).decode("utf-8") != PROMPT
    ):
        raise ValueError("document prompt differs from the frozen official prompt")


def prepare_deepseek_document_tensors(
    example: Mapping[str, Any],
    helper: DocumentOCRHelper | None,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    del helper, case_input
    import numpy as np
    import torch

    array = np.asarray(example["image"], dtype=np.uint8)
    tensors = {
        "image_rgb": torch.from_numpy(array.copy()).to(device=device).contiguous(),
        "prompt_utf8": torch.tensor(
            list(str(example["prompt"]).encode("utf-8")),
            dtype=torch.uint8,
            device=device,
        ).contiguous(),
    }
    _validate_public_tensors(tensors)
    return tensors


def load_deepseek_document_self_check_examples(
    root: str | Path,
) -> list[dict[str, Any]]:
    from PIL import Image

    fixture = Path(root) / SELF_CHECK_FIXTURE_DIR
    inputs_path = fixture / "inputs.jsonl"
    references_path = fixture / "references.jsonl"
    inputs = [
        json.loads(line)
        for line in inputs_path.read_text(encoding="utf-8").splitlines()
    ]
    references = {
        row["sample_id"]: row
        for row in (
            json.loads(line)
            for line in references_path.read_text(encoding="utf-8").splitlines()
        )
    }
    if len(inputs) != 8 or len(references) != len(inputs):
        raise ValueError("DeepSeek-OCR public document fixture cardinality differs")
    examples = []
    for row in inputs:
        sample_id = row.get("sample_id")
        reference = references.get(sample_id)
        if type(sample_id) is not str or reference is None:
            raise ValueError("DeepSeek-OCR public document fixture ids are misaligned")
        facts = reference.get("required_facts")
        if (
            not isinstance(facts, list)
            or not facts
            or any(type(fact) is not str for fact in facts)
        ):
            raise ValueError("DeepSeek-OCR public document fixture facts differ")
        with Image.open(fixture / row["image_path"]) as image:
            pixels = image.convert("RGB")
        examples.append(
            {
                "sample_id": sample_id,
                "image": pixels,
                "prompt": PROMPT,
                "required_facts": tuple(facts),
            }
        )
    return examples


def prepare_deepseek_document_self_check_inputs(
    root: str | Path,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    examples = load_deepseek_document_self_check_examples(root)
    inputs = []
    for example in examples:
        current = dict(case_input)
        current.update(
            prepare_deepseek_document_tensors(
                example,
                None,
                case_input,
                device=device,
            )
        )
        inputs.append(current)
    return examples, inputs


def score_deepseek_document_public_self_check(
    examples: Sequence[Mapping[str, Any]],
    markdown: Sequence[str],
) -> float:
    if not examples or len(examples) != len(markdown):
        raise ValueError("DeepSeek-OCR public document output cardinality differs")

    def normalized(value: Any) -> str:
        return "".join(re.findall(r"\w", str(value).casefold()))

    correct = total = 0
    for example, text in zip(examples, markdown, strict=True):
        output = normalized(text)
        for fact in example["required_facts"]:
            total += 1
            correct += int(normalized(fact) in output)
    if total == 0:
        raise ValueError("DeepSeek-OCR public document fixture contains no facts")
    return correct / total


class DeepSeekDocumentPublicSelfCheckVerifier(TimedTextQualityVerifier):
    def __init__(
        self,
        *,
        examples: Sequence[Mapping[str, Any]],
        max_relative_drop: float,
    ) -> None:
        super().__init__(
            examples=examples,
            timed_input_seed=0,
            max_relative_drop=max_relative_drop,
            higher_is_better=True,  # fact pass rate
            decode=decode_markdown_tensor,
            score=score_deepseek_document_public_self_check,
            method="public synthetic-document OCR fact comparison",
        )


def _official_fact_outcomes(
    helper: DocumentOCRHelper,
    markdown: str,
    facts: Sequence[Mapping[str, Any]],
) -> list[bool]:
    browser_root = runtime_env.tool_path("playwright_root")
    if not browser_root.is_dir():
        raise RuntimeError(
            f"olmOCR Chromium runtime is missing at {browser_root}; run `make setup`"
        )
    native_root = runtime_env.tool_path("poppler_root")
    native_libraries = (
        native_root / "usr/lib/x86_64-linux-gnu",
        native_root / "lib/x86_64-linux-gnu",
    )
    root_text = str(helper.scorer_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    previous_browser_root = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    previous_library_path = os.environ.get("LD_LIBRARY_PATH")
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(browser_root)
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
        value
        for value in (*map(str, native_libraries), previous_library_path or "")
        if value
    )
    try:
        from olmocr.bench.tests import load_single_test

        outcomes = []
        for fact in facts:
            passed, _explanation = load_single_test(dict(fact)).run(markdown)
            outcomes.append(bool(passed))
        return outcomes
    finally:
        if previous_browser_root is None:
            os.environ.pop("PLAYWRIGHT_BROWSERS_PATH", None)
        else:
            os.environ["PLAYWRIGHT_BROWSERS_PATH"] = previous_browser_root
        if previous_library_path is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = previous_library_path


def _score(
    examples: Sequence[Mapping[str, Any]],
    markdown: Sequence[str],
    helper: DocumentOCRHelper,
) -> dict[str, Any]:
    public = tuple(
        PublicDocumentInput(str(row["sample_id"]), row["image"], str(row["prompt"]))
        for row in examples
    )
    state = TrustedDocumentFacts(
        tuple(item.sample_id for item in public),
        tuple(str(row["category"]) for row in examples),
        tuple(tuple(row["facts"]) for row in examples),
    )
    by_id = {item.sample_id: text for item, text in zip(public, markdown, strict=True)}
    carrier = run_document_ocr(public, lambda item: by_id[item.sample_id])
    return trusted_fact_score(
        state,
        carrier,
        lambda text, facts: _official_fact_outcomes(helper, text, facts),
    )


def eval_deepseek_document_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: DocumentOCRHelper,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError("M1-1 accepts only non-empty frozen olmOCR-Bench")
    markdown = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(
            prepare_deepseek_document_tensors(
                example, helper, case_input, device=device
            )
        )
        markdown.append(decode_markdown_tensor(forward_fn(ci)))
    result = _score(by_task[TASK], markdown, helper)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def isolated_deepseek_document_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    helper: DocumentOCRHelper,
    case_input: Mapping[str, Any],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    markdown = []
    for example in examples:
        tensors = prepare_deepseek_document_tensors(
            example, helper, case_input, device=device
        )
        output = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[{"max_bytes": MAX_MARKDOWN_BYTES}],
        )
        markdown.append(decode_markdown_tensor(output))
    result = _score(examples, markdown, helper)
    score = float(result["score"])
    return score, [{"task": TASK, "acc": score, **result}]


def prepare_deepseek_document_timing(
    *,
    scored_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    helper: DocumentOCRHelper,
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
        raise ValueError("M1-1 timing requires frozen document input")
    offset = 0 if timed_input_seed is None else int(timed_input_seed) % len(examples)

    def input_for(index: int) -> dict[str, Any]:
        ci = dict(case_input)
        ci.update(
            prepare_deepseek_document_tensors(
                examples[(offset + int(index)) % len(examples)],
                helper,
                case_input,
                device=device,
            )
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "document_generate"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "MAX_MARKDOWN_BYTES",
    "DocumentOCRHelper",
    "DeepSeekOCRInferModule",
    "build_deepseek_document_case_input",
    "load_deepseek_document_helper",
    "load_deepseek_document_examples",
    "deepseek_document_baseline",
    "make_deepseek_document_baseline_fn",
    "prepare_deepseek_document_tensors",
    "decode_markdown_tensor",
    "load_deepseek_document_self_check_examples",
    "prepare_deepseek_document_self_check_inputs",
    "score_deepseek_document_public_self_check",
    "DeepSeekDocumentPublicSelfCheckVerifier",
    "eval_deepseek_document_accuracy",
    "isolated_deepseek_document_accuracy",
    "prepare_deepseek_document_timing",
]
