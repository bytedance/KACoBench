# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared label-isolated runtime for frozen text-generation L3 tasks.

The trusted process verifies and reads the external data leaves, builds one public
prompt at a time, and retains references in :class:`TrustedTextState`.  A model
worker receives only ``PublicTextInput`` plus the public generation recipe and
returns text.  Text crosses the boundary as a strict JSON primitive carrier;
all normalization and scoring happen in the trusted reducer.

This module deliberately contains no checkpoint stub.  Tests may inject a
controlled ``generate(prompt, generation)`` callable, while the production
orchestrator supplies the real checkpoint-backed callable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import string
from typing import Any, Callable, Mapping, Sequence

from kacobench import asset_paths


class FrozenTextError(ValueError):
    """A frozen asset, worker payload, or trusted score violates the contract."""


@dataclass(frozen=True)
class LeafBinding:
    relative_path: str
    rows: int


@dataclass(frozen=True)
class PublicTextInput:
    sample_id: str
    prompt: str


@dataclass(frozen=True)
class _TrustedTextReference:
    sample_id: str
    reference: Any


@dataclass(frozen=True)
class TrustedTextState:
    metric: str
    references: tuple[_TrustedTextReference, ...]


@dataclass(frozen=True)
class PreparedTextTask:
    public: tuple[PublicTextInput, ...]
    trusted: TrustedTextState


PromptBuilder = Callable[[Mapping[str, Any]], str]
ReferenceBuilder = Callable[[Mapping[str, Any]], Any]


def generation_quality_attention(case_input):
    """Use math SDPA for EXAONE and ERNIE prefill quality, never for timing."""
    from contextlib import nullcontext

    config_id = (case_input.get("model_config") or {}).get("config_id")
    if not (
        config_id == "exaone_4_1_2b"
        or (config_id == "ernie_4_5_0_3b" and case_input.get("phase") == "prefill")
    ):
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel(SDPBackend.MATH)


def _plain_str(value: Any, *, name: str, maximum: int = 2_000_000) -> str:
    if type(value) is not str or not value or len(value.encode("utf-8")) > maximum:
        raise FrozenTextError(f"{name} must be a non-empty bounded plain string")
    return value


def _prediction_str(value: Any, *, name: str, maximum: int = 2_000_000) -> str:
    """Validate generated text while preserving a legitimate immediate-EOS empty output."""
    if type(value) is not str or len(value.encode("utf-8")) > maximum:
        raise FrozenTextError(f"{name} must be a bounded plain string")
    return value


def _read_jsonl(root: Path, binding: LeafBinding) -> list[dict[str, Any]]:
    path = root / binding.relative_path
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise FrozenTextError(f"missing frozen leaf: {path}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(payload.splitlines(), 1):
        try:
            value = json.loads(raw)
        except Exception as exc:
            raise FrozenTextError(f"invalid JSONL row {line_number}: {path}") from exc
        if type(value) is not dict:
            raise FrozenTextError(f"JSONL row {line_number} must be an object: {path}")
        rows.append(value)
    if len(rows) != binding.rows:
        raise FrozenTextError(f"frozen leaf row-count mismatch: {path}")
    return rows


def prepare_split_task(
    root: Path,
    *,
    input_leaf: LeafBinding,
    reference_leaf: LeafBinding,
    id_key: str,
    metric: str,
    prompt_builder: PromptBuilder,
    reference_builder: ReferenceBuilder,
    trusted_builder: Callable[[Mapping[str, Any], Mapping[str, Any]], Any]
    | None = None,
    max_examples: int | None = None,
    skip_examples: int = 0,
) -> PreparedTextTask:
    """Verify both complete leaves, then expose only selected public prompts.

    Full-leaf verification precedes exclusion of public samples. The debug
    cap is applied to the remaining scoring rows, never to the public samples.
    """

    inputs = _read_jsonl(Path(root), input_leaf)
    references = _read_jsonl(Path(root), reference_leaf)
    if len(inputs) != len(references):
        raise FrozenTextError("input/reference leaf cardinality differs")
    from kacobench.inputs.l3.public_panel import (
        HUMANEVAL_PUBLIC_START,
        HUMANEVAL_PUBLIC_COUNT,
    )

    excluded = (
        range(HUMANEVAL_PUBLIC_START, HUMANEVAL_PUBLIC_START + HUMANEVAL_PUBLIC_COUNT)
        if metric == "humaneval_pass_at_1"
        else ()
    )
    scoring_indices = [
        i for i in range(skip_examples, len(inputs)) if i not in excluded
    ]
    available = len(scoring_indices)
    cap = available if max_examples is None else max_examples
    if type(cap) is not int or cap < 1 or cap > available:
        raise FrozenTextError("max_examples is outside the frozen panel")
    selected_indices = set(scoring_indices[:cap])
    public: list[PublicTextInput] = []
    trusted: list[_TrustedTextReference] = []
    seen: set[str] = set()
    for index, (input_row, reference_row) in enumerate(
        zip(inputs, references, strict=True)
    ):
        left = _plain_str(
            input_row.get(id_key), name=f"input[{index}].{id_key}", maximum=256
        )
        right = _plain_str(
            reference_row.get(id_key), name=f"reference[{index}].{id_key}", maximum=256
        )
        if left != right or left in seen:
            raise FrozenTextError("input/reference ids are misaligned or duplicated")
        seen.add(left)
        if index in selected_indices:
            public.append(
                PublicTextInput(
                    left, _plain_str(prompt_builder(input_row), name="prompt")
                )
            )
            reference = (
                trusted_builder(input_row, reference_row)
                if trusted_builder is not None
                else reference_builder(reference_row)
            )
            trusted.append(_TrustedTextReference(left, reference))
    return PreparedTextTask(tuple(public), TrustedTextState(metric, tuple(trusted)))


def prepare_combined_task(
    path: Path,
    *,
    rows: int,
    id_builder: Callable[[Mapping[str, Any], int], str],
    metric: str,
    prompt_builder: PromptBuilder,
    reference_builder: ReferenceBuilder,
    max_examples: int | None = None,
) -> PreparedTextTask:
    """Trusted-side split for a combined processed JSON array containing labels."""

    payload = Path(path).read_bytes()
    value = json.loads(payload)
    if (
        type(value) is not list
        or len(value) != rows
        or any(type(row) is not dict for row in value)
    ):
        raise FrozenTextError("combined frozen cache schema/row count differs")
    cap = rows if max_examples is None else max_examples
    if type(cap) is not int or cap < 1 or cap > rows:
        raise FrozenTextError("max_examples is outside the frozen panel")
    public: list[PublicTextInput] = []
    trusted: list[_TrustedTextReference] = []
    for index, row in enumerate(value[:cap]):
        sample_id = _plain_str(id_builder(row, index), name="sample_id", maximum=256)
        public.append(
            PublicTextInput(sample_id, _plain_str(prompt_builder(row), name="prompt"))
        )
        trusted.append(_TrustedTextReference(sample_id, reference_builder(row)))
    return PreparedTextTask(tuple(public), TrustedTextState(metric, tuple(trusted)))


def _parse_carrier(payload: bytes, expected_ids: Sequence[str]) -> tuple[str, ...]:
    if type(payload) is not bytes or len(payload) > 64 * 1024 * 1024:
        raise FrozenTextError("prediction carrier must be bounded bytes")
    try:
        rows = json.loads(payload)
    except Exception as exc:
        raise FrozenTextError("prediction carrier is not JSON") from exc
    if type(rows) is not list or len(rows) != len(expected_ids):
        raise FrozenTextError("prediction carrier cardinality differs")
    outputs: list[str] = []
    for expected, row in zip(expected_ids, rows, strict=True):
        if type(row) is not dict or set(row) != {"sample_id", "text"}:
            raise FrozenTextError("prediction row schema differs")
        if type(row["sample_id"]) is not str or row["sample_id"] != expected:
            raise FrozenTextError("prediction ids are misaligned")
        outputs.append(_prediction_str(row["text"], name="prediction text"))
    return tuple(outputs)


# Answer scoring follows normalize_answer and f1_score in
# hotpotqa/hotpot/hotpot_evaluate_v1.py,
# revision 3635853403a8735609ee997664e1528f4480762a (Apache-2.0).
# Copyright 2018 Zhilin Yang, Peng Qi, Saizheng Zhang
# Upstream identifies SQuAD as the evaluation script's origin. The normalization
# adaptation also retains attribution to rajpurkar/SQuAD-explorer/evaluate-v2.0.py,
# revision eee5fdbf62f8613a7812b03419e6b29617b74fd1 (MIT):
# Copyright (c) 2020 Pranav Rajpurkar
# Modified for KACoBench: precompiled article regex, typed private helpers and
# only the float answer-F1 component, keeping official special-answer handling.
# See THIRD_PARTY_LICENSES/HotpotQA.txt, THIRD_PARTY_LICENSES/SQuAD.txt
# and THIRD_PARTY_NOTICES.md for the source chain and licenses.
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def _normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return _ARTICLE_RE.sub(" ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    def lower(value: str) -> str:
        return value.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))


def _token_f1(prediction: str, reference: str) -> float:
    from collections import Counter

    normalized_prediction = _normalize_answer(prediction)
    normalized_reference = _normalize_answer(reference)
    if normalized_prediction != normalized_reference and (
        normalized_prediction in ("yes", "no", "noanswer")
        or normalized_reference in ("yes", "no", "noanswer")
    ):
        return 0.0
    pred_toks = normalized_prediction.split()
    gold_toks = normalized_reference.split()
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def generation_prompt(example: Mapping[str, Any], tokenizer: Any) -> str:
    """Render the model-facing prompt; HumanEval's reference stays untouched."""

    prompt = example["prompt"]
    if example.get("metric") != "humaneval_pass_at_1":
        return prompt
    return tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    "Complete the following Python function. Return only the complete Python code.\n\n"
                    + prompt
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _humaneval_program(prediction: str) -> str:
    """Accept a complete Python program, either plain or in a Markdown fence."""

    fenced = re.search(r"```(?:python)?[ \t]*\n(.*?)```", prediction, re.DOTALL)
    return (fenced.group(1) if fenced else prediction).strip()


def trusted_reduce_text(
    state: TrustedTextState, payload: bytes
) -> dict[str, float | int | str]:
    """Trusted aggregate-only scorer for the supported text metrics."""

    if type(state) is not TrustedTextState or not state.references:
        raise FrozenTextError("trusted state has an invalid type or is empty")
    ids = [row.sample_id for row in state.references]
    predictions = _parse_carrier(payload, ids)
    references = [row.reference for row in state.references]
    metric = state.metric
    per_item: list[float]
    if metric == "hotpotqa_token_f1":
        per_item = [
            _token_f1(pred, str(gold))
            for pred, gold in zip(predictions, references, strict=True)
        ]
    elif metric == "gsm8k_normalized_exact_match":
        from kacobench.evaluation.l3.eval_tasks import _extract_answer, _gsm8k_correct

        per_item = [
            float(_gsm8k_correct(_extract_answer(pred), str(gold)))
            for pred, gold in zip(predictions, references, strict=True)
        ]
    elif metric == "chrf++":
        try:
            from sacrebleu.metrics import CHRF
        except ImportError as exc:
            raise FrozenTextError("chrf++ requires sacrebleu==2.5.1") from exc
        score = (
            CHRF(char_order=6, word_order=2, beta=2)
            .corpus_score(list(predictions), [list(map(str, references))])
            .score
            / 100.0
        )
        per_item = [float(score)]
    elif metric == "rouge_lsum":
        try:
            from rouge_score.rouge_scorer import RougeScorer
        except ImportError as exc:
            raise FrozenTextError("rouge_lsum requires rouge-score==0.1.2") from exc
        # The frozen CNN/DailyMail references preserve LF sentence boundaries,
        # so use rouge-score's newline-aware path and require no mutable NLTK
        # punkt download at evaluation time.
        scorer = RougeScorer(["rougeLsum"], use_stemmer=True, split_summaries=False)
        per_item = [
            scorer.score(str(gold), pred)["rougeLsum"].fmeasure
            for pred, gold in zip(predictions, references, strict=True)
        ]
    elif metric == "humaneval_pass_at_1":
        from kacobench.evaluation.l3.vendored_humaneval_execution import (
            check_correctness,
        )

        per_item = []
        for prediction, problem in zip(predictions, references, strict=True):
            if type(problem) is not dict or set(problem) != {
                "task_id",
                "prompt",
                "test",
                "entry_point",
            }:
                raise FrozenTextError("trusted HumanEval problem schema differs")
            # Keep the official prompt's imports/helper functions. The complete
            # response starts at top level and defines the target function,
            # replacing the prompt's docstring-only function skeleton.
            result = check_correctness(
                problem,
                "\n" + _humaneval_program(prediction),
                timeout=3.0,
            )
            per_item.append(float(result["passed"]))
    elif metric == "ifeval_prompt_level_strict_accuracy":
        from kacobench.evaluation.l3.official_ifeval import strict_prompt_followed

        per_item = [
            float(strict_prompt_followed(problem, prediction))
            for prediction, problem in zip(predictions, references, strict=True)
        ]
    else:
        raise FrozenTextError(f"unsupported trusted text metric: {metric}")
    mean = sum(per_item) / len(per_item)
    if not 0.0 <= mean <= 1.0:
        raise FrozenTextError("trusted score is outside [0,1]")
    return {"metric": metric, "score": float(mean), "count": len(state.references)}


def prompt_lambada(row: Mapping[str, Any]) -> str:
    return _plain_str(row.get("context"), name="LAMBADA context")


def prompt_hotpotqa(row: Mapping[str, Any]) -> str:
    question = _plain_str(row.get("question"), name="HotpotQA question")
    context = row.get("context")
    if (
        type(context) is not dict
        or type(context.get("title")) is not list
        or type(context.get("sentences")) is not list
    ):
        raise FrozenTextError("HotpotQA context schema differs")
    blocks: list[str] = []
    for title, sentences in zip(context["title"], context["sentences"], strict=True):
        if (
            type(title) is not str
            or type(sentences) is not list
            or any(type(s) is not str for s in sentences)
        ):
            raise FrozenTextError("HotpotQA context members differ")
        blocks.append(f"[{title}] " + "".join(sentences))
    return (
        "Answer the question using only the supplied evidence.\nEvidence:\n"
        + "\n".join(blocks)
        + f"\nQuestion: {question}\nAnswer:"
    )


def prompt_ntrex(row: Mapping[str, Any]) -> str:
    source = _plain_str(row.get("source_text"), name="NTREX source")
    return f"Translate the following English text into Simplified Chinese.\nEnglish: {source}\nChinese:"


def prompt_cnndm(row: Mapping[str, Any]) -> str:
    article = _plain_str(row.get("article"), name="CNN/DailyMail article")
    return f"Summarize the following news article.\nArticle:\n{article}\nSummary:"


def prompt_gsm8k(row: Mapping[str, Any]) -> str:
    from kacobench.evaluation.l3.l3_eval import _gsm8k_prompt

    return _gsm8k_prompt(_plain_str(row.get("question"), name="GSM8K question"))


def prompt_humaneval(row: Mapping[str, Any]) -> str:
    return _plain_str(row.get("prompt"), name="HumanEval prompt")


def prompt_ifeval(row: Mapping[str, Any]) -> str:
    return _plain_str(row.get("prompt"), name="IFEval prompt")


_PROMPTS: dict[str, PromptBuilder] = {
    "lambada_context_v1": prompt_lambada,
    "hotpotqa_evidence_qa_v1": prompt_hotpotqa,
    "ntrex_eng_zho_instruction_v1": prompt_ntrex,
    "cnndm_instruction_v1": prompt_cnndm,
    "gsm8k_kaco_8shot_v1": prompt_gsm8k,
    "humaneval_official_prompt_v1": prompt_humaneval,
    "ifeval_official_raw_prompt_v1": prompt_ifeval,
}


def prepare_from_meta(
    meta: Mapping[str, Any], data_root: Path, *, max_examples: int | None = None
) -> PreparedTextTask:
    """Build the trusted/public split from a case ``eval.text_runtime`` block."""

    if type(meta) is not dict:
        raise FrozenTextError("case meta must be an exact mapping")
    runtime = (meta.get("eval") or {}).get("text_runtime") or {}
    if type(runtime) is not dict:
        raise FrozenTextError("eval.text_runtime must be an exact mapping")
    try:
        prompt = _PROMPTS[runtime["prompt_id"]]
    except (KeyError, TypeError) as exc:
        raise FrozenTextError("unknown or missing frozen prompt_id") from exc
    metric = _plain_str(runtime.get("metric"), name="text_runtime.metric", maximum=128)
    reference_field = _plain_str(
        runtime.get("reference_field"), name="text_runtime.reference_field", maximum=128
    )
    asset_subdir = _plain_str(
        runtime.get("asset_subdir"), name="text_runtime.asset_subdir", maximum=512
    )
    root = Path(data_root) / asset_subdir
    if "combined_leaf" in runtime:
        leaf = runtime["combined_leaf"]
        if type(leaf) is not dict:
            raise FrozenTextError("combined_leaf must be a mapping")
        id_prefix = _plain_str(
            runtime.get("id_prefix"), name="text_runtime.id_prefix", maximum=64
        )
        return prepare_combined_task(
            root / leaf["relative_path"],
            rows=leaf["rows"],
            id_builder=lambda _row, index: f"{id_prefix}_{index:06d}",
            metric=metric,
            prompt_builder=prompt,
            reference_builder=lambda row: row[reference_field],
            max_examples=max_examples,
        )
    input_leaf = runtime.get("input_leaf")
    reference_leaf = runtime.get("reference_leaf")
    if type(input_leaf) is not dict or type(reference_leaf) is not dict:
        raise FrozenTextError("split text runtime requires both leaf mappings")
    trusted_builder = None
    if metric == "humaneval_pass_at_1":
        trusted_builder = lambda input_row, reference_row: {
            "task_id": input_row[runtime["id_key"]],
            "prompt": input_row["prompt"],
            "test": reference_row["test"],
            "entry_point": reference_row["entry_point"],
        }
    elif metric == "ifeval_prompt_level_strict_accuracy":
        trusted_builder = lambda input_row, reference_row: {
            "prompt": input_row["prompt"],
            "instruction_id_list": reference_row["instruction_id_list"],
            "kwargs": reference_row["kwargs"],
        }
    from kacobench.inputs.l3.public_panel import LAMBADA_PUBLIC_COUNT

    return prepare_split_task(
        root,
        input_leaf=LeafBinding(**input_leaf),
        reference_leaf=LeafBinding(**reference_leaf),
        id_key=_plain_str(
            runtime.get("id_key"), name="text_runtime.id_key", maximum=128
        ),
        metric=metric,
        prompt_builder=prompt,
        reference_builder=lambda row: row[reference_field],
        trusted_builder=trusted_builder,
        max_examples=max_examples,
        skip_examples=LAMBADA_PUBLIC_COUNT
        if runtime["prompt_id"] == "lambada_context_v1"
        else 0,
    )


def load_eval_examples_from_meta(
    meta: Mapping[str, Any], *, max_examples: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Trusted evaluator loader used by the unified L3 dispatch path.

    References are present only in the evaluator-owned example objects.  The
    isolated driver converts each row to prompt token tensors before contacting
    the worker.
    """

    root = asset_paths.dataset_cache()
    prepared = prepare_from_meta(meta, root, max_examples=max_examples)
    examples = [
        {
            "sample_id": public.sample_id,
            "prompt": public.prompt,
            "reference": trusted.reference,
            "metric": prepared.trusted.metric,
        }
        for public, trusted in zip(
            prepared.public, prepared.trusted.references, strict=True
        )
    ]
    return {"frozen_text_generation": examples}


def load_lambada_generation_examples_from_meta(
    meta: Mapping[str, Any], *, max_examples: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Adapt the frozen split leaves to the established LAMBADA production ABI.

    The trusted evaluator verifies both complete leaves before applying the
    debug slice.  Only ``context`` is later tokenized and shipped to the
    candidate worker; ``target`` remains in the evaluator for the existing
    normalized exact-match reducer.
    """

    root = asset_paths.dataset_cache()
    prepared = prepare_from_meta(meta, root, max_examples=max_examples)
    if prepared.trusted.metric != "lambada_normalized_exact_match":
        raise FrozenTextError(
            "LAMBADA production route requires its frozen normalized exact-match metric"
        )
    examples = [
        {"context": public.prompt, "target": trusted.reference}
        for public, trusted in zip(
            prepared.public, prepared.trusted.references, strict=True
        )
    ]
    return {"lambada_generation": examples}
