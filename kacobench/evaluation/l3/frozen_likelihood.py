# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Trusted-data runtimes for frozen causal likelihood L3 tasks.

The evaluator owns external text and labels.  A worker receives one current
unlabelled model input at a time and returns only bounded scalar primitives.
Tests inject the model-forward callback; production supplies the exact
checkpoint-backed callback.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kacobench import asset_paths


class FrozenLikelihoodError(ValueError):
    """A frozen leaf, processor result, or primitive carrier is invalid."""


@dataclass(frozen=True)
class TrustedLabels:
    sample_ids: tuple[str, ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class TrustedPerplexity:
    sample_ids: tuple[str, ...]


def _decode_rows(raw: bytes, *, rows: int, json_array: bool) -> Any:
    if json_array:
        value = json.loads(raw)
        if type(value) is not list:
            raise FrozenLikelihoodError("combined frozen cache must be a JSON array")
    else:
        value = [json.loads(line) for line in raw.splitlines()]
    if len(value) != rows or any(type(row) is not dict for row in value):
        raise FrozenLikelihoodError("frozen leaf row count/schema mismatch")
    return value


def trusted_reduce_accuracy(state: TrustedLabels, carrier: bytes) -> dict[str, Any]:
    rows = json.loads(carrier)
    if (
        type(state) is not TrustedLabels
        or type(rows) is not list
        or len(rows) != len(state.labels)
    ):
        raise FrozenLikelihoodError("label carrier cardinality mismatch")
    correct = 0
    for sample_id, gold, row in zip(state.sample_ids, state.labels, rows, strict=True):
        if type(row) is not dict or set(row) != {"sample_id", "loglikelihoods"}:
            raise FrozenLikelihoodError("label carrier schema mismatch")
        scores = row["loglikelihoods"]
        if (
            row["sample_id"] != sample_id
            or type(scores) is not list
            or len(scores) != 2
        ):
            raise FrozenLikelihoodError("label carrier identity/shape mismatch")
        if any(
            type(x) not in {int, float} or not math.isfinite(float(x)) for x in scores
        ):
            raise FrozenLikelihoodError("label carrier score mismatch")
        correct += int(
            max(range(2), key=lambda index: (float(scores[index]), -index)) == gold
        )
    return {
        "metric": "accuracy",
        "score": correct / len(rows),
        "correct": correct,
        "count": len(rows),
    }


def trusted_reduce_perplexity(
    state: TrustedPerplexity, carrier: bytes
) -> dict[str, Any]:
    rows = json.loads(carrier)
    if (
        type(state) is not TrustedPerplexity
        or type(rows) is not list
        or len(rows) != len(state.sample_ids)
    ):
        raise FrozenLikelihoodError("perplexity carrier cardinality mismatch")
    total_nll, total_tokens = 0.0, 0
    for sample_id, row in zip(state.sample_ids, rows, strict=True):
        if type(row) is not dict or set(row) != {"sample_id", "nll", "tokens"}:
            raise FrozenLikelihoodError("perplexity carrier schema mismatch")
        if row["sample_id"] != sample_id:
            raise FrozenLikelihoodError("perplexity carrier ids are misaligned")
        nll, count = row["nll"], row["tokens"]
        if (
            type(nll) not in {int, float}
            or not math.isfinite(float(nll))
            or float(nll) < 0
        ):
            raise FrozenLikelihoodError("perplexity NLL is invalid")
        if type(count) is not int or isinstance(count, bool) or count < 1:
            raise FrozenLikelihoodError("perplexity token count is invalid")
        total_nll += float(nll)
        total_tokens += count
    return {
        "metric": "continuation_perplexity",
        "score": math.exp(total_nll / total_tokens),
        "nll": total_nll,
        "tokens": total_tokens,
    }


def _dataset_root() -> Path:

    return asset_paths.dataset_cache()


def _resolve_dataset_leaf(relative_path: str) -> Path:
    relative = Path(relative_path)
    prefix = Path("assets/datasets")
    try:
        suffix = relative.relative_to(prefix)
    except ValueError:
        suffix = relative
    return _dataset_root() / suffix


def load_eval_examples_from_meta(
    meta: Mapping[str, Any], *, max_examples: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Load a frozen likelihood panel for the unified trusted evaluator.

    Raw labels/continuations remain in evaluator-owned example objects.  The
    isolated driver below converts only the current example to opaque token ids
    plus continuation offsets before contacting the candidate worker.
    """

    slot = meta.get("slot")
    if slot == "T5":
        leaf = meta["eval"]["dataset_cache"]
        leaf_path = _resolve_dataset_leaf(leaf["relative_path"])
        raw_leaf = leaf_path.read_bytes()
        rows = _decode_rows(
            raw_leaf,
            rows=leaf["rows"],
            json_array=True,
        )
        cap = len(rows) if max_examples is None else int(max_examples)
        if not 1 <= cap <= len(rows):
            raise FrozenLikelihoodError(
                "max_examples is outside the frozen SST-2 panel"
            )
        examples = []
        verbalizers = tuple((meta.get("eval") or {})["protocol"]["verbalizers"])
        for index, row in enumerate(rows[:cap]):
            if set(row) != {"task", "text", "label"} or row["task"] != "sst2":
                raise FrozenLikelihoodError("SST-2 row schema/task mismatch")
            examples.append(
                {
                    "kind": "label_likelihood",
                    "sample_id": f"sst2-validation-{index:04d}",
                    "prompt": f"Review: {row['text']}\nSentiment:",
                    "verbalizers": verbalizers,
                    "label": int(row["label"]),
                }
            )
        return {"sst2_frozen_likelihood": examples}

    if slot == "B3":
        asset = (meta.get("eval") or {}).get("dataset_asset") or {}
        root = _dataset_root() / str(asset["dataset_key"])
        selected = asset
        inputs = _decode_rows(
            (root / selected["input"]["relative_path"]).read_bytes(),
            rows=selected["input"]["rows"],
            json_array=False,
        )
        references = _decode_rows(
            (root / selected["reference"]["relative_path"]).read_bytes(),
            rows=selected["reference"]["rows"],
            json_array=False,
        )
        cap = len(inputs) if max_examples is None else int(max_examples)
        if not 1 <= cap <= len(inputs):
            raise FrozenLikelihoodError(
                "max_examples is outside the frozen protein panel"
            )
        examples = []
        for left, right in zip(inputs[:cap], references[:cap], strict=True):
            if set(left) != {"prefix", "row_id"} or set(right) != {
                "continuation",
                "row_id",
            }:
                raise FrozenLikelihoodError("protein leaf schema mismatch")
            if left["row_id"] != right["row_id"]:
                raise FrozenLikelihoodError("protein leaf identifiers are misaligned")
            examples.append(
                {
                    "kind": "teacher_forced_perplexity",
                    "sample_id": left["row_id"],
                    "prefix": left["prefix"],
                    "continuation": right["continuation"],
                }
            )
        return {"protein_continuation_perplexity": examples}

    raise FrozenLikelihoodError(f"unsupported frozen-likelihood slot: {slot!r}")


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def _encode_pair(
    tokenizer: Any, prefix: str, continuation: str
) -> tuple[list[int], list[int]]:
    whole = _encode_text(tokenizer, prefix + continuation)
    prefix_ids = _encode_text(tokenizer, prefix)
    if (
        not prefix_ids
        or whole[: len(prefix_ids)] != prefix_ids
        or len(whole) <= len(prefix_ids)
    ):
        raise FrozenLikelihoodError("tokenizer continuation boundary parity failed")
    return prefix_ids, whole


def _forward_loglikelihoods(
    forward_fn: Callable[[Mapping[str, Any]], Any],
    case_input: Mapping[str, Any],
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    *,
    device: str,
) -> list[float]:
    import torch
    from kacobench.evaluation.l3.eval_tasks import _summed_cont_logprob

    encoded = [
        _encode_pair(tokenizer, prefix, continuation) for prefix, continuation in pairs
    ]
    wholes = [whole for _prefix_ids, whole in encoded]
    width = max(len(row) for row in wholes)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    batch = torch.tensor(
        [row + [int(pad_id)] * (width - len(row)) for row in wholes],
        dtype=torch.long,
        device=device,
    )
    ci = dict(case_input)
    ci["input_ids"] = batch
    with torch.no_grad():
        logits = forward_fn(ci)
    return [
        _summed_cont_logprob(
            logits[index], whole, len(prefix_ids), len(whole) - len(prefix_ids)
        )
        for index, (prefix_ids, whole) in enumerate(encoded)
    ]


def _single_token_label_loglikelihoods(
    forward_fn: Callable[[Mapping[str, Any]], Any],
    case_input: Mapping[str, Any],
    tokenizer: Any,
    prompt: str,
    verbalizers: Sequence[str],
    *,
    device: str,
) -> list[float]:
    """Score SST-2's two one-token labels from the prompt's final-position logits."""

    import torch

    prompt_ids = _encode_text(tokenizer, prompt)
    if not prompt_ids:
        raise FrozenLikelihoodError("SST-2 prompt tokenization is empty")
    label_ids = []
    for verbalizer in verbalizers:
        ids = _encode_text(tokenizer, verbalizer)
        if len(ids) != 1:
            raise FrozenLikelihoodError(
                "SST-2 label-likelihood requires one-token verbalizers"
            )
        label_ids.append(int(ids[0]))
    batch = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    ci = dict(case_input)
    ci["input_ids"] = batch
    with torch.no_grad():
        logits = forward_fn(ci)
    if (
        type(logits) is not torch.Tensor
        or logits.dim() != 3
        or tuple(logits.shape[:2]) not in {(1, 1), (1, len(prompt_ids))}
        or int(logits.shape[2]) != len(tokenizer)
        or not logits.dtype.is_floating_point
        or not bool(torch.isfinite(logits).all())
    ):
        raise FrozenLikelihoodError(
            "SST-2 candidate must return finite [1,1,V] last-position logits "
            "(full prompt logits are also accepted)"
        )
    scores = logits[0, -1].to(torch.float32).log_softmax(dim=-1)
    if any(token < 0 or token >= int(scores.shape[0]) for token in label_ids):
        raise FrozenLikelihoodError(
            "SST-2 verbalizer token is outside the output vocabulary"
        )
    return [float(scores[token].item()) for token in label_ids]


def prepare_sst2_public_self_check_inputs(
    case_input: Mapping[str, Any],
    tokenizer: Any,
    examples,
    *,
    device: str,
) -> tuple[dict[str, Any], ...]:
    """Tokenize the first three public train prompts without exposing labels."""

    import torch

    prepared = []
    for example in examples[:3]:
        ids = _encode_text(tokenizer, example["prompt"])
        if len(ids) < 2:
            raise FrozenLikelihoodError("SST-2 public prompt tokenization is too short")
        current = dict(case_input)
        current["input_ids"] = torch.tensor([ids], dtype=torch.long, device=device)
        prepared.append(current)
    return tuple(prepared)


def validate_sst2_label_logits(
    output: Any,
    prompt_length: int,
    vocabulary_size: int,
) -> None:
    """Validate the public last-position-logits ABI for one SST-2 prompt."""

    import torch

    if (
        type(output) is not torch.Tensor
        or output.dim() != 3
        or tuple(output.shape[:2]) != (1, 1)
        or int(output.shape[2]) != int(vocabulary_size)
        or not output.dtype.is_floating_point
        or not bool(torch.isfinite(output).all())
    ):
        raise FrozenLikelihoodError(
            "SST-2 forward() must return finite [1,1,V] last-position logits"
        )


def eval_frozen_likelihood_accuracy(
    forward_fn: Callable[[Mapping[str, Any]], Any],
    by_task: Mapping[str, list[dict[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    """In-process reference/candidate evaluator using the formal primitive carriers."""

    del normalization_by_task
    if set(by_task) == {"sst2_frozen_likelihood"}:
        examples = by_task["sst2_frozen_likelihood"]
        carrier_rows = []
        for row in examples:
            scores = _single_token_label_loglikelihoods(
                forward_fn,
                case_input,
                helper,
                row["prompt"],
                row["verbalizers"],
                device=device,
            )
            carrier_rows.append(
                {"sample_id": row["sample_id"], "loglikelihoods": scores}
            )
        carrier = json.dumps(
            carrier_rows, separators=(",", ":"), sort_keys=True
        ).encode()
        result = trusted_reduce_accuracy(
            TrustedLabels(
                tuple(row["sample_id"] for row in examples),
                tuple(int(row["label"]) for row in examples),
            ),
            carrier,
        )
        score = float(result["score"])
        return score, [{"task": "sst2_frozen_likelihood", "acc": score, **result}]

    if set(by_task) == {"protein_continuation_perplexity"}:
        examples = by_task["protein_continuation_perplexity"]
        carrier_rows = []
        for row in examples:
            prefix_ids, whole = _encode_pair(helper, row["prefix"], row["continuation"])
            loglikelihood = _forward_loglikelihoods(
                forward_fn,
                case_input,
                helper,
                [(row["prefix"], row["continuation"])],
                device=device,
            )[0]
            carrier_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "nll": -float(loglikelihood),
                    "tokens": len(whole) - len(prefix_ids),
                }
            )
        carrier = json.dumps(
            carrier_rows, separators=(",", ":"), sort_keys=True
        ).encode()
        result = trusted_reduce_perplexity(
            TrustedPerplexity(tuple(row["sample_id"] for row in examples)), carrier
        )
        perplexity = float(result["score"])
        if not math.isfinite(perplexity) or perplexity < 1.0:
            raise FrozenLikelihoodError(
                "continuation perplexity must be finite and at least one"
            )
        return perplexity, [
            {
                "task": "protein_continuation_perplexity",
                "acc": perplexity,
                "perplexity": result["score"],
                "nll": result["nll"],
                "tokens": result["tokens"],
            }
        ]

    raise FrozenLikelihoodError(
        f"unexpected frozen-likelihood tasks: {sorted(by_task)}"
    )


def isolated_frozen_likelihood_accuracy(
    proxy: Any,
    by_task: Mapping[str, list[dict[str, Any]]],
    tokenizer: Any,
    *,
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    """Worker forward/reduce plus evaluator-only carrier assembly and trusted scoring."""

    import torch

    def worker_scores(pairs: Sequence[tuple[str, str]]) -> list[float]:
        encoded = [
            _encode_pair(tokenizer, prefix, continuation)
            for prefix, continuation in pairs
        ]
        wholes = [whole for _prefix_ids, whole in encoded]
        width = max(len(row) for row in wholes)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0)
        batch = torch.tensor(
            [row + [int(pad_id)] * (width - len(row)) for row in wholes],
            dtype=torch.long,
            device=device,
        )
        rows = [
            {
                "whole_ids": whole,
                "ctx_len": len(prefix_ids),
                "cont_len": len(whole) - len(prefix_ids),
            }
            for prefix_ids, whole in encoded
        ]
        stat = proxy.run_accuracy(
            family="frozen_likelihood",
            case_input_tensors={"input_ids": batch},
            rows=rows,
        )
        values = stat.detach().to("cpu", dtype=torch.float64).reshape(-1).tolist()
        if len(values) != len(pairs) or any(
            not math.isfinite(float(x)) for x in values
        ):
            raise FrozenLikelihoodError(
                "worker likelihood carrier shape/value mismatch"
            )
        return [float(x) for x in values]

    def worker_label_scores(prompt: str, verbalizers: Sequence[str]) -> list[float]:
        prompt_ids = _encode_text(tokenizer, prompt)
        if not prompt_ids:
            raise FrozenLikelihoodError("SST-2 prompt tokenization is empty")
        label_token_ids = []
        for verbalizer in verbalizers:
            ids = _encode_text(tokenizer, verbalizer)
            if len(ids) != 1:
                raise FrozenLikelihoodError(
                    "SST-2 label-likelihood requires one-token verbalizers"
                )
            label_token_ids.append(int(ids[0]))
        batch = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        stat = proxy.run_accuracy(
            family="frozen_likelihood",
            case_input_tensors={"input_ids": batch},
            rows=[
                {
                    "label_token_ids": label_token_ids,
                    "expected_vocab_size": len(tokenizer),
                }
            ],
        )
        values = stat.detach().to("cpu", dtype=torch.float64).reshape(-1).tolist()
        if len(values) != len(verbalizers) or any(
            not math.isfinite(float(value)) for value in values
        ):
            raise FrozenLikelihoodError("worker label-likelihood carrier differs")
        return [float(value) for value in values]

    if set(by_task) == {"sst2_frozen_likelihood"}:
        examples = by_task["sst2_frozen_likelihood"]
        carrier_rows = [
            {
                "sample_id": row["sample_id"],
                "loglikelihoods": worker_label_scores(
                    row["prompt"], row["verbalizers"]
                ),
            }
            for row in examples
        ]
        carrier = json.dumps(
            carrier_rows, separators=(",", ":"), sort_keys=True
        ).encode()
        result = trusted_reduce_accuracy(
            TrustedLabels(
                tuple(row["sample_id"] for row in examples),
                tuple(int(row["label"]) for row in examples),
            ),
            carrier,
        )
        score = float(result["score"])
        return score, [{"task": "sst2_frozen_likelihood", "acc": score, **result}]

    if set(by_task) == {"protein_continuation_perplexity"}:
        examples = by_task["protein_continuation_perplexity"]
        carrier_rows = []
        for row in examples:
            prefix_ids, whole = _encode_pair(
                tokenizer, row["prefix"], row["continuation"]
            )
            loglikelihood = worker_scores([(row["prefix"], row["continuation"])])[0]
            carrier_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "nll": -loglikelihood,
                    "tokens": len(whole) - len(prefix_ids),
                }
            )
        carrier = json.dumps(
            carrier_rows, separators=(",", ":"), sort_keys=True
        ).encode()
        result = trusted_reduce_perplexity(
            TrustedPerplexity(tuple(row["sample_id"] for row in examples)), carrier
        )
        perplexity = float(result["score"])
        if not math.isfinite(perplexity) or perplexity < 1.0:
            raise FrozenLikelihoodError(
                "continuation perplexity must be finite and at least one"
            )
        return perplexity, [
            {
                "task": "protein_continuation_perplexity",
                "acc": perplexity,
                "perplexity": result["score"],
                "nll": result["nll"],
                "tokens": result["tokens"],
            }
        ]

    raise FrozenLikelihoodError(
        f"unexpected frozen-likelihood tasks: {sorted(by_task)}"
    )


__all__ = [
    "FrozenLikelihoodError",
    "TrustedLabels",
    "TrustedPerplexity",
    "trusted_reduce_accuracy",
    "trusted_reduce_perplexity",
    "load_eval_examples_from_meta",
    "eval_frozen_likelihood_accuracy",
    "isolated_frozen_likelihood_accuracy",
]
