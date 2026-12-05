# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Downstream-task scorers for the L3 real-task path.

Quality for real-task L3 is **downstream accuracy**, not tensor cosine. This module turns a
model forward into per-task accuracy and the **multi-task average** that the gate bounds
(a single zero-shot task is too noisy at small model scales).

Scoring conventions replicate EleutherAI's lm-evaluation-harness so baselines are
leaderboard-comparable:
  * per-choice score = SUM of continuation-token log-probs (context excluded), with the
    continuation prefixed by the ``target_delimiter`` (" "); boundary handled the lm-eval way
    (tokenize context+continuation together, split at len(tok(context))).
  * acc       = argmax over choices of the raw summed log-prob.
  * acc_norm  = argmax over choices of (summed log-prob / char length). (HellaSwag, ARC headline)
    NOTE: the normalizer is the CHARACTER length of the choice string (``len(choice)``), NOT
    bytes and NOT tokens — ``acc_bytes`` is a different metric and not used here.
The per-task normalization is carried in the recipe, not chosen globally.

Layering (mirrors scoring.py's torch-free/torch split so the math is testable without torch):
the **decision + aggregation layer is pure python** (``_mc_predict``, ``multi_task_average``);
the **forward+reduce layer needs torch** (``score_multiple_choice``).

``forward_fn`` is ``Callable[[LongTensor[b,s]], FloatTensor[b,s,V]]`` — one model forward over
a token batch. The L3 grader builds two such closures over the SAME live HF ``nn.Module`` (candidate
``run`` vs the baseline ``module(input_ids).logits``) so candidate and baseline share an identical
eval flow — the live-module pattern every L3 family uses.
"""

from __future__ import annotations

import re as _re
from typing import Any, Callable

from ..scoring import (
    relative_metric_error,
)  # re-exported; canonical def lives with the gate

__all__ = [
    "score_multiple_choice",
    "score_lambada_generation",
    "run_task",
    "multi_task_average",
    "relative_metric_error",
]


# --------------------------------------------------------------------------- #
# Pure decision + aggregation layer (torch-free)                              #
# --------------------------------------------------------------------------- #
def _mc_predict(
    cont_logprobs: list[float], char_lens: list[int], normalization: str
) -> int:
    """Index of the winning choice. ``acc`` uses raw summed log-prob; ``acc_norm`` divides by
    the choice's character length (lm-eval ``completion_len``). Ties resolve to the lowest
    index (numpy/argmax convention)."""
    if normalization == "acc_norm":
        scored = [lp / max(1, cl) for lp, cl in zip(cont_logprobs, char_lens)]
    elif normalization == "acc":
        scored = list(cont_logprobs)
    else:
        raise ValueError(
            f"unsupported normalization={normalization!r} (use 'acc' or 'acc_norm')"
        )
    best = 0
    for i in range(1, len(scored)):
        if scored[i] > scored[best]:
            best = i
    return best


def multi_task_average(per_task: list[dict[str, Any]]) -> float:
    """The GATE metric: mean of per-task ``acc`` over the gated tasks. Perplexity / any entry
    flagged ``secondary`` is excluded (reported, never gated). Empty -> 0.0."""
    accs = [e["acc"] for e in per_task if "acc" in e and not e.get("secondary")]
    if not accs:
        return 0.0
    return sum(accs) / len(accs)


# GSM8K answer extraction + exact-match (torch-free decision layer, like _mc_predict). Generation
# scoring parses the final number out of the model's free-text completion and compares it to the
# gold number.

_GSM8K_NUMBER_RE = _re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# The reference solutions end their answer with "#### <number>"; a well-behaved completion does too.
_GSM8K_HASH_RE = _re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")


def _extract_answer(text: str) -> str | None:
    """Parse the predicted final number from a generated GSM8K completion (torch-free).

    Small base models often DON'T emit EOS after their answer — they keep hallucinating fresh
    ``Question: ... Answer: ...`` pairs. So we first CUT the completion at the first fabricated
    ``Question:`` (everything after belongs to a made-up problem, not this answer), then:
      1. prefer the number after the FIRST ``#### N`` marker (the answer format the 8-shot prompt
         demonstrates), else
      2. fall back to the LAST number in the (cut) span (lm-eval flexible extraction).
    Commas are stripped and a redundant ``.0`` dropped so integer answers compare cleanly. Returns
    ``None`` if no number is present (an unparseable completion counts as wrong, not a crash)."""
    if not text:
        return None
    span = text.split("Question:")[0]  # drop any hallucinated follow-on problem
    hashed = _GSM8K_HASH_RE.search(span)
    raw = hashed.group(1) if hashed else None
    if raw is None:
        matches = _GSM8K_NUMBER_RE.findall(span)
        if not matches:
            return None
        raw = matches[-1]
    raw = raw.replace(",", "").rstrip(".")
    if raw in ("", "-", "."):
        return None
    if raw.endswith(".0"):
        raw = raw[:-2]
    return raw


def _gsm8k_correct(pred: str | None, gold: str) -> bool:
    """Exact-match of a parsed prediction against the gold number (torch-free). Compares as floats
    when both parse (so '5', '5.0', '5.00' all match gold '5'), else falls back to normalized
    string equality. ``None`` prediction is always wrong."""
    if pred is None:
        return False
    p, g = pred.strip(), str(gold).strip().replace(",", "")
    try:
        return float(p) == float(g)
    except (TypeError, ValueError):
        return p == g


# --------------------------------------------------------------------------- #
# Tokenization helpers                                                         #
# --------------------------------------------------------------------------- #
def _tok_encode(tokenizer, text: str) -> list[int]:
    """Encode without special tokens (explicitly, regardless of the tokenizer default)."""
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:  # a minimal/fake tokenizer without the kwarg
        return list(tokenizer.encode(text))


def _encode_pair(
    tokenizer, context: str, continuation: str
) -> tuple[list[int], list[int]]:
    """lm-eval ``_encode_pair``: tokenize context+continuation together and split at the
    context boundary so a token that merges across the boundary is attributed correctly. A
    trailing space on the context is moved onto the continuation first (lm-eval behavior)."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole_enc = _tok_encode(tokenizer, context + continuation)
    context_enc = _tok_encode(tokenizer, context)
    ctx_len = len(context_enc)
    return context_enc, whole_enc[ctx_len:]


# --------------------------------------------------------------------------- #
# Torch forward + reduce layer                                                 #
# --------------------------------------------------------------------------- #
def _pad_batch(seqs: list[list[int]], pad_id: int):
    """Right-pad to a rectangular Long tensor [n, S_max]. Right-padding is safe for a causal
    LM: real positions never attend to padding appended after them."""
    import torch

    s_max = max(len(s) for s in seqs)
    rows = [s + [pad_id] * (s_max - len(s)) for s in seqs]
    return torch.tensor(rows, dtype=torch.long)


def _summed_cont_logprob(
    logits, whole_ids: list[int], ctx_len: int, cont_len: int
) -> float:
    """Sum of log p(token_p | <p) over the continuation positions, for one sequence.

    logits[p] predicts token p+1, so continuation token at absolute position p
    (p in [ctx_len, ctx_len+cont_len)) is scored from logits[p-1]. ctx_len>=1 so p-1>=0.
    """
    import torch

    if cont_len == 0:
        return 0.0
    dev = logits.device  # targets/index must live on the logits device
    pred_pos = torch.arange(ctx_len - 1, ctx_len + cont_len - 1, device=dev)
    targets = torch.tensor(
        whole_ids[ctx_len : ctx_len + cont_len], dtype=torch.long, device=dev
    )
    logp = torch.log_softmax(logits[pred_pos].to(torch.float32), dim=-1)
    return float(logp.gather(-1, targets.unsqueeze(-1)).sum())


def reduce_multiple_choice(
    forward_fn: Callable[[Any], Any],
    examples: list[dict[str, Any]],
    tokenizer,
    *,
    pad_id: int = 0,
    delimiter: str = " ",
) -> list[dict[str, Any]]:
    """LABEL-FREE forward+reduce half of MC scoring (runs candidate-side / worker-side): per example,
    encode (context, delimiter+choice) for every choice — using ONLY the context + choice STRINGS, not
    the gold index — run ``forward_fn`` once over the packed batch, and reduce to per-choice summed
    continuation log-probs + char lens. Returns one dict per example
    ``{cont_logprobs:[float], char_lens:[int]}``. NO gold is read here."""
    stats: list[dict[str, Any]] = []
    for ex in examples:
        choices = ex["choices"]
        encoded = [
            _encode_pair(tokenizer, ex["context"], delimiter + c) for c in choices
        ]
        wholes = [ctx + cont for ctx, cont in encoded]
        batch = _pad_batch(wholes, pad_id)
        logits = forward_fn(batch)  # [n_choices, S_max, V]
        cont_logprobs, char_lens = [], []
        for i, (ctx_enc, cont_enc) in enumerate(encoded):
            cont_logprobs.append(
                _summed_cont_logprob(logits[i], wholes[i], len(ctx_enc), len(cont_enc))
            )
            char_lens.append(len(choices[i]))
        stats.append({"cont_logprobs": cont_logprobs, "char_lens": char_lens})
    return stats


def compare_multiple_choice(
    stats: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    *,
    normalization: str,
) -> dict[str, Any]:
    """TRUSTED compare-only half of MC scoring (evaluator-side): given the label-free per-example
    ``stats`` (cont_logprobs + char_lens) and the examples' GOLD indices, pick the winner under
    ``normalization`` and compute accuracy. Labels never leave this side.

    As an evaluator TRUST BOUNDARY this STRICTLY validates the candidate-produced ``stats`` — a bad
    shape / count / non-finite value is a CANDIDATE contract failure (raised), never a silent
    truncation via ``zip`` (which would score a partial or mismatched set as if valid):
      * exactly one stat per example (no zip truncation);
      * each stat has ``cont_logprobs``/``char_lens`` lists of length == that example's #choices;
      * every logprob is a finite float."""
    import math

    if len(stats) != len(examples):
        raise ValueError(
            f"MC compare: got {len(stats)} candidate stats for {len(examples)} examples "
            "(count mismatch — candidate contract failure)"
        )
    correct: list[bool] = []
    for i, (st, ex) in enumerate(zip(stats, examples)):
        n_choices = len(ex["choices"])
        if (
            not isinstance(st, dict)
            or "cont_logprobs" not in st
            or "char_lens" not in st
        ):
            raise ValueError(
                f"MC compare: stat {i} missing cont_logprobs/char_lens: {st!r}"
            )
        lp, cl = st["cont_logprobs"], st["char_lens"]
        if not isinstance(lp, list) or not isinstance(cl, list):
            raise ValueError(
                f"MC compare: stat {i} cont_logprobs/char_lens must be lists: {st!r}"
            )
        if len(lp) != n_choices or len(cl) != n_choices:
            raise ValueError(
                f"MC compare: stat {i} has {len(lp)} logprobs / {len(cl)} char_lens for {n_choices} "
                "choices (candidate returned the wrong number of per-choice scores)"
            )
        # float only (bool is a subclass of int -> reject explicitly); finite.
        if not all(isinstance(v, float) and math.isfinite(v) for v in lp):
            raise ValueError(
                f"MC compare: stat {i} continuation log-probs must be finite floats: {lp!r}"
            )
        # char_lens come from the untrusted worker too: each must be a POSITIVE int (bool is not an int
        # here — reject True/False), so the acc_norm division by char length is well-defined.
        if not all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in cl
        ):
            raise ValueError(
                f"MC compare: stat {i} char_lens must be positive ints, got {cl!r}"
            )
        pred = _mc_predict(list(lp), list(cl), normalization)
        correct.append(pred == int(ex["gold"]))
    n = len(correct)
    n_correct = sum(1 for c in correct if c)
    return {
        "acc": (n_correct / n if n else 0.0),
        "n": n,
        "correct": n_correct,
        "per_example": correct,
    }


def score_multiple_choice(
    forward_fn: Callable[[Any], Any],
    examples: list[dict[str, Any]],
    tokenizer,
    *,
    normalization: str,
    pad_id: int = 0,
    delimiter: str = " ",
) -> dict[str, Any]:
    """Multiple-choice accuracy. Each example: ``{context, choices:[str], gold:int}``.

    Thin wrapper: ``reduce_multiple_choice`` (label-free forward+reduce) then ``compare_multiple_choice``
    (gold compare). The in-process baseline path and the label-isolated worker path share the SAME
    ``compare_multiple_choice`` so the metric semantics never fork."""
    stats = reduce_multiple_choice(
        forward_fn, examples, tokenizer, pad_id=pad_id, delimiter=delimiter
    )
    return compare_multiple_choice(stats, examples, normalization=normalization)


_LAMBADA_PUNCT = ".,!?;:'\")(“”’‘…"


def _extract_last_word(text: str) -> str | None:
    """Parse the predicted last word from a generated LAMBADA completion (torch-free).

    LAMBADA asks the model to produce the passage's final word; a greedy ``.generate`` continuation
    starts with that word (possibly followed by more text the model kept hallucinating). We take the
    FIRST whitespace-delimited token of the completion and normalize it: strip surrounding
    punctuation and lowercase (lm-eval compares the target word case-insensitively after the leading
    space is dropped). Returns ``None`` for an empty completion (counts as wrong, not a crash)."""
    if not text:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    first = stripped.split()[0]
    normed = first.strip(_LAMBADA_PUNCT).lower()
    return normed or None


def _lambada_correct(pred: str | None, gold: str) -> bool:
    """Exact-match of a parsed last-word prediction against the gold word (torch-free), using the
    same normalization as :func:`_extract_last_word` on the gold side. ``None`` is always wrong."""
    if pred is None:
        return False
    g = str(gold).strip().strip(_LAMBADA_PUNCT).lower()
    return pred == g


def score_lambada_generation(
    generate_fn: Callable[[list[dict[str, Any]]], list[str]],
    examples: list[dict[str, Any]],
    *,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Exact-match accuracy for LAMBADA as a GENERATION task.

    ``generate_fn(batch_examples) -> list[str]`` owns the
    prompt-build (here the prompt is just the context) + ``module.generate`` + decode, returning one
    completion string per example. Each example: ``{context, target}``. We take the first word of the
    completion (``_extract_last_word``) and exact-match it against the gold last word
    (``_lambada_correct``), both torch-free. Returns ``{acc, n, correct, per_example:[bool]}`` — the
    SAME shape as every other scorer, so ``multi_task_average`` and the gate reuse it unchanged.

    NB: the model must free-run the exact word, so absolute numbers differ from lm-eval's
    log-prob ``lambada_openai acc``."""
    correct: list[bool] = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        completions = generate_fn(batch)
        if len(completions) != len(batch):
            raise ValueError(
                f"generate_fn returned {len(completions)} completions for {len(batch)} examples"
            )
        for ex, text in zip(batch, completions):
            correct.append(_lambada_correct(_extract_last_word(text), ex["target"]))
    n = len(correct)
    n_correct = sum(1 for c in correct if c)
    return {
        "acc": (n_correct / n if n else 0.0),
        "n": n,
        "correct": n_correct,
        "per_example": correct,
    }


_MC_TASKS = {"hellaswag", "arc_challenge"}
_GENERATION_TASKS = {"lambada_generation"}


def run_task(
    task: str,
    forward_fn: Callable[[Any], Any],
    examples: list[dict[str, Any]],
    tokenizer,
    *,
    normalization: str = "acc_norm",
    **kw: Any,
) -> dict[str, Any]:
    """Dispatch one task to its scorer; stamps ``{"task": task}`` on the result. ``normalization``
    (per-task, from the recipe) applies to multiple-choice tasks only."""
    if task in _MC_TASKS:
        out = score_multiple_choice(
            forward_fn, examples, tokenizer, normalization=normalization
        )
    elif task in _GENERATION_TASKS:
        # forward_fn is the ``generate_fn`` closure (prompt-build + module.generate + decode of an
        # example mini-batch -> list[str]); tokenizer is unused (decode happens inside the closure).
        out = score_lambada_generation(
            forward_fn, examples, batch_size=kw.get("batch_size", 16)
        )
    else:
        raise ValueError(f"unknown eval task {task!r}")
    return {"task": task, **out}
