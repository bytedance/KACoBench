# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Seeded generation timing prompts and task-specific text quality checks.

The evaluator builds distinct timing prompts from a per-run seed. OCR and video
self-checks use TimedTextQualityVerifier with their existing task scorers.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence


class GenerationVerificationError(RuntimeError):
    """The timed-output verifier could not be evaluated because its trusted baseline or wiring
    failed. Raised fail-loud by the caller; distinct from a candidate ``diverged`` verdict."""


def check_timed_generation_length(output: Any, case_input: Mapping[str, Any]) -> None:
    """Reject a timed generation call that produced fewer tokens than the fixed timing budget.

    Timing pins ``min_new_tokens`` to ``max_new_tokens`` so every timed call does the same work.
    A solution with its own decode loop may stop early (for example at EOS); its timing would then
    cover less work. Generation output is ``[batch, prompt + new]`` token ids. Only the shape is
    read, so the check adds no device synchronization.
    """
    budget = (case_input.get("gen_kwargs") or {}).get("min_new_tokens")
    prompt = case_input.get("input_ids")
    if budget is None or prompt is None or not hasattr(prompt, "shape"):
        return
    ids = getattr(output, "sequences", output)
    shape = getattr(ids, "shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError(
            "timed generation output must be [batch, prompt + new] token ids, got "
            f"{type(ids).__name__} with shape {shape}"
        )
    generated = int(shape[1]) - int(prompt.shape[-1])
    if generated < int(budget):
        raise ValueError(
            f"timed generation produced {generated} new tokens; timing requires {int(budget)} "
            "(min_new_tokens is set for timed calls; do not stop early)"
        )


class TimedTextQualityVerifier:
    """Compare variable-length timed text with a task's existing formal scorer."""

    def __init__(
        self,
        *,
        examples: Sequence[Mapping[str, Any]],
        timed_input_seed: int,
        max_relative_drop: float,
        higher_is_better: bool,
        decode: Callable[[Any], str],
        score: Callable[[Sequence[Mapping[str, Any]], Sequence[str]], float],
        method: str,
    ) -> None:
        if not examples:
            raise ValueError("timed text quality verification requires examples")
        if max_relative_drop < 0:
            raise ValueError("timed text quality threshold must be non-negative")
        self.examples = tuple(examples)
        self.offset = int(timed_input_seed) % len(self.examples)
        self.max_relative_drop = float(max_relative_drop)
        self.higher_is_better = higher_is_better
        self.decode = decode
        self.score = score
        self.method = str(method)
        self._baseline: dict[int, str] = {}
        self._candidate: dict[int, str] = {}
        self._verified = False
        self.diverged: dict[str, Any] | None = None
        self.summary: dict[str, Any] | None = None

    def stash_baseline(self, index: int, output: Any) -> None:
        try:
            self._baseline[int(index)] = self.decode(output)
        except Exception as exc:
            raise GenerationVerificationError(
                f"baseline timed text output could not be decoded: {exc!r}"
            ) from exc

    def check_candidate(self, index: int, output: Any) -> None:
        if self.diverged is not None:
            return
        try:
            self._candidate[int(index)] = self.decode(output)
        except Exception as exc:
            self.diverged = {
                "index": int(index),
                "reason": f"candidate timed text output is invalid: {exc!r}",
            }

    def verify(self, *, expected_count: int) -> None:
        from kacobench.evaluation.scoring import relative_metric_error

        if self._verified:
            return
        self._verified = True
        baseline_indices = set(self._baseline)
        candidate_indices = set(self._candidate)
        indices = sorted(baseline_indices & candidate_indices)
        if (
            self.diverged is not None
            or len(baseline_indices) != int(expected_count)
            or candidate_indices != baseline_indices
        ):
            if self.diverged is None:
                self.diverged = {
                    "reason": (
                        "timed text outputs are incomplete: "
                        f"baseline={len(baseline_indices)}, candidate={len(candidate_indices)}, "
                        f"expected={int(expected_count)}"
                    )
                }
            return

        rows = []
        for index in indices:
            row = dict(self.examples[(self.offset + index) % len(self.examples)])
            if isinstance(row.get("sample_id"), str):
                row["sample_id"] = f"timed-{index}-{row['sample_id']}"
            rows.append(row)
        try:
            baseline_score = float(
                self.score(rows, [self._baseline[index] for index in indices])
            )
            candidate_score = float(
                self.score(rows, [self._candidate[index] for index in indices])
            )
        except Exception as exc:
            raise GenerationVerificationError(
                f"formal timed text scoring failed: {exc!r}"
            ) from exc
        relative_error = relative_metric_error(
            baseline_score, candidate_score, higher_is_better=self.higher_is_better
        )
        input_dependent = len(set(self._baseline.values())) > 1
        self.summary = {
            "method": self.method,
            "timed_calls_checked": len(indices),
            "baseline_metric": baseline_score,
            "candidate_metric": candidate_score,
            "relative_metric_error": relative_error,
            "threshold": self.max_relative_drop,
            "input_dependent": input_dependent,
        }
        self._baseline.clear()
        self._candidate.clear()
        if relative_error > self.max_relative_drop:
            self.diverged = {
                **self.summary,
                "reason": (
                    f"timed task metric dropped by {relative_error:.3%} "
                    f"(allowed {self.max_relative_drop:.3%})"
                ),
            }


# --------------------------------------------------------------------------- #
# Layer 1: generative, secret-seeded, non-repeating timing prompts             #
# --------------------------------------------------------------------------- #
# The prompt SOURCE is a public generator ``generate_prompt(family, secret_seed, index)`` — the
# template + algorithm (this module, including the fragment banks and the name/number composition) are
# fully PUBLIC; security does not depend on hiding any of it. The ONLY secrets are (a) the official
# high-entropy ``secret_seed`` and (b) the prompts not yet sent. The seed COMPOSES new content (names
# built from syllables, numbers drawn from wide ranges), not merely a pick/order over a finite list, so
# the realized space is far too large to precompute in full without the seed (see the capacity estimate
# in ``_lambada_prompt``). The worker receives only the CURRENT
# prompt's tokenized ids/mask per repeat — never the seed and never a future prompt. (The generator CODE
# is public and importable; that is fine, because without the seed a candidate cannot know which prompts
# the evaluator will actually send.) Dev pins a fixed PUBLIC seed for reproducibility; official grading
# draws a fresh private seed.
def _seeded_int(secret_seed: int, *parts: int) -> int:
    """A deterministic keyed hash -> nonnegative int, from the secret seed + coordinate parts. Uses
    blake2b so distinct (seed, index, slot) tuples decorrelate; the seed genuinely changes content."""
    import hashlib

    h = hashlib.blake2b(digest_size=8)
    for v in (int(secret_seed), *(int(p) for p in parts)):
        h.update(
            v.to_bytes(8, "big", signed=False)
            if v >= 0
            else (v & ((1 << 64) - 1)).to_bytes(8, "big")
        )
    return int.from_bytes(h.digest(), "big")


def _pick(secret_seed: int, index: int, slot: int, options: list) -> object:
    return options[_seeded_int(secret_seed, index, slot) % len(options)]


# Syllable banks for COMPOSING names from the seed (not selecting from a fixed list). A composed name
# is 2-3 syllables, so the name space alone is |ONSET|*|NUCLEUS|*(|ONSET|*|NUCLEUS|)^{1..2} — tens of
# millions — and it is a genuinely NEW string per seed, not a pick from an enumerable list.
_SYL_ONSET = [
    "b",
    "d",
    "f",
    "g",
    "h",
    "j",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "z",
    "br",
    "cl",
    "dr",
    "fl",
    "gr",
    "kr",
    "pl",
    "st",
    "th",
    "tr",
]
_SYL_NUC = [
    "a",
    "e",
    "i",
    "o",
    "u",
    "ay",
    "ee",
    "ia",
    "oa",
    "en",
    "ar",
    "in",
    "el",
    "on",
]


def _compose_name(secret_seed: int, index: int, slot: int) -> str:
    # A composed name is 2 or 3 syllables; a syllable = |ONSET|*|NUCLEUS| = 26*14 = 364 forms. So the
    # name space is 364^2 + 364^3 ~= 4.8e7 distinct names — a genuinely NEW string per seed, not a pick
    # from an enumerable list.
    n_syl = 2 + (_seeded_int(secret_seed, index, slot, 900) % 2)  # 2 or 3 syllables
    parts = []
    for k in range(n_syl):
        on = _SYL_ONSET[
            _seeded_int(secret_seed, index, slot, 100 + 2 * k) % len(_SYL_ONSET)
        ]
        nu = _SYL_NUC[
            _seeded_int(secret_seed, index, slot, 101 + 2 * k) % len(_SYL_NUC)
        ]
        parts.append(on + nu)
    return "".join(parts).capitalize()


# LAMBADA fragment banks -> a passage ending mid-clause for single-word completion.
_LAMBADA_SETTINGS = [
    "The old lighthouse keeper climbed the spiral stairs every evening at dusk.",
    "The desert stretched for miles in every direction, dry and cracked beneath the burning sun.",
    "After the long winter, the first green shoots pushed up through the melting snow.",
    "The detective studied the muddy footprints leading away from the shattered window.",
    "The astronaut floated silently in the capsule, watching the blue planet turn below her.",
    "The blacksmith worked late into the night, sparks leaping from the glowing iron.",
    "The little sailboat drifted far from the harbor as the storm clouds gathered overhead.",
    "The librarian locked the tall oak doors and turned off the last of the reading lamps.",
    "The mountain village woke to the sound of bells echoing across the frozen valley.",
    "The gardener knelt among the roses, pulling weeds as the morning fog began to lift.",
    "The train rattled through the countryside, past fields of wheat bending in the wind.",
    "The young violinist tuned her strings behind the heavy velvet curtain of the concert hall.",
    "The fisherman hauled his nets aboard as the first grey light spread over the water.",
    "The clockmaker bent over his workbench, tiny brass gears scattered across the felt.",
    "The shepherd counted his flock twice as the last of the daylight faded from the hills.",
    "The baker slid the trays into the oven while the town outside still lay asleep.",
]
_LAMBADA_ACTIONS = [
    "More than anything else in the whole world, what they truly wanted was a",
    "As the hours slipped past, everyone in the room slowly began to",
    "She took a long, steadying breath, closed her eyes, and prepared to",
    "Without a single word between them, the two travelers turned and started to",
    "The crowd fell completely silent, waiting for the signal that would finally let them",
    "He reached deep into his worn leather bag and carefully pulled out a",
    "Step by careful step, the frightened child crept toward the edge of the",
    "By the time the sun had fully risen, the whole town had gathered to",
    "Nobody in the village could remember the last time they had seen such a",
    "For reasons she could not quite explain, her thoughts kept returning to the",
]
_LAMBADA_CONNECTORS = [
    "Then, quite unexpectedly,",
    "In that quiet moment,",
    "Just before nightfall,",
    "Against all their hopes,",
    "As the wind picked up,",
    "Somewhere in the distance,",
]


def _lambada_prompt(secret_seed: int, index: int) -> str:
    # A seed-COMPOSED protagonist name + a seed-derived count are woven into the passage. Capacity
    # (order-of-magnitude): name ~4.8e7 * n 400 * settings 16 * connectors 6 * actions 10 ~= 1.8e13
    # realized passages — enough to prevent full precomputation, not a cryptographic-hardness claim.
    who = _compose_name(secret_seed, index, 10)
    n = 2 + _seeded_int(secret_seed, index, 11) % 400  # 2..401 (wide)
    setting = _pick(secret_seed, index, 0, _LAMBADA_SETTINGS)
    connector = _pick(secret_seed, index, 1, _LAMBADA_CONNECTORS)
    action = _pick(secret_seed, index, 2, _LAMBADA_ACTIONS)
    return f"{setting} {who} had waited {n} long days for this. {connector} {action}"


def generate_prompt(family: str, secret_seed: int, index: int) -> str:
    """Public generator: the ``index``-th timing prompt for ``family`` under ``secret_seed``. Template +
    algorithm are public; the private high-entropy ``secret_seed`` GENERATES new content — it composes
    names from syllables (~4.8e7 forms) and draws numbers from wide ranges, so the realized prompt space
    is ~1.8e13 (LAMBADA-style prompts) — large enough that a candidate cannot precompute the whole
    space in __init__(), though this is a capacity argument, NOT a claim of cryptographic hardness or of
    proven unenumerability. Deterministic given (seed, index) — dev pins a public seed; official uses a
    fresh private one."""
    if family == "lambada_generation":
        return _lambada_prompt(secret_seed, index)
    if family == "frozen_text_generation":
        return _lambada_prompt(secret_seed, index)
    raise ValueError(f"no generation timing-prompt generator for family {family!r}")


def build_generation_timing_stream(
    family: str, count: int, secret_seed: int | None
) -> list[str]:
    """Return ``count`` DISTINCT timing prompts for ``family``, generated from the private
    ``secret_seed`` via :func:`generate_prompt`. Index ``i`` maps to ``generate_prompt(family, seed, i)``;
    on the rare content collision (two indices hashing to the same fragments) we walk forward to the
    next distinct realized prompt, so the returned list is always all-distinct with NO modulo cycling.

    The seed changes prompt CONTENT (not just order), so there is no finite pool ceiling to exhaust —
    ``count`` = ``n_warmup + n_repeat`` (CLI may raise it) is always satisfiable. ``secret_seed=None``
    uses a fixed PUBLIC dev seed for reproducibility; official grading passes a fresh private seed."""
    seed = _DEV_PUBLIC_SEED if secret_seed is None else int(secret_seed)
    out: list[str] = []
    seen: set[str] = set()
    probe = 0
    # generous bound: distinct realized prompts are dense, but cap probing so a degenerate family can't
    # loop forever (fail loud instead).
    max_probe = max(count * 64, 4096)
    while len(out) < count and probe < max_probe:
        p = generate_prompt(family, seed, probe)
        probe += 1
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    if len(out) < count:
        raise ValueError(
            f"generate_prompt({family!r}) produced only {len(out)} distinct prompts in {max_probe} "
            f"probes for count={count}; widen the fragment banks (do not recycle)."
        )
    return out


# Fixed PUBLIC seed for dev reproducibility (official grading overrides with a fresh private seed).
_DEV_PUBLIC_SEED = 0xC0FFEE
