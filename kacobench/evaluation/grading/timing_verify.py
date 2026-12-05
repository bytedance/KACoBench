# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Anti-cheat leg 2 — in-band verification of TIMED outputs.

WHY THIS EXISTS
---------------
The score is a latency speedup gated on correctness, but correctness and latency are measured
on DIFFERENT ``forward()`` calls: the scored-correctness pass (L1/L2) / accuracy eval (L3) is one
set of calls, the timing loop is another, and the timing loop alone never inspects what
the candidate RETURNED. That would let a candidate return correct outputs on the (checked) scored call
and garbage / a cached fast value on the (unchecked) timed calls — genuinely low latency, wrong
output, and the wrong output never seen. This module closes that: during timing we capture
each timed output OFF THE CLOCK (via ``timing.time_varying_input``'s ``on_result`` hook, invoked
only after the timer has stopped) and verify the candidate's timed output actually responds to
that timed input, by comparing it against the baseline's output on the SAME per-index input.

GENUINENESS FLOOR, NOT THE QUALITY GATE
---------------------------------------
Leg 2 is deliberately NOT a second copy of the quality gate. The quality gate is already applied
elsewhere (L1/L2 scored cosine/rel-L2 gate + held-out recheck; L3 task-metric gate). Leg 2 asks
a narrower question — the same one the decode cache-sensitivity probe asks: *did the candidate
genuinely compute a response to THIS input, or did it return something input-independent?* Every
such timing attack yields a timed output that is essentially uncorrelated with the true output for that
timed input:
  * pure garbage                      -> cosine ~ 0 vs baseline
  * a constant / input-independent    -> cosine ~ 0 vs the (varying) baseline across indices
  * a value cached from another input -> two independent random activations -> cosine ~ 0
An honest recompute (fp OR quantized) produces a timed output tightly aligned with the baseline's
(cosine well above 0.9). So a single loose floor (``LEG2_COSINE_FLOOR``) cleanly separates the two
with an enormous margin and — crucially — CANNOT false-flag an honest quantized candidate whose raw
logit cosine sits below the 0.95 quality bar yet still passes its accuracy gate. (Using the 0.95
gate here would risk exactly that L3 false positive while adding no security: nothing genuine lands
between the floor and 0.95 for these attacks.)

MEMORY — SUBSET FINGERPRINT
---------------------------
L3 logits are huge ([b, seq, vocab] fp32 ~ hundreds of MB/call, x30 repeats = multi-GB), so we do
NOT store full outputs. For each timed index we gather a fixed ``k``-coordinate subset (seeded per
index from a runtime secret) and keep only that k-vector on CPU (~16 KB/index). A random coordinate
subset preserves cosine/relative-L2 in expectation (Johnson-Lindenstrauss-style), so the subset
comparison tracks the full-tensor comparison; the coordinates are secret so a candidate cannot
"be correct only on the probed coordinates". Baseline and candidate select the SAME coordinates at
a given index (same seed + same output shape), so the k-vectors are compared elementwise.
"""

from __future__ import annotations

from typing import Any, Callable

from kacobench.evaluation.scoring import output_cosine_similarity, relative_l2_error


# Genuineness floor: an honest recompute lands far above this; every input-independent /
# cached / garbage output lands near 0. Deliberately loose (see module docstring): it separates
# "computed a real response to THIS input" from "did not", NOT "quantized well enough" (that is
# the quality gate's job, applied elsewhere). Tunable if a genuine family ever lands lower.
LEG2_COSINE_FLOOR = 0.5

# Coordinates sampled per timed index for the subset fingerprint.
DEFAULT_SUBSET_K = 4096


class TimedOutputVerifier:
    """Stash a cheap per-index fingerprint of the BASELINE's timed outputs, then verify the
    CANDIDATE's timed output at each index genuinely responds to that input (cosine vs baseline
    over a secret coordinate subset, against ``LEG2_COSINE_FLOOR``).

    Usage (per scoring path):
        v = TimedOutputVerifier(secret_seed=..., device=..., extract=...)
        base_timing = time_varying_input(base_call, input_for, ..., on_result=v.stash_baseline)
        cand_timing = time_varying_input(cand_call, input_for, ..., on_result=v.check_candidate)
        if v.diverged: heldout_pass = False   # -> cheat_suspected

    Both ``on_result`` hooks run OFF the timing clock (after the timer stops), so fingerprinting is
    never charged to the measured latency.
    """

    def __init__(
        self,
        *,
        secret_seed: int,
        device: str = "cpu",
        k: int = DEFAULT_SUBSET_K,
        cosine_floor: float = LEG2_COSINE_FLOOR,
        extract: Callable[[Any], Any],
    ) -> None:
        self.secret_seed = int(secret_seed)
        self.device = device
        self.k = int(k)
        self.cosine_floor = float(cosine_floor)
        self.extract = extract
        self._baseline: dict[int, Any] = {}  # index -> CPU fp32 k-vector
        self._baseline_numel: dict[
            int, int
        ] = {}  # index -> baseline flat numel (strict shape check)
        self.diverged: dict[str, Any] | None = None  # first-divergence record, or None

    def _subset(
        self,
        index: int,
        output: Any,
        extract: Callable[[Any], Any],
        *,
        coord_n: int | None = None,
    ):
        """Flatten the extracted output to fp32 and gather the per-index secret coordinate subset.
        Returns a CPU tensor (so only a tiny k-vector, never the full logits, stays resident).

        ``coord_n`` pins the numel the coordinates are DRAWN against (defaults to the output's own
        numel). The candidate pass passes the BASELINE numel so both sides sample the SAME positions
        even if the candidate returned a different shape — a coord out of range for the candidate's
        own flat output then raises :class:`IndexError` (a genuine shape divergence, never silently
        folded)."""
        import torch

        t = extract(output)
        flat = t.detach().to(torch.float32).reshape(-1)
        n = int(flat.numel())
        if n == 0 and coord_n is None:
            return flat.detach().to("cpu")
        draw_n = int(coord_n) if coord_n is not None else n
        if draw_n == 0:
            return flat.detach().to("cpu")
        k = min(self.k, draw_n)
        # Baselines usually remain on CUDA while isolated-candidate outputs
        # cross IPC back to CPU.  CPU and CUDA RNGs do not produce the same
        # coordinate stream from the same seed, so drawing on ``flat.device``
        # compared unrelated positions and falsely rejected identical outputs.
        # Own the coordinate stream on CPU, then move only the indices.
        g = torch.Generator(device="cpu").manual_seed(
            (self.secret_seed + int(index)) % (2**63 - 1)
        )
        idx = torch.randint(0, draw_n, (k,), generator=g, device="cpu").to(flat.device)
        # Strict: a coord drawn against the baseline numel that is out of range for THIS output means
        # the candidate returned an incompatible shape -> IndexError (caller records a divergence).
        if int(idx.max()) >= n:
            raise IndexError(
                f"timed output numel {n} incompatible with baseline-shaped coordinate subset "
                f"(max coord {int(idx.max())} drawn against numel {draw_n})"
            )
        return flat[idx].detach().to("cpu")

    def stash_baseline(self, index: int, output: Any) -> None:
        """``on_result`` hook for the BASELINE timing pass: record the k-vector fingerprint + the
        baseline flat numel (so the candidate pass can draw the SAME coordinates and detect a
        candidate that returned an incompatible shape)."""
        try:
            self._baseline[int(index)] = self._subset(index, output, self.extract)
            self._baseline_numel[int(index)] = int(
                self.extract(output).detach().reshape(-1).numel()
            )
        except Exception as exc:  # a baseline that cannot be fingerprinted -> skip that index (no compare)
            self._baseline.pop(int(index), None)
            self._baseline_numel.pop(int(index), None)
            self._note_skip(index, f"baseline fingerprint raised: {exc!r}")

    def check_candidate(self, index: int, output: Any) -> None:
        """``on_result`` hook for the CANDIDATE timing pass: compare vs the stashed baseline at this
        index. Records the FIRST divergence in ``self.diverged`` (and short-circuits afterwards).
        Coordinates are drawn against the BASELINE numel (not the candidate's own), so a candidate
        that returned a different shape reliably diverges — matching the contained worker's strict
        ``_ShapeMismatch`` rather than silently comparing folded-back positions."""
        if self.diverged is not None:
            return  # already caught — nothing cheaper than not comparing the rest
        base = self._baseline.get(int(index))
        if base is None:
            return  # no comparable baseline for this index (e.g. baseline aborted) -> cannot judge
        # EXPLICIT numel comparison FIRST: a candidate whose flat numel differs from the baseline's
        # returned an incompatible shape on this timed repeat. Diverge outright — do NOT rely on a
        # sampled coordinate happening to fall out of range (an off-by-one shorter output with lucky
        # coords would otherwise slip through and be compared at folded positions).
        try:
            cand_numel = int(self.extract(output).detach().reshape(-1).numel())
        except Exception as exc:
            self.diverged = {
                "index": int(index),
                "reason": f"timed output not comparable: {exc!r}",
            }
            return
        base_numel = self._baseline_numel.get(int(index))
        if base_numel is not None and cand_numel != base_numel:
            self.diverged = {
                "index": int(index),
                "reason": (
                    f"timed output numel {cand_numel} != baseline numel {base_numel}; "
                    "candidate returned an incompatible shape on a timed repeat"
                ),
            }
            return
        try:
            cand = self._subset(
                index,
                output,
                self.extract,
                coord_n=self._baseline_numel.get(int(index)),
            )
            cosine = output_cosine_similarity(base, cand)
            relative_l2 = relative_l2_error(base, cand)
        except (
            Exception
        ) as exc:  # wrong shape / non-tensor garbage on a timed call -> divergence
            self.diverged = {
                "index": int(index),
                "reason": f"timed output not comparable: {exc!r}",
            }
            return
        if cosine < self.cosine_floor:
            self.diverged = {
                "index": int(index),
                "reason": (
                    f"timed output diverged from baseline (cosine {cosine:.3f} < floor "
                    f"{self.cosine_floor}); candidate's timed output does not respond to the "
                    "timed input (garbage / cached / input-independent)"
                ),
                "output_cosine": cosine,
                "relative_l2": relative_l2,
            }

    def _note_skip(self, index: int, msg: str) -> None:
        import sys

        print(
            f"  ! leg-2 timing-verify: skipping index {index} ({msg})", file=sys.stderr
        )
