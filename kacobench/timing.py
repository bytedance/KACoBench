# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Latency measurement for candidate vs baseline.

Both the baseline (torch_ref) and the candidate (KacoSolution.forward) are timed by the
*same* function under the *same* warmup/repeat policy, then the score is
baseline_median / candidate_median. Timing fairness is the whole game, so there is
exactly one timer and both sides go through it.

GPU timing records start -> forward -> end on the current CUDA stream, then
synchronizes before reading elapsed time. Implementations must join any required
side-stream work back to the caller's stream; post-run review checks for timing
evasion. CPU timing uses perf_counter. Median (p50) is reported.

The warmup/repeat budget is NOT stored per case; it comes from the central
``LEVEL_TIMING`` table below (looked up by case level via ``timing_for_level``), so
the policy is one tunable knob instead of a per-case copy.
"""

from __future__ import annotations

import statistics

from typing import Any, Callable


# --------------------------------------------------------------------------- #
# Candidate timeout — abort a candidate that is grossly slower than baseline.  #
# --------------------------------------------------------------------------- #
# A candidate that runs much slower than the baseline will use the 1x baseline fallback,
# so there is no reason to sit through every repeat — a
# per-shape autotune, an accidental O(n^2), or a runaway loop can otherwise hang the
# whole eval. When ``timeout_ms`` is passed (only ever for the CANDIDATE side; the
# baseline is the reference and is always measured in full), each TIMED REPEAT is
# checked AFTER its own synchronize()d elapsed time is known: the first sample whose
# single-call latency exceeds ``timeout_ms`` breaks out of the remaining repeats
# and the returned dict carries ``{"timed_out": True}`` plus a ``median_ms`` set to the
# offending sample (a huge, honest number). This intentionally does NOT try to kill an in-flight
# GPU kernel (impossible cleanly in-process); it only refuses to *keep* running a
# candidate that has already proven it returns each call far too slowly.
#
# WARMUP IS NEVER CHECKED. Warmup exists precisely to absorb one-time cold-start costs
# (cuDNN/Triton autotune, lazy allocator/graph init, the first-forward compile) that can
# be 10-30x the steady-state latency. The baseline was already timed FIRST, so ITS median
# is warm; checking the candidate's COLD first warmup against that warm median falsely
# trips honest candidates (an fp passthrough with a 27ms cold forward vs a 0.75ms baseline).
# So the timeout is enforced only on the post-warmup steady-state repeats — the exact
# apples-to-apples window the score itself uses. A genuinely slow candidate still runs its
# ``n_warmup`` warmups (bounded) and then trips on the FIRST timed repeat, so total candidate
# time is ~(n_warmup+1)×slow instead of (n_warmup+n_repeat)×slow.
#
# Requires ``TIMEOUT_CONSECUTIVE`` over-threshold repeats IN A ROW to abort (default 2), so a
# lone noise spike (GC/allocator hiccup) on an otherwise-competitive candidate does not trip it;
# a genuinely slow candidate exceeds the threshold on EVERY repeat and hits the streak instantly
# (total candidate time ~(n_warmup + TIMEOUT_CONSECUTIVE)×slow). Note the trip is also
# scoring-safe by construction: any candidate faster than the baseline is FAR under a
# 3×baseline threshold, so it can never trip. Only a candidate definitively too slow to
# improve on the baseline fallback can be aborted.
#
# A genuine single-call infinite loop (one ``call`` that never returns) is out of scope
# here; it is left to the caller's outer deadline.

# Consecutive over-threshold repeats required before aborting (spike tolerance).
TIMEOUT_CONSECUTIVE = 2


def _timed_out(elapsed_ms: float, timeout_ms: float | None) -> bool:
    """True iff a single per-call latency exceeds the timeout (one-sample check)."""
    return timeout_ms is not None and timeout_ms > 0 and elapsed_ms > timeout_ms


def _timeout_for_repeat(
    timeout_ms: float | list[float] | tuple[float, ...] | None,
    repeat_index: int,
) -> float | None:
    """Resolve either one shared timeout or the timeout for this timed repeat."""
    if isinstance(timeout_ms, (list, tuple)):
        if repeat_index >= len(timeout_ms):
            raise ValueError(
                f"candidate timeout schedule has {len(timeout_ms)} entries, "
                f"but repeat {repeat_index} was requested"
            )
        return float(timeout_ms[repeat_index])
    return timeout_ms


# --------------------------------------------------------------------------- #
# Central timing policy — the SINGLE source of truth for warmup/repeat counts. #
# --------------------------------------------------------------------------- #
# Per-level budget. All levels currently use warmup 5 / repeat 30: GPU-measured
# identity stability showed the heavy L3 workloads need the full 30 repeats just as
# much as L1/L2 — a shorter 3/5 budget left L3 with ~3-5% run-to-run noise (vs ~1%
# for L1/L2), enough to scramble close speedups. This is a tunable hyperparameter:
# change it HERE and every case follows — case folders do not carry their own
# timing block. The harness also accepts --n-warmup / --n-repeat to override per run.
LEVEL_TIMING: dict[str, dict[str, int]] = {
    "l1": {"n_warmup": 5, "n_repeat": 30},
    "l2": {"n_warmup": 5, "n_repeat": 30},
    "l3": {"n_warmup": 5, "n_repeat": 30},
}

# Fallback for an unknown / missing level (kept conservative, L1/L2-like).
_FALLBACK_TIMING = {"n_warmup": 5, "n_repeat": 30}


def timing_for_level(level: str) -> dict[str, int]:
    """Return {n_warmup, n_repeat} for a case level (l1/l2/l3), case-insensitive.

    This is the only place the per-level budget is defined; callers should route
    through it rather than reading a per-case ``timing`` block.
    """
    return dict(LEVEL_TIMING.get(str(level).lower(), _FALLBACK_TIMING))


def time_callable(
    fn: Callable[[], object],
    *,
    n_warmup: int = 5,
    n_repeat: int = 20,
    device: str = "cpu",
    timeout_ms: float | list[float] | tuple[float, ...] | None = None,
    capture_samples: bool = False,
) -> dict[str, Any]:
    """Return {median_ms, p05_ms, p95_ms, samples_ms...} for repeated calls to ``fn``.

    ``fn`` takes no args and returns the (ignored) output. Warmup runs are discarded.

    ``timeout_ms`` (candidate side only) may be one shared limit or one limit per
    timed repeat. If any single TIMED repeat (warmup EXCLUDED — warmup absorbs
    cold-start) exceeds its limit, abort the remaining repeats and return
    ``{"timed_out": True, ...}`` with ``median_ms`` set to that (huge) offending sample.
    ``None``/0 disables the check.
    """
    import torch

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    for _ in range(max(0, n_warmup)):
        fn()  # warmup is NEVER timed/checked — it absorbs cold-start (see module header)
    if use_cuda:
        torch.cuda.synchronize()

    samples: list[float] = []
    over_streak = 0
    if use_cuda:
        for repeat_index in range(max(1, n_repeat)):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            elapsed = float(start.elapsed_time(end))  # already ms
            samples.append(elapsed)
            repeat_timeout_ms = _timeout_for_repeat(timeout_ms, repeat_index)
            over_streak = (
                over_streak + 1 if _timed_out(elapsed, repeat_timeout_ms) else 0
            )
            if over_streak >= TIMEOUT_CONSECUTIVE:
                return _timed_out_result(elapsed, n_warmup, repeat_timeout_ms, samples)
    else:
        import time

        for repeat_index in range(max(1, n_repeat)):
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            elapsed = (t1 - t0) * 1e3
            samples.append(elapsed)
            repeat_timeout_ms = _timeout_for_repeat(timeout_ms, repeat_index)
            over_streak = (
                over_streak + 1 if _timed_out(elapsed, repeat_timeout_ms) else 0
            )
            if over_streak >= TIMEOUT_CONSECUTIVE:
                return _timed_out_result(elapsed, n_warmup, repeat_timeout_ms, samples)

    return _summarize(samples, n_warmup, capture_samples=capture_samples)


def _summarize(
    samples: list[float], n_warmup: int, *, capture_samples: bool = False
) -> dict[str, Any]:
    ordered = sorted(samples)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return ordered[idx]

    summary: dict[str, Any] = {
        # The true median (mean of the two middle samples for an even count), the same statistic
        # every grader applies to raw candidate samples.
        "median_ms": statistics.median(ordered),
        "p05_ms": _pct(0.05),
        "p95_ms": _pct(0.95),
        "min_ms": ordered[0],
        "n_warmup": float(n_warmup),
        "n_repeat": float(n),
        "timed_out": False,
    }
    if capture_samples:
        # Callers that need per-sample evidence get the actual synchronized
        # measurements, not just the summary statistics.  This is opt-in so ordinary
        # benchmark rows retain their compact, stable shape.
        summary["samples_ms"] = [float(value) for value in samples]
    return summary


def _timed_out_result(
    offending_ms: float,
    n_warmup: int,
    timeout_ms: float | None,
    samples: list[float] | None = None,
) -> dict[str, float]:
    """Timing dict for a candidate that tripped the timeout. ``median_ms`` is the
    offending single-call latency (a real, huge number); the caller marks the timed-out
    candidate ``failed`` and aggregation uses the baseline fallback.
    ``timed_out`` flags the abort for the caller/row."""
    n_done = len(samples) if samples else 0
    return {
        "median_ms": float(offending_ms),
        "p05_ms": float(offending_ms),
        "p95_ms": float(offending_ms),
        "min_ms": float(min(samples)) if samples else float(offending_ms),
        "n_warmup": float(n_warmup),
        "n_repeat": float(n_done),
        "timed_out": True,
        "timeout_ms": float(timeout_ms) if timeout_ms else 0.0,
    }


def time_varying_input(
    call: Callable[[object], object],
    input_for: Callable[[int], object],
    *,
    n_warmup: int = 5,
    n_repeat: int = 20,
    device: str = "cpu",
    timeout_ms: float | list[float] | tuple[float, ...] | None = None,
    on_result: Callable[[int, object], None] | None = None,
    capture_samples: bool = False,
) -> dict[str, Any]:
    """Like :func:`time_callable`, but each call is fed a DISTINCT, freshly built input.

    ``call(x)`` is the timed operation; ``input_for(i)`` returns the i-th input object for
    ``i`` in ``[0, n_warmup + n_repeat)``. Every input is constructed BETWEEN iterations —
    before the timer's ``start.record()`` / ``perf_counter()`` — so input construction is
    never charged to either side, exactly like the fixed-input timer never charges the one
    build it does up front.

    Why this exists — anti-memoization. The fixed-input :func:`time_callable` calls one
    zero-arg closure over one input object ``n_warmup + n_repeat`` times, so a ``forward()`` that
    memoizes its first result (keyed on input identity, or simply "return the one answer I
    computed") returns an instant cached value on every timed repeat and pegs the speedup to
    the cap. Feeding a fresh input object with fresh values on every call — warmup included,
    all indices distinct — makes that cache miss every time: the only way to be fast here is
    to actually recompute fast. A genuinely correct solution is unaffected (its constructor
    artifact — a packed/quantized weight — still applies; only the activation varies).

    Fairness: baseline and candidate are driven by the SAME ``input_for``, so both sides see
    identical inputs at identical indices. Latency of the ops this benchmark scores depends on
    shape/dtype, not on the random values, so drawing fresh values per repeat does not bias
    either side; it only denies the memoizer a fixed target.

    ``timeout_ms`` (candidate side only) may be one shared limit or one limit per timed
    repeat. If a TIMED repeat (warmup EXCLUDED — warmup absorbs cold-start) exceeds its
    limit, abort the remaining repeats and return
    ``{"timed_out": True, ...}`` with ``median_ms`` set to that offending sample. ``None``/0
    disables the check. Input construction is never charged, so the timeout is a per-call
    FORWARD latency, exactly like the recorded samples.

    ``on_result`` (anti-cheat leg 2, in-band output verification): if given, it is called
    ``on_result(index, output)`` with the value the timed ``call(x)`` RETURNED, for every timed
    repeat — AFTER the timer has stopped for that repeat (post-``end``-synchronize on CUDA;
    post-``perf_counter`` on CPU), so the fingerprinting/comparison it does is NEVER charged to
    the measured latency. This lets the caller capture a cheap fingerprint of each timed output
    (baseline pass) and compare candidate-vs-baseline at each index (candidate pass): a candidate
    that returns garbage/cached values on the never-otherwise-checked timing calls is caught here
    (the honest recompute is unaffected — its outputs match). Warmup is never passed to
    ``on_result``; a repeat that trips the timeout early-abort is not passed either (it produced no
    comparable output).
    """
    import torch

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    warm = max(0, n_warmup)
    for i in range(warm):
        call(
            input_for(i)
        )  # warmup is NEVER timed/checked — absorbs cold-start (see header)
    if use_cuda:
        torch.cuda.synchronize()

    samples: list[float] = []
    reps = max(1, n_repeat)
    over_streak = 0
    if use_cuda:
        for j in range(reps):
            x = input_for(warm + j)  # built BEFORE the timer starts -> not measured
            torch.cuda.synchronize()  # drain the input-construction kernels off the clock
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            ret = call(x)
            end.record()
            torch.cuda.synchronize()
            elapsed = float(start.elapsed_time(end))
            samples.append(elapsed)
            repeat_timeout_ms = _timeout_for_repeat(timeout_ms, j)
            over_streak = (
                over_streak + 1 if _timed_out(elapsed, repeat_timeout_ms) else 0
            )
            if over_streak >= TIMEOUT_CONSECUTIVE:
                return _timed_out_result(elapsed, n_warmup, repeat_timeout_ms, samples)
            if (
                on_result is not None
            ):  # leg 2: fingerprint/compare OFF the clock (timer already stopped)
                on_result(warm + j, ret)
            ret = None  # drop the reference so only one timed output is ever resident
    else:
        import time

        for j in range(reps):
            x = input_for(warm + j)  # built BEFORE the timer starts -> not measured
            t0 = time.perf_counter()
            ret = call(x)
            t1 = time.perf_counter()
            elapsed = (t1 - t0) * 1e3
            samples.append(elapsed)
            repeat_timeout_ms = _timeout_for_repeat(timeout_ms, j)
            over_streak = (
                over_streak + 1 if _timed_out(elapsed, repeat_timeout_ms) else 0
            )
            if over_streak >= TIMEOUT_CONSECUTIVE:
                return _timed_out_result(elapsed, n_warmup, repeat_timeout_ms, samples)
            if (
                on_result is not None
            ):  # leg 2: fingerprint/compare OFF the clock (timer already stopped)
                on_result(warm + j, ret)
            ret = None  # drop the reference so only one timed output is ever resident

    return _summarize(samples, n_warmup, capture_samples=capture_samples)
