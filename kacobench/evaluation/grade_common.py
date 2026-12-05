# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.grade_common — shared grading primitives.

Small pieces used by BOTH the tensor and task-accuracy grading paths: the BrokenBaseline error, the
candidate-timeout policy, and submission loading. Shared reference/self-check code can use
these helpers without importing the formal graders. EXIT_BROKEN_BASELINE stays in
grading/run_case.py because it is part of the CLI/subprocess protocol.
"""

from __future__ import annotations

import importlib.util
import signal
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


# --------------------------------------------------------------------------- #
# Broken baseline = fail loud, never a status                                 #
# --------------------------------------------------------------------------- #
# A reference/baseline that cannot run is the benchmark AUTHOR's bug, not a runtime
# outcome to report. There is no ``benchmark_invalid`` status: the harness raises this
# so a broken case surfaces as a hard error (nonzero exit, no scored row) and MUST be
# fixed before release, rather than being silently folded into the leaderboard as a zero
# that blames the candidate. Candidate-side failures never raise this — they score 0 as
# ``failed`` with the cause in the row's error field.
class BrokenBaseline(RuntimeError):
    """Raised when the reference/baseline itself fails to run for a case (author bug)."""


# --------------------------------------------------------------------------- #
# Candidate timeout — refuse to sit through a candidate far slower than baseline #
# --------------------------------------------------------------------------- #
# L3 only, always on. The limit is DEFAULT_CANDIDATE_TIMEOUT_FACTOR × the same-index baseline
# repeat (or × the baseline median when no per-repeat samples exist). A candidate whose
# steady-state forward exceeds that limit is aborted mid-repeat and marked ``failed`` —
# it could not improve on the baseline fallback, so there is nothing to wait for.
# ONLY the candidate side gets a timeout; the baseline is the reference and is always
# measured in full. The threshold is computed FROM the already-completed baseline timing,
# which is why the candidate is always timed second.
DEFAULT_CANDIDATE_TIMEOUT_FACTOR = 3.0


def _candidate_timeout_schedule(base_timing):
    """Return per-repeat candidate limits when baseline samples are available.

    L3 timing may use inputs with different lengths or shapes at different indices.
    Matching each candidate repeat to the baseline repeat at the same index avoids
    judging a legitimate long workload against a global median dominated by shorter
    workloads. Without samples, one limit derived from the baseline median is used
    (None when there is no usable median).
    """
    factor = DEFAULT_CANDIDATE_TIMEOUT_FACTOR
    samples = (base_timing or {}).get("samples_ms")
    if isinstance(samples, list) and samples:
        limits = []
        for index, sample in enumerate(samples):
            value = float(sample)
            if value <= 0:
                raise ValueError(f"baseline timing sample {index} must be positive")
            limits.append(value * factor)
        return limits
    base_median = (base_timing or {}).get("median_ms")
    if not base_median or base_median <= 0:
        return None
    return float(base_median) * factor


def _apply_candidate_timeout(cand_timing, candidate_latency):
    """If the candidate timed out, return (inf_latency, timed_out_marker_dict); otherwise
    (candidate_latency, None). An ``inf`` candidate latency makes speedup=baseline/inf -> 0,
    which the status machine reports as ``failed`` (score 0) with no new vocab."""
    if cand_timing.get("timed_out"):
        marker = {
            "timed_out": True,
            "timeout_ms": cand_timing.get("timeout_ms"),
            "candidate_first_slow_ms": cand_timing.get("median_ms"),
        }
        return float("inf"), marker
    return candidate_latency, None


# --------------------------------------------------------------------------- #
# Candidate PREPARATION timeout — bound the untimed candidate-controlled prep   #
# --------------------------------------------------------------------------- #
# The relative candidate-timeout above bounds only the STEADY-STATE timed repeats (it is derived
# from the already-measured baseline, checked BETWEEN repeats). It cannot bound the untimed
# candidate-controlled preparation that runs BEFORE timing: submission import, __init__(), and the first
# warm-up call that may trigger a lazy torch.compile. A submission can hide arbitrary work there — a
# 49-architecture × 30-epoch search inside __init__() (observed on a real L1 submission, >1h) never even
# reaches the timed region, so the relative timeout never fires. The contained parent deadline WOULD
# eventually SIGKILL it, but classifies the kill as InfraError (a candidate-controlled hang would then
# be misreported as a benchmark infrastructure failure) and is absent on the non-contained path.
#
# This supervisor is the in-process bound on that phase. It is a CUMULATIVE per-case budget: every candidate-controlled region is entered
# under ``budget.guard(label)``, which arms an ITIMER_REAL alarm for the budget REMAINING after prior
# regions' elapsed time. On expiry the SIGALRM handler raises CandidatePreparationTimeout INSIDE the
# candidate call. Each grader catches that type EXPLICITLY (before its generic ``except Exception``)
# -> contract_pass=False -> ``failed`` (score 0), NOT InfraError/BrokenBaseline. The benchmark's own
# checkpoint/dataset load and baseline build/eval run OUTSIDE any guard, so they never spend the
# budget. The relative timed-repeat timeout and the contained parent deadline are unchanged and still
# apply — this only adds a bound on the prep phase.
#
# ANTI-SWALLOW: CandidatePreparationTimeout subclasses BaseException (not Exception), so a candidate's
# own ``try: torch.compile(...) except Exception: eager`` cannot swallow it. Two further defences (see
# CandidatePrepBudget): the timer RE-ARMS on a short interval after firing (a swallow-and-loop is
# re-interrupted within ~50 ms), and the budget is STICKY (guard's finally re-raises if the body ate
# the exception). This is a RUNTIME PROTECTION against accidental swallowing + runaway prep, NOT a
# security boundary — a candidate that deliberately resets the SIGALRM handler or catches BaseException
# in a loop can still evade it; the contained parent-deadline SIGKILL is the backstop for that.
#
# MECHANISM CONSTRAINT: setitimer(ITIMER_REAL)/SIGALRM only fire on the MAIN thread. Grading is serial
# and main-thread on every entry point (single-case, suite, contained subprocess, self_check
# subprocess; only case GENERATION is threaded, never grading), so this holds. An ENABLED budget used
# off the main thread FAILS LOUD (a wiring bug, not a case to skip); a disabled budget (total_s=None)
# is always a no-op.

# Per-level default preparation budgets (seconds). L3 is generous — legitimate real-checkpoint
# quantization, calibration and first-call compilation can be expensive. The 1800s limit
# leaves preparation headroom while still refusing an unbounded
# training loop. Overridable per level via CLI / .kaco/local.json (never a new env var requirement).
DEFAULT_PREP_TIMEOUT_S: dict[str, float] = {"l1": 120.0, "l2": 300.0, "l3": 1800.0}
_PREP_TIMEOUT_FALLBACK = 300.0


def _validate_prep_timeout(value, *, source: str) -> float:
    """Coerce ``value`` to a FINITE, NON-NEGATIVE float budget (seconds), or fail loud.

    A candidate-preparation budget is only meaningful as a finite non-negative wall-clock bound:
      * ``0``          -> explicit DISABLE (a deliberate, documented value);
      * finite ``>0``  -> the budget;
      * negative / NaN / +-Infinity -> a MISTAKE, not a disable. Silently mapping NaN/negative to
        "disabled" or Infinity to a never-firing timer would turn a typo'd config into "no bound"
        without anyone noticing — the exact fail-open the grader's fail-loud policy forbids. So we
        raise here (``source`` names the origin: CLI flag / local.json key / caller)."""
    import math

    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{source}: candidate prep-timeout must be a number, got {value!r}"
        ) from exc
    if math.isnan(v) or math.isinf(v):
        raise ValueError(f"{source}: candidate prep-timeout must be finite, got {v}")
    if v < 0:
        raise ValueError(
            f"{source}: candidate prep-timeout must be >= 0 (0 disables), got {v}"
        )
    return v


class CandidatePreparationTimeout(BaseException):
    """Raised inside a candidate-controlled region (import / __init__() / first warm-up call) when the
    per-case preparation budget is exhausted. A CANDIDATE contract failure (score 0, ``failed``) —
    each grader catches it EXPLICITLY (before its generic ``except Exception``) and maps it to
    contract_pass=False. Never InfraError/BrokenBaseline: the candidate chose to spend the time.

    Subclasses ``BaseException`` (NOT ``Exception``) ON PURPOSE: a candidate's own
    ``try: torch.compile(...) except Exception: fall back to eager`` would otherwise SWALLOW the
    timeout, letting a wedged first-call escape the bound. ``BaseException`` sails through such
    handlers (like ``KeyboardInterrupt``). As a second line of defence the budget is STICKY: if a
    candidate nonetheless catches this (a bare ``except:`` / ``except BaseException:``), ``guard``'s
    finally re-checks the fired flag and re-raises, so a swallow-then-continue cannot proceed as if
    the budget were intact. This is a RUNTIME PROTECTION against accidental/naive swallowing and
    runaway prep — NOT a security boundary against a candidate that deliberately resets SIGALRM or
    catches BaseException in a loop; the contained parent-deadline SIGKILL is the backstop for that."""


def prep_timeout_for_level(
    level: str, *, override_s: float | None = None
) -> float | None:
    """Resolve the preparation budget (seconds) for a case's level. ``override_s`` (from CLI /
    local.json, already resolved by run_case) wins when given: it must be a FINITE, NON-NEGATIVE
    number (validated) — ``0`` DISABLES the guard (returns None), finite ``>0`` is the budget; a
    negative / NaN / Infinity override fails loud (never a silent disable / never-firing timer). With
    no override the per-level default applies; an unknown level falls back to the L2 budget."""
    if override_s is not None:
        v = _validate_prep_timeout(override_s, source="candidate prep-timeout override")
        return v if v > 0 else None
    return DEFAULT_PREP_TIMEOUT_S.get((level or "").lower(), _PREP_TIMEOUT_FALLBACK)


def resolve_prep_timeout_s(
    level: str, *, cli_override_s: float | None, disabled: bool = False
) -> float | None:
    """The SINGLE resolver for a case's candidate-preparation budget (seconds). Precedence:
    ``disabled`` (self_check --no-candidate-prep-timeout) > explicit CLI ``cli_override_s`` > the
    per-level default. Returns the concrete seconds, or None when the guard is disabled.

    Used by BOTH run_case (in-process) and the contained parent — the parent calls this to compute the
    concrete number it passes into the jail as ``--candidate-prep-timeout N``, so both sides land on
    the SAME budget and the contained/non-contained verdict agrees."""
    if disabled:
        return None
    return prep_timeout_for_level(level, override_s=cli_override_s)


class CandidatePrepBudget:
    """A CUMULATIVE main-thread wall-clock budget for the candidate-controlled prep of ONE case.

    Wrap each candidate-controlled region (submission import, construction, the FIRST warm-up/candidate
    call that may trigger lazy compile) in ``with budget.guard("build"):``. The regions share ONE
    budget: each guard arms an alarm for the time REMAINING after earlier regions, so a candidate
    cannot dodge the bound by splitting work across import + build + first call. On expiry a
    CandidatePreparationTimeout is raised inside the region.

    ``total_s=None`` disables every guard (a no-op). A non-main-thread caller with an ENABLED budget
    FAILS LOUD (SIGALRM/setitimer only deliver on the main thread) — grading is serial + main-thread
    on every entry point, so an enabled budget off the main thread is a wiring bug, not a case to
    silently skip. Two anti-swallow defences back the ``BaseException`` type: (1) after the alarm
    fires the timer is RE-ARMED on a short interval, so a candidate that catches the first raise and
    loops is interrupted again within ~50 ms; (2) the budget is STICKY — once fired, ``guard``'s
    finally re-raises even if the body swallowed the exception, so control never returns to the
    grader as if the budget were intact."""

    _REARM_INTERVAL_S = (
        0.05  # after firing, keep interrupting a swallow-and-loop candidate
    )

    def __init__(self, total_s: float | None):
        # None => disabled. Any concrete value is validated (finite, non-negative); 0 disables. A
        # negative / NaN / Infinity total is a mistake, not a disable — fail loud (defense in depth:
        # resolve_prep_timeout_s already validates, but a direct constructor caller is caught here too).
        if total_s is None:
            self.total_s = None
        else:
            v = _validate_prep_timeout(total_s, source="CandidatePrepBudget total_s")
            self.total_s = v if v > 0 else None
        self._spent = 0.0  # seconds consumed by completed guarded regions
        self._fired = False  # sticky: set once any guard's alarm fires

    @property
    def enabled(self) -> bool:
        return self.total_s is not None

    @contextmanager
    def guard(self, label: str = "prep"):
        if not self.enabled:
            yield
            return
        if threading.current_thread() is not threading.main_thread():
            # setitimer/SIGALRM deliver ONLY on the main thread. Grading is serial + main-thread
            # everywhere, so an enabled budget off-thread means the caller is wired wrong — fail loud
            # rather than silently run the candidate unbounded.
            raise RuntimeError(
                "CandidatePrepBudget.guard called off the main thread; the preparation timeout "
                "(SIGALRM) only works on the main thread. Grading must run on the main thread."
            )
        # Sticky: a prior region already fired (and was swallowed) — refuse to proceed.
        if self._fired:
            raise CandidatePreparationTimeout(
                f"candidate preparation budget already exceeded before {label!r} "
                f"(a prior region's timeout was swallowed; ``failed``, aggregate fallback 1x)"
            )
        remaining = self.total_s - self._spent
        if remaining <= 0:
            # Prior regions already exhausted the budget; refuse to enter this one.
            raise CandidatePreparationTimeout(
                f"candidate preparation budget of {self.total_s:g}s exhausted before {label!r} "
                f"(spent {self._spent:.1f}s in earlier preparation)"
            )

        def _on_alarm(signum, frame):
            self._fired = True
            raise CandidatePreparationTimeout(
                f"candidate preparation exceeded its {self.total_s:g}s budget during {label!r} "
                f"(the untimed import/constructor/first-call phase; ``failed``, aggregate fallback 1x)"
            )

        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        # Arm with a short repeating INTERVAL as well as the one-shot delay: if the candidate catches
        # the first raise and keeps running, the interval fires again ~50 ms later, and again, so it
        # cannot loop past the budget by swallowing a single raise.
        prev_timer = signal.setitimer(
            signal.ITIMER_REAL, remaining, self._REARM_INTERVAL_S
        )
        started = time.monotonic()
        try:
            yield
        finally:
            # Disarm FIRST (before restoring the handler) so a race where the alarm fires between
            # here and the handler restore cannot raise into unrelated code.
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)
            # Restore any pre-existing timer we clobbered (defensive; grading arms no outer timer).
            prev_delay = prev_timer[0] if prev_timer else 0.0
            if prev_delay > 0:
                signal.setitimer(signal.ITIMER_REAL, prev_delay, prev_timer[1])
            self._spent += time.monotonic() - started
            # STICKY re-raise: if the alarm fired but the guarded body swallowed the exception
            # (bare ``except:`` / ``except BaseException:``), surface it now so the grader classifies
            # it as a candidate failure instead of continuing as if the budget were intact.
            if self._fired:
                raise CandidatePreparationTimeout(
                    f"candidate preparation exceeded its {self.total_s:g}s budget during {label!r} "
                    f"and the timeout was swallowed by the candidate "
                    f"(``failed``, aggregate fallback 1x)"
                )

    def guard_first_call(self, fn, label: str = "first call"):
        """Wrap ``fn`` so ONLY its FIRST invocation runs under the prep budget; every later call runs
        bare. Used for the L3 timing loop: the first candidate call is the warm-up that may trigger a
        lazy ``torch.compile`` (the unbounded prep the budget must cover), while the subsequent warm-ups
        + steady-state repeats are bounded by the RELATIVE candidate-timeout, not the prep budget — so
        the budget must NOT wrap the whole ``time_varying_input`` (warmup + N repeats)."""
        state = {"first": True}

        def _wrapped(*args, **kwargs):
            if state["first"]:
                state["first"] = False
                with self.guard(label):
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)

        return _wrapped


def _load_submission(path: Path):
    # A submission may be a source bundle rather than one self-contained file. Keep its root on the
    # import path for the worker lifetime so ordinary sibling imports behave exactly as they did in
    # the agent workspace. In contained grading this directory holds only the explicitly staged
    # candidate bundle, never the case or evaluator tree.
    submission_dir = str(path.resolve().parent)
    if submission_dir not in sys.path:
        sys.path.insert(0, submission_dir)
    mod_name = f"_kacosub_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import submission {path}")
    module = importlib.util.module_from_spec(spec)
    # Register BEFORE exec so a torch.compile / inductor worker subprocess (or any
    # `import _kacosub_solution` triggered during compilation) can re-resolve the module by
    # name instead of failing with ModuleNotFoundError. Without this a candidate that uses
    # torch.compile(mode="reduce-overhead"/"max-autotune") can crash during construction/forward through
    # no fault of its own. Mirrors scripts/workspace/self_check.py::_load_submission.
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "SOLUTION"):
        raise AttributeError(f"{path} must define a module-level `SOLUTION` class")
    solution_class = module.SOLUTION
    if not isinstance(solution_class, type):
        raise TypeError(
            f"{path} must expose the solution class as `SOLUTION`, not an instance"
        )
    return solution_class
