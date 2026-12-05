# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.grading.containment.grade_context — the shared parent-side containment context.

Both the single-case CLI (``run_case.py --contained`` -> ``_dispatch_contained``) and the leaderboard
suite (``run_suite.py``) need the SAME parent-side setup to grade a submission inside the low-privilege
subprocess: pick the mode (attested vs dev-degrade), resolve the external checkpoint/dataset caches,
assemble the answer-isolation roots, and run the startup ``preflight`` ONCE. This module factors that
out so the suite does not duplicate ``_dispatch_contained``'s construction, and so a full run runs
preflight a single time and reuses the verified result for every case.

Usage:
    ctx = ContainmentContext.from_env(repo=REPO_ROOT)   # builds cfg + caches + preflight ONCE
    row = ctx.grade(case_dir, submission_path, device="cuda",
                    extra_run_case_args=ContainmentContext.overrides_to_argv(...))

``grade`` returns the parsed run_case row (with ``containment`` stamped by grade_contained), or raises
``grade_contained.InfraError`` / ``grade_contained.BrokenBaselineInSubprocess`` — the SAME three-outcome
contract the single-case path already relies on. This module adds NO new isolation logic; it only
centralizes the wiring.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from kacobench import local_config as _LC
from kacobench.evaluation.grading.containment import grade_contained as _GC
from kacobench.sandbox import staging as _S

# Parent-side wall-clock deadlines (the SINGLE source of truth for the hang kill; nsjail's own
# time_limit is 0/off — see staging.ContainmentConfig.time_limit_s). These bound only PERMANENT hangs
# (an import/constructor/forward that never returns); a candidate that RETURNS but is merely slow is culled by
# run_case's OWN candidate-timeout (relative to baseline, timing-first) INSIDE the subprocess — that
# is NOT what these deadlines are for. L3 is generous because a
# fused-kernel-less real-checkpoint eval legitimately runs tens of minutes (a Mamba decode ran ~76
# min); a fixed 900 s (or 600 s) would mis-kill honest slow candidates.
_DEADLINE_DEFAULTS = {"l1": 1200.0, "l2": 1200.0, "l3": 5400.0}
_DEADLINE_FALLBACK = 1200.0


def deadline_for_level(level: str, repo: str | os.PathLike | None = None) -> float:
    """The parent wall-clock deadline (seconds) for a case's level — the ONLY wall-clock kill (the
    nsjail timer is off). ``.kaco/local.json`` ``deadline_l1``/``deadline_l2``/``deadline_l3``
    override the per-level default."""
    lvl = (level or "").lower()
    if repo is not None and lvl:
        override = _LC.resolve_float(f"deadline_{lvl}", repo, None)
        if override is not None:
            return override
    return _DEADLINE_DEFAULTS.get(lvl, _DEADLINE_FALLBACK)


def _read_case_level(case_dir: str) -> str:
    """Best-effort read of ``meta.level`` from a case dir (for deadline selection). Returns "" when
    the meta is absent/unreadable — the fallback deadline then applies."""
    try:
        meta = json.loads((Path(case_dir) / "meta.json").read_text())
        return str(meta.get("level", ""))
    except (OSError, ValueError):
        return ""


@dataclass
class ContainmentContext:
    """Parent-side containment wiring, built once and reused per case.

    ``cfg`` — the ContainmentConfig (attested when a real grading UID + containment env is configured, else
              dev-degrade / run-as-self).
    ``repo`` — trusted repo root (holds kacobench/evaluation/grading/run_case.py + the case dirs).
    ``checkpoint_cache_dir`` — external checkpoint cache; None => repo-internal.
    ``preflight_result`` — the ONE startup preflight (attested mode); None in dev-degrade.
    """

    cfg: _S.ContainmentConfig
    repo: str
    checkpoint_cache_dir: str | None = None
    preflight_result: _S.PreflightResult | None = None
    answer_roots: list[str] = field(default_factory=list)

    @property
    def attestable(self) -> bool:
        return self.cfg.attestable

    @classmethod
    def from_env(cls, *, repo: str) -> "ContainmentContext":
        """Build the context from the environment — the SINGLE place mode/cache/roots/preflight are
        resolved. Runs preflight ONCE.

        Every machine-local value is read via ``kacobench.local_config`` (env ``KACO_*`` override >
        gitignored ``.kaco/local.json`` > default), so a machine configured through the local file
        needs NO ``export`` — but an explicit env var still wins (temporary override / CI)."""
        # Mode: Linux + a configured grading UID / runtime dir / nsjail => OFFICIAL attestable; else
        # dev-degrade (run-as-self). A missing kacograder/nsjail/runtime then fails LOUD in preflight
        # (that is the point — official must be fully provisioned).
        official = sys.platform == "linux" and _LC.any_containment_configured(repo)
        # One grading/executor user pair per GPU (kaco-containment-setup.sh writes grading_slots).
        slots = int(_LC.resolve_float("grading_slots", repo, 0) or 0)
        grading_user = (
            _S.grading_slot_user(
                _LC.resolve("grading_user", repo, _S.DEFAULT_GRADING_USER) or "", slots
            )
            if official
            else ""
        )
        cfg = _S.ContainmentConfig(
            grading_user=grading_user,
            humaneval_executor_user=_S.grading_slot_user(
                _LC.resolve(
                    "humaneval_executor_user",
                    repo,
                    _S.DEFAULT_HUMANEVAL_EXECUTOR_USER,
                )
                or _S.DEFAULT_HUMANEVAL_EXECUTOR_USER,
                slots,
            ),
            runtime_dir=_LC.resolve("runtime_dir", repo, "") or "",
            nsjail_bin=_LC.resolve("nsjail_bin", repo, "nsjail") or "nsjail",
        )
        # Resolve symlinks: the checkout's assets/ links live inside the 0700 checkout, so the grading
        # user can only reach the asset root by its real path.
        checkpoint_cache_dir = _LC.resolve("checkpoint_cache", repo) or None
        dataset_cache_dir = _LC.resolve("dataset_cache", repo) or None
        if checkpoint_cache_dir:
            checkpoint_cache_dir = os.path.realpath(checkpoint_cache_dir)
        if dataset_cache_dir:
            dataset_cache_dir = os.path.realpath(dataset_cache_dir)

        # Answer-isolation roots (attested only): repo + grading checkout + the global (label-bearing)
        # dataset cache, all must be unreadable by the grading UID.
        roots: list[str] = []
        pf = None
        if cfg.attestable:
            roots = [str(repo)]
            v = _LC.resolve("grading_checkout", repo)
            if v:
                roots.append(v)
            if dataset_cache_dir:
                roots.append(dataset_cache_dir)
            seen: set[str] = set()
            roots = [r for r in roots if not (r in seen or seen.add(r))]
            pf = _S.preflight(cfg, answer_roots=roots)
        return cls(
            cfg=cfg,
            repo=str(repo),
            checkpoint_cache_dir=checkpoint_cache_dir,
            preflight_result=pf,
            answer_roots=roots,
        )

    def grade(
        self,
        case_dir: str,
        submission_path: str,
        *,
        device: str = "cpu",
        extra_run_case_args: list[str] | None = None,
        candidate_prep_timeout_s: float | None = None,
    ) -> dict:
        """Grade ONE submission against ONE case inside the subprocess, reusing the cached preflight.

        The PARENT wall-clock hang-kill (the single source of truth — the nsjail timer is off) is
        derived from the case's LEVEL via :func:`deadline_for_level` (L3 gets a generous budget for
        slow real-checkpoint evals; local.json-overridable). This bounds only
        a PERMANENT hang; a slow-but-returning candidate is still culled by run_case's own
        candidate-timeout inside the subprocess. Contained grading is ALWAYS offline. Returns the row;
        raises InfraError (deadline/containment) / BrokenBaselineInSubprocess exactly like the
        single-case path.

        The candidate-PREPARATION budget (import/constructor/first-call) is resolved HERE, in the trusted
        parent and passed into the jail as a concrete ``--candidate-prep-timeout N``, so the contained
        verdict is identical to the non-contained one. ``candidate_prep_timeout_s`` mirrors the CLI
        flag (explicit override, 0 = disabled); None => the per-level default."""
        level = _read_case_level(case_dir)
        deadline_s = deadline_for_level(level, self.repo)
        # Resolve the prep budget in the parent and pin it into the inner argv (single source of truth
        # with the in-process path via _GC-adjacent resolver). None => disabled => an explicit 0 budget.
        from kacobench.evaluation.grade_common import resolve_prep_timeout_s

        prep_s = resolve_prep_timeout_s(level, cli_override_s=candidate_prep_timeout_s)
        extra = list(extra_run_case_args or [])
        extra += ["--candidate-prep-timeout", str(float(prep_s or 0.0))]
        return _GC.grade_contained(
            self.cfg,
            case_dir,
            submission_path,
            repo=self.repo,
            device=device,
            deadline_s=deadline_s,
            preflight_result=self.preflight_result,
            extra_run_case_args=extra,
            checkpoint_cache_dir=self.checkpoint_cache_dir,
            offline=True,
        )

    @staticmethod
    def overrides_to_argv(
        *,
        n_warmup=None,
        n_repeat=None,
    ) -> list[str]:
        """Translate the passthrough run_case knobs into inner-CLI argv the jailed run_case honors.
        Mirrors the flags run_case.main() accepts."""
        argv: list[str] = []
        if n_warmup is not None:
            argv += ["--n-warmup", str(n_warmup)]
        if n_repeat is not None:
            argv += ["--n-repeat", str(n_repeat)]
        return argv


__all__ = ["ContainmentContext"]
