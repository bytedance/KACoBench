# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Candidate worker sessions for formal L2 grading.

The L2 evaluator (references, INT8 records, thresholds, timing of the baseline) stays in the
calling process. Submission code runs only in a separate worker: under the grading user inside
nsjail in official mode, as the current user in development mode. This is the same boundary L1
uses; see :mod:`kacobench.evaluation.grading.l1_grader`.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from kacobench.evaluation.grading import repository_root
from kacobench.evaluation.grading.containment.grade_context import ContainmentContext
from kacobench.evaluation.grading.containment.grade_l3_isolated import (
    _stage_worker_cwd,
    _worker_jail_env,
)
from kacobench.sandbox import candidate_proxy as CP
from kacobench.sandbox import staging as S
from kacobench.workspace_policy import public_runtime_ignore

ROOT = repository_root()
WORKER_DEADLINE_S = 1200.0


class L2WorkerInfra(RuntimeError):
    """The worker boundary itself failed (not a candidate verdict)."""


class L2WorkerSession:
    """Launches one isolated worker per source/depth input of a case."""

    def __init__(
        self,
        context: ContainmentContext,
        *,
        staging_dir: str,
        staged_submission: str,
        staging_root: str,
        jail_env: Mapping[str, str],
        runtime_python: str,
        device: str,
    ):
        self.context = context
        self.staging_dir = staging_dir
        self.staged_submission = staged_submission
        self.staging_root = staging_root
        self.jail_env = dict(jail_env)
        self.runtime_python = runtime_python
        self.device = device

    def launch(self) -> CP.CandidateProxy:
        try:
            return CP.launch_candidate_worker(
                self.context.cfg,
                cwd=self.staging_dir,
                jail_env=dict(self.jail_env),
                device=self.device,
                deadline_s=WORKER_DEADLINE_S,
                runtime_python=self.runtime_python,
                worker_submission_path=self.staged_submission,
                worker_case_root=self.staging_root,
            )
        except CP.CandidateWorkerInfra as exc:
            raise L2WorkerInfra(
                f"candidate process boundary failed before READY: {exc}"
            ) from exc

    def close(self, proxy: CP.CandidateProxy | None) -> None:
        """Stop one input's worker; in official mode also reap anything it left behind."""
        if proxy is not None:
            proxy.shutdown()
        if self.context.cfg.attestable:
            leftovers = S.kill_grading_user_procs(self.context.cfg.grading_user)
            if leftovers:
                raise L2WorkerInfra(
                    f"candidate containment left worker processes: {leftovers}"
                )


@contextlib.contextmanager
def l2_worker_session(
    submission_path: str | os.PathLike[str],
    meta: Mapping[str, Any],
    *,
    device: str,
) -> Iterator[L2WorkerSession]:
    """Stage the submission once per case and yield a session that launches workers."""

    submission = Path(submission_path).resolve()
    context = ContainmentContext.from_env(repo=str(ROOT))
    if context.cfg.attestable and (
        context.preflight_result is None or not context.preflight_result.ok
    ):
        problems = (
            []
            if context.preflight_result is None
            else context.preflight_result.problems
        )
        raise L2WorkerInfra(f"candidate containment preflight failed: {problems}")

    temp_parent = submission.parent / ".tmp"
    temp_parent.mkdir(exist_ok=True)
    staging_dir, staged_submission, staging_root = _stage_worker_cwd(
        str(submission), parent_dir=str(temp_parent)
    )
    # The grading user has no home directory: HOME and the compiler caches go to the job scratch.
    jail_env: dict[str, str] = _worker_jail_env(
        context.cfg,
        checkpoint_cache_dir=None,
        offline=True,
        hf_modules_dir=os.path.join(staging_root, "hf_modules"),
        scratch_dir=staging_root,
        meta=dict(meta),
    )
    if not context.cfg.attestable:
        public_runtime = Path(staging_dir) / "public_runtime"
        shutil.copytree(
            Path(__file__).resolve().parents[2],
            public_runtime / "kacobench",
            ignore=public_runtime_ignore,
        )
        jail_env["PYTHONPATH"] = str(public_runtime)
    runtime_python = S._runtime_python(context.cfg)
    if not context.cfg.attestable and not S.resolve_runtime_python(
        context.cfg.runtime_dir
    ):
        # Development mode without a provisioned runtime: use the evaluator interpreter.
        runtime_python = sys.executable

    # Attested grades share one grading user whose leftovers are reaped; serialise them.
    grading_lock = contextlib.ExitStack()
    grading_lock.enter_context(S.grading_user_lock(context.cfg))
    try:
        yield L2WorkerSession(
            context,
            staging_dir=staging_dir,
            staged_submission=staged_submission,
            staging_root=staging_root,
            jail_env=jail_env,
            runtime_python=runtime_python,
            device=device,
        )
    finally:
        try:
            if context.cfg.attestable:
                leftovers = S.kill_grading_user_procs(context.cfg.grading_user)
                if leftovers:
                    raise L2WorkerInfra(
                        f"candidate containment left worker processes: {leftovers}"
                    )
        finally:
            S.remove_job_dir(staging_dir, context.cfg)
            grading_lock.close()
            with contextlib.suppress(OSError):
                temp_parent.rmdir()  # only when no other job still uses it


__all__ = ["L2WorkerInfra", "L2WorkerSession", "l2_worker_session"]
