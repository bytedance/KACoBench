# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.grading.containment.grade_l3_isolated — the maintainer-side topology for label-isolated L3 grading.

WHY. The generic contained path (:mod:`grade_contained`) jails the
ENTIRE ``run_case.py`` — evaluator + scored labels + candidate — as ONE low-privilege (kacograder)
subprocess pointed at a per-case ``datasets/`` projection. A malicious candidate's constructor/``forward()``
could therefore read the scored labels (gold / target / mask) out of that projection, defeating the
promise that scored splits are hidden.

This module inverts the topology for L3 task_accuracy cases:

  * the TRUSTED EVALUATOR runs HERE, in the maintainer process (this function's process) — it loads the
    scored labels + the full eval set + the reference/baseline module from the maintainer's caches, and
    does the final accuracy scoring. Candidate code NEVER runs in this process.
  * ONLY the CANDIDATE is jailed: a persistent worker
    (:mod:`kacobench.sandbox.candidate_worker_main`) launched via
    :func:`kacobench.sandbox.candidate_proxy.launch_candidate_worker` — nsjail setuid down to
    kacograder, connected to the evaluator over a private socket. The worker's cwd holds only the submission +
    scratch + (RO-shared) public checkpoint cache. It is pointed at ``KACO_CHECKPOINT_CACHE`` (public
    weights) but NEVER at ``KACO_DATASET_CACHE`` — the label-bearing cache stays evaluator-side and is
    never projected into any dir the worker can read.

The evaluator drives the candidate's build / timed forward / accuracy forward through the proxy (see
:func:`kacobench.evaluation.grading.l3_grader._run_case_task_accuracy` with ``candidate=proxy`` and
:mod:`kacobench.evaluation.grading.l3_isolated`). The worker returns only tiny label-free statistics; the gold
compare happens here.

RESULT / ERROR CLASSIFICATION mirrors :mod:`grade_contained`: a returned row is the candidate verdict;
a :class:`kacobench.evaluation.grade_common.BrokenBaseline` is a broken CASE; a pre-READY worker-launch
failure (:class:`kacobench.sandbox.candidate_proxy.CandidateWorkerInfra`) is infra. A post-READY worker
fault is already folded into the candidate verdict inside ``_run_case_task_accuracy`` (it catches
``CandidateWorkerFailed`` -> score 0).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from kacobench.sandbox import candidate_proxy as _CP
from kacobench.evaluation.grading.containment import grade_contained as _GC
from kacobench.sandbox import staging as _S


def _stage_worker_cwd(
    submission_path: str, *, parent_dir: str | None = None
) -> tuple[str, str, str]:
    """Create the worker's cwd: the submission (symlink-safe copy) + a scratch dir, and NOTHING else.
    NO case meta, NO dataset projection, NO label material. Maintainer-owned; grading-UID readable/
    traversable, never writable. Returns ``(tmp, staged_submission_path, staging_root)`` where the
    staged submission is the ONLY code the worker imports and the staging root (scratch) is a neutral
    ``case_root`` holding no case data (the token L3 checkpoint builders ignore case_root)."""
    tmp = tempfile.mkdtemp(prefix="kaco_l3iso_", dir=parent_dir)
    staged_sub = _S.stage_submission(submission_path, tmp, "")
    scratch = os.path.join(tmp, "scratch")
    os.makedirs(scratch, exist_ok=True)
    os.chmod(scratch, 0o777)  # the ONLY UID-writable path; holds no answer material
    os.chmod(tmp, 0o755)
    _S.ensure_traversable(tmp)
    return tmp, staged_sub, scratch


def _worker_jail_env(
    cfg: _S.ContainmentConfig,
    *,
    checkpoint_cache_dir: str | None,
    offline: bool,
    hf_modules_dir: str,
    scratch_dir: str,
    meta: dict | None = None,
) -> dict:
    """The env the worker needs — and ONLY that. Crucially NO ``KACO_DATASET_CACHE``: the label-bearing
    dataset cache is read by the evaluator in-process, never by the worker. The worker gets the public
    checkpoint cache (shared read-only), a per-job HF dynamic-modules dir, offline switches, and the
    official runtime overlay (so a submission's own ``subprocess`` resolves the same toolchain).
    The grading user has no home directory, so every library cache points into the job scratch.
    Temporary files go to a per-job directory too: the system ``/tmp`` is shared with the agent, and a
    path the agent created there (for example an extension build directory) is not writable by the
    grading user."""
    cache_root = os.path.join(scratch_dir, ".cache")
    jail_env = {
        **_S.private_tmp_env(os.path.join(scratch_dir, "tmp")),
        "HOME": os.path.join(scratch_dir, "home"),
        "HF_HOME": os.path.join(cache_root, "huggingface"),
        "HF_MODULES_CACHE": hf_modules_dir,
        "XDG_CACHE_HOME": cache_root,
        "TILELANG_CACHE_DIR": os.path.join(cache_root, "tilelang"),
        "TILELANG_TMP_DIR": os.path.join(cache_root, "tilelang", "tmp"),
        "TRITON_CACHE_DIR": os.path.join(cache_root, "triton"),
        "TORCH_EXTENSIONS_DIR": os.path.join(cache_root, "torch_extensions"),
    }
    jail_env.update(_S.runtime_env_overlay(cfg.runtime_dir, meta=meta))
    from kacobench.evaluation.compilation_cache import compilation_cache_env

    jail_env.update(compilation_cache_env(cache_root, mode=0o777))
    if checkpoint_cache_dir:
        jail_env["KACO_CHECKPOINT_CACHE"] = checkpoint_cache_dir
    # Pinned upstream sources are public; pass their real path (the checkout's link is unreadable).
    if os.environ.get("KACO_SOURCE_CACHE"):
        jail_env["KACO_SOURCE_CACHE"] = os.path.realpath(
            os.environ["KACO_SOURCE_CACHE"]
        )
    if offline:
        jail_env["HF_HUB_OFFLINE"] = "1"
        jail_env["TRANSFORMERS_OFFLINE"] = "1"
    return jail_env


def grade_task_accuracy_isolated(
    cfg: _S.ContainmentConfig,
    case,
    submission_path: str,
    *,
    device: str = "cpu",
    deadline_s: float = 5400.0,
    checkpoint_cache_dir: str | None = None,
    offline: bool = True,
    prep_budget=None,
    repo: str | None = None,
    metric_error_threshold: float | None = None,
    n_warmup: int | None = None,
    n_repeat: int | None = None,
    parent_dir: str | None = None,
) -> dict:
    """Grade ONE L3 task_accuracy ``case`` with the labels held EVALUATOR-side and only the candidate
    jailed. ``case`` is a loaded :class:`kacobench.caseio.CaseBundle` (read in the maintainer process).

    NOTE ON THE HARD WALL-CLOCK: this function does NOT provide the hard total-deadline kill. It runs
    inside the maintainer-UID EVALUATOR SUBPROCESS (see :mod:`l3_evaluator_main`), and the PARENT
    supervisor (:func:`grade_contained.grade_contained`) is what enforces the hard wall-clock —
    ``wait(timeout)`` + ``killpg(SIGKILL)`` of the evaluator's session group (which also kills the
    kacograder worker grandchild). A Python-level watchdog here could not unwind a baseline wedged in a
    CUDA C++ call, so the boundary is deliberately at the process, not a thread. The worker's own
    absolute deadline (below, 2× the total) is only a backstop.

    Launches the kacograder worker, runs the trusted evaluator in-process via
    ``_run_case_task_accuracy(candidate=proxy)``, and always reaps the worker. Returns the run_case row
    with ``containment`` stamped; raises ``CandidateWorkerInfra`` on a pre-READY launch failure and
    ``BrokenBaseline`` on a broken case."""
    from kacobench.evaluation.grade_common import CandidatePrepBudget
    from kacobench.evaluation.grading.l3_grader import _run_case_task_accuracy
    from kacobench.evaluation.l3.timing_strategies import _l3_task_spec_for

    spec = _l3_task_spec_for(case.meta)

    tmp, staged_sub, staging_root = _stage_worker_cwd(
        submission_path, parent_dir=parent_dir
    )
    hf_modules_dir = os.path.join(tmp, "hf_modules")
    os.makedirs(hf_modules_dir, exist_ok=True)
    os.chmod(hf_modules_dir, 0o777)
    jail_env = _worker_jail_env(
        cfg,
        checkpoint_cache_dir=checkpoint_cache_dir,
        offline=offline,
        hf_modules_dir=hf_modules_dir,
        scratch_dir=staging_root,
        meta=case.meta,
    )
    # DEV-DEGRADE only: the worker runs from the staged cwd via ``python -m kacobench...``; with no
    # installed runtime venv the repo must be importable, so put it on PYTHONPATH. In attested mode the
    # runtime venv already has kacobench installed and the launcher does NOT chdir into the staged dir,
    # so this is unnecessary (and PYTHONPATH into the answer repo would be a leak) — dev only.
    if not cfg.attestable:
        repo_root = repo or str(Path(__file__).resolve().parents[4])
        base_pp = jail_env.get("PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        jail_env["PYTHONPATH"] = f"{repo_root}:{base_pp}" if base_pp else repo_root
    # The worker runs the case's own interpreter (main or compatibility environment).
    runtime_python = _GC.case_interpreter(cfg, case.meta)

    # The WORKER's own absolute deadline is a per-worker hang backstop and must NOT expire while a slow
    # baseline runs in PHASE 1 (the worker idles on recv then, no candidate code running) — it would be
    # misclassified as a post-READY candidate failure. Give it headroom OVER the total deadline. The HARD
    # total wall-clock is the PARENT supervisor's job (grade_contained: wait(timeout)+killpg SIGKILL of
    # this evaluator subprocess's session group); this backstop only bounds a worker that hangs while the
    # evaluator itself is still responsive.
    worker_deadline_s = (
        float(deadline_s) * 2.0 if deadline_s and deadline_s > 0 else 0.0
    )

    proxy = None
    row = None
    exclude: set[int] = set()
    try:
        # These builders also need the already-public handoff assets in their neutral root.
        # Do not project the formal dataset or its labels into the candidate worker.
        if spec.name in {"mattergen_denoiser", "frozen_weather_rollout"}:
            from kacobench.inputs.l3.datasets import DATASET_CACHE_DIR

            if spec.name == "mattergen_denoiser":
                from kacobench.evaluation.l3.mattergen_denoiser import (
                    install_public_build_assets,
                )
            else:
                from kacobench.evaluation.l3.prithvi_wxc_formal import (
                    install_public_build_assets,
                )
            install_public_build_assets(staging_root, DATASET_CACHE_DIR)
        # PRE-READY failures (launch / nsjail setuid / peer-UID / handshake) are infra.
        proxy = _CP.launch_candidate_worker(
            cfg,
            cwd=tmp,
            jail_env=jail_env,
            device=device,
            deadline_s=worker_deadline_s,
            runtime_python=runtime_python,
            worker_submission_path=staged_sub,
            worker_case_root=staging_root,
        )
        # The evaluator runs HERE (maintainer UID, in the evaluator subprocess), reading labels/eval-set
        # in-process. Only candidate construction/timed/accuracy forward is routed through the proxy.
        from kacobench.evaluation.l3.vendored_humaneval_execution import (
            execution_containment,
        )

        # HumanEval generated code is a second, distinct untrusted program.  It
        # must never execute in this maintainer-UID evaluator: bind the same
        # attested nsjail/setuid policy used for the candidate worker so the
        # trusted scorer can launch a one-shot sibling executor.  Other metrics
        # do not spawn it, so this context is zero-cost for them.
        from kacobench.evaluation.compilation_cache import compilation_cache

        with (
            execution_containment(cfg, parent_dir=tmp),
            compilation_cache(Path(tmp) / "baseline_cache"),
        ):
            row = _run_case_task_accuracy(
                case,
                device=device,
                n_warmup=n_warmup,
                n_repeat=n_repeat,
                metric_error_threshold=metric_error_threshold,
                spec=spec,
                offline=offline,
                prep_budget=(
                    prep_budget
                    if prep_budget is not None
                    else CandidatePrepBudget(None)
                ),
                candidate=proxy,
            )
    finally:
        if proxy is not None:
            proxy.shutdown()
        # Reap any grading-UID escapee (attestable only), then remove the staging dir.
        if cfg.attestable:
            try:
                leftover = _S.kill_grading_user_procs(
                    cfg.grading_user, exclude_pids=exclude
                )
                executor_leftover = _S.kill_grading_user_procs(
                    cfg.humaneval_executor_user, exclude_pids=exclude
                )
            except Exception as exc:
                _S.remove_job_dir(tmp, cfg)
                raise _GC.InfraError(
                    f"grading-UID process sweep raised: {exc!r}"
                ) from exc
            if leftover or executor_leftover:
                _S.remove_job_dir(tmp, cfg)
                raise _GC.InfraError(
                    f"{leftover} candidate and {executor_leftover} HumanEval executor "
                    "process(es) survived teardown (escapee)"
                )
        _S.remove_job_dir(tmp, cfg)

    row["containment"] = "attested" if cfg.attestable else "dev-degraded"
    return row


__all__ = ["grade_task_accuracy_isolated"]
