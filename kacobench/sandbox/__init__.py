# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.sandbox — candidate-side process isolation and communication.

The modules here are the candidate half of the evaluator/candidate boundary and ship with the
public self-check runtime:

  * :mod:`kacobench.sandbox.staging` — the launch/confine policy (nsjail argv, preflight, safe
    submission staging, grading-UID process reaping) + OS-isolation primitives.
  * :mod:`kacobench.sandbox.candidate_proxy` / :mod:`kacobench.sandbox.candidate_ipc` — the trusted
    evaluator's handle on a candidate worker and the versioned no-pickle wire format.
  * ``*_worker_main`` / ``humaneval_executor_main`` — the worker entry points that import and run the
    candidate, and :mod:`kacobench.sandbox.candidate_reducers` — their label-free output reductions.

Maintainer-side contained grading (the parent that stages, launches and classifies a contained grade)
lives in :mod:`kacobench.evaluation.grading.containment`.
"""

from __future__ import annotations

from kacobench.sandbox.staging import (
    DEFAULT_GRADING_USER,
    ContainmentConfig,
    PreflightResult,
    preflight,
    worker_argv,
)

__all__ = [
    "DEFAULT_GRADING_USER",
    "ContainmentConfig",
    "PreflightResult",
    "preflight",
    "worker_argv",
]
