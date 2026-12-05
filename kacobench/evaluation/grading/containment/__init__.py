# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.grading.containment — maintainer-side contained grading.

Run the FULL run_case scoring (baseline + candidate, same process, identical to the non-contained
path) inside ONE low-privilege grading subprocess; the trusted parent only stages a per-case scoring
dir, launches + deadlines + reaps the subprocess, and reads the final result.

  * :mod:`~kacobench.evaluation.grading.containment.grade_context` — the shared parent-side
    containment context (config + preflight + per-case limits).
  * :mod:`~kacobench.evaluation.grading.containment.grade_contained` — the parent-side
    contained-grade wrapper (temp scoring dir + subprocess run_case + deadline/reap + result
    classification).
  * :mod:`~kacobench.evaluation.grading.containment.grade_l3_isolated` and
    :mod:`~kacobench.evaluation.grading.containment.l3_evaluator_main` — label-isolated L3 grading:
    the evaluator stays trusted and only the candidate worker is jailed.

Isolation uses filesystem permissions: the repo / other cases / .git are 0700 and unreadable by the
grading UID; the subprocess sees only the current case's projection. The grading subprocess MAY read
the CURRENT case's answers (it needs them to grade, same as an in-process verifier). The
candidate-side launch policy and worker protocol live in :mod:`kacobench.sandbox`.
"""
