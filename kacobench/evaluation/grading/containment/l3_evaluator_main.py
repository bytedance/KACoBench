# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.grading.containment.l3_evaluator_main — the maintainer-UID L3 evaluator subprocess entrypoint.

HARD WALL-CLOCK boundary. The label-isolated L3 evaluator (which loads the scored
labels + eval set + baseline module and drives the kacograder candidate worker) runs HERE, in a
dedicated MAINTAINER-UID subprocess, launched by :func:`kacobench.evaluation.grading.containment.grade_contained.grade_contained`
with ``start_new_session=True``. The parent supervisor ``wait(timeout=...)`` on this process and, on
timeout, ``SIGKILL``s the whole session group — killing this evaluator AND its kacograder worker
grandchild. Only a process boundary is a real hard kill: a Python ``interrupt_main`` cannot unwind a
baseline wedged in a long PyTorch/CUDA C++ call or a driver deadlock.

Topology (permissions unchanged — both maintainer here; only the candidate worker is kacograder):
    maintainer supervisor (grade_contained: Popen + wait(timeout) + killpg SIGKILL)
    └── maintainer evaluator subprocess (THIS module -> grade_task_accuracy_isolated)
        └── kacograder candidate worker (nsjail)

I/O contract: the parent passes ``--job <spec.json>`` (a JSON job spec it wrote) and ``--result
<row.json>`` (where to write the outcome). This module reconstructs the ContainmentConfig + case + knobs,
runs the isolated grade, and writes a single result object:
  * ``{"kind": "row", "row": {...}}``               — the candidate verdict row;
  * ``{"kind": "broken_baseline", "error": "..."}``  — the reference/oracle could not run (author bug);
  * ``{"kind": "infra", "error": "..."}``            — a containment/environment failure.
The parent classifies from this file (never from stdout — candidate/loader noise cannot corrupt it).
Exit code mirrors the kind (0 row / 3 broken_baseline / 2 infra) as a corroborating signal only.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path


def _write_result(result_path: str, obj: dict) -> None:
    with open(result_path, "w") as f:
        json.dump(obj, f)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--job",
        required=True,
        help="path to the JSON job spec written by the supervisor",
    )
    ap.add_argument(
        "--result", required=True, help="path to write the JSON result object to"
    )
    args = ap.parse_args(argv)

    # Any failure BEFORE we can even parse the job / import is infra (not a candidate verdict).
    try:
        job = json.loads(Path(args.job).read_text())
    except Exception as exc:  # unreadable job spec -> infra
        _write_result(
            args.result, {"kind": "infra", "error": f"unreadable job spec: {exc!r}"}
        )
        return 2

    try:
        from kacobench.caseio import load_case
        from kacobench.evaluation.grade_common import (
            BrokenBaseline,
            CandidatePrepBudget,
        )
        from kacobench.evaluation.grading.containment import grade_contained as GC
        from kacobench.evaluation.grading.containment import grade_l3_isolated as L3ISO
        from kacobench.sandbox import staging as S

        c = job["cfg"]
        cfg = S.ContainmentConfig(
            grading_user=c.get("grading_user", ""),
            humaneval_executor_user=c.get(
                "humaneval_executor_user", S.DEFAULT_HUMANEVAL_EXECUTOR_USER
            ),
            runtime_dir=c.get("runtime_dir", ""),
            python=c.get("python", "python3"),
            nsjail_bin=c.get("nsjail_bin", "nsjail"),
            time_limit_s=int(c.get("time_limit_s", 0)),
        )
        case = load_case(job["case_dir"])
        prep_s = job.get("prep_timeout_s")
        overrides = job.get("overrides") or {}
        row = L3ISO.grade_task_accuracy_isolated(
            cfg,
            case,
            job["submission_path"],
            device=job.get("device", "cpu"),
            deadline_s=float(job.get("deadline_s", 5400.0)),
            checkpoint_cache_dir=job.get("checkpoint_cache_dir"),
            offline=bool(job.get("offline", True)),
            repo=job.get("repo"),
            prep_budget=CandidatePrepBudget(prep_s),
            parent_dir=job.get("parent_dir"),
            **overrides,
        )
        _write_result(args.result, {"kind": "row", "row": row})
        return 0
    except BrokenBaseline as exc:
        _write_result(args.result, {"kind": "broken_baseline", "error": str(exc)})
        return 3
    except GC.InfraError as exc:
        _write_result(args.result, {"kind": "infra", "error": str(exc)})
        return 2
    except Exception as exc:  # any other escape in the trusted evaluator is infra (not a candidate verdict)
        _write_result(
            args.result,
            {
                "kind": "infra",
                "error": f"evaluator subprocess crashed: {exc!r}\n{traceback.format_exc()}",
            },
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
