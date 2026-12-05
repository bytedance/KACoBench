#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kaco_selfcheck_wrapper.py — self_check logging wrapper (per-workspace).

Installed by kaco_run_agent.py in place of the real self_check.py inside each agent workspace
(the real one is moved to _self_check_real.py). The agent invokes
`python self_check.py solution.py [...]` exactly as documented; this wrapper runs the REAL
self_check ONCE and:

  1. forces --raw so the output is one machine-parseable JSON object (an agent reads JSON fine),
  2. prints that JSON back to the agent UNCHANGED (its self-test feedback),
  3. appends ONE lightweight record per call to the driver context's ``selfcheck_log`` (call index,
     run_pass / speedup / deviation / accuracy, submission path, elapsed),
  4. keeps ONE durable full artifact at the driver context's ``best_path``: the source bundle + full
     result/output and
     original argv for the strictly best eligible self-check so far. Slower, tied, and failed calls
     leave no full per-iteration artifact behind.

GPU serialization is handled by a lock-grab preamble the driver INJECTS into _self_check_real.py
(pinned to a fixed lock path, NOT read from the agent's env, so an agent cannot escape it). This
wrapper does NOT take the lock itself — doing so would deadlock against its own child. The proxy
score selects the source snapshot; the authoritative grade is still kacobench/evaluation/grading/run_case.py, run once
on that selected source OUTSIDE the agent.
"""

import json
import os
import subprocess
import sys
import time

from _kaco_best_iteration import (
    SNAPSHOT_SCHEMA_VERSION,
    SnapshotError,
    capture_source_bundle,
    eligible_score,
    parse_selfcheck_output,
    promote_if_strictly_better,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "_self_check_real.py")


def _driver_context():
    """Settings written by the agent driver (``KACO_DRIVER_CONTEXT`` names a JSON object)."""
    path = os.environ.get("KACO_DRIVER_CONTEXT", "").strip()
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: KACO_DRIVER_CONTEXT={path!r} is unreadable: {exc}")
    if not isinstance(value, dict):
        raise SystemExit(f"error: KACO_DRIVER_CONTEXT={path!r} is not a JSON object")
    return value


DRIVER_CONTEXT = _driver_context()
SC_LOG = DRIVER_CONTEXT.get("selfcheck_log") or os.path.join(
    HERE, ".kaco_selfcheck_log.jsonl"
)
BEST_PATH = DRIVER_CONTEXT.get("best_path") or os.path.join(
    HERE, ".kaco_best_iteration.json"
)
ORIGIN = DRIVER_CONTEXT.get("origin") or "agent"
MAX_SAVED_STREAM_CHARS = 1_000_000


def _bounded_stream(value):
    value = value or ""
    if len(value) <= MAX_SAVED_STREAM_CHARS:
        return {"text": value, "truncated": False, "original_chars": len(value)}
    return {
        "text": value[-MAX_SAVED_STREAM_CHARS:],
        "truncated": True,
        "original_chars": len(value),
        "kept": "tail",
    }


def _extract_submission(argv):
    for i, a in enumerate(argv):
        if a == "--submission" and i + 1 < len(argv):
            return argv[i + 1]
    for a in argv:
        if not a.startswith("-") and a.endswith(".py"):
            return a
    return None


def _completed_records():
    """Read only complete, valid JSONL records; a torn final line is not a completed self-check."""
    if not os.path.exists(SC_LOG):
        return []
    records = []
    try:
        with open(SC_LOG) as f:
            for line in f:
                try:
                    record = json.loads(line)
                except (TypeError, ValueError):
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except OSError:
        return []
    return records


def main():
    argv = sys.argv[1:]
    call_idx = len(_completed_records()) + 1
    submission = _extract_submission(argv)
    source_bundle = None
    snapshot_error = None
    if submission:
        try:
            # Capture BEFORE running the real self-check: this is the exact source state whose
            # proxy result is about to be measured. The helper rejects paths/symlinks outside the
            # workspace and filters infrastructure plus generated build/cache files.
            source_bundle = capture_source_bundle(HERE, submission)
        except SnapshotError as exc:
            snapshot_error = str(exc)
    else:
        snapshot_error = "self_check invocation has no .py submission"
    raw_argv = list(argv) + ([] if "--raw" in argv else ["--raw"])
    t0 = time.time()

    # The GPU flock is grabbed by the preamble the driver injected into _self_check_real.py, so it
    # serializes whether the agent calls this wrapper OR the real file directly. We do NOT lock here
    # too (that would deadlock: this process would hold the lock while its child _self_check_real.py
    # blocks re-acquiring the same flock).
    proc = subprocess.run(
        [sys.executable, REAL] + raw_argv, capture_output=True, text=True
    )

    out = proc.stdout or ""
    sys.stdout.write(out)  # show the agent the real self_check output
    if proc.stderr:
        sys.stderr.write(proc.stderr)

    parsed = parse_selfcheck_output(out)

    elapsed_s = round(time.time() - t0, 2)
    score = eligible_score(parsed, proc.returncode)
    best_promoted = False
    if score is not None and source_bundle is not None:
        candidate = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "call_index": call_idx,
            "origin": ORIGIN,
            "submission": submission,
            "original_argv": [
                sys.executable,
                os.path.join(HERE, "self_check.py"),
                *argv,
            ],
            "executed_argv": [sys.executable, REAL, *raw_argv],
            "real_exit": proc.returncode,
            "elapsed_s": elapsed_s,
            "speedup_score": score,
            "result": parsed,
            # The parsed result is complete. Raw streams are useful for diagnostics but bounded so
            # a noisy submission cannot inflate a run artifact without limit.
            "stdout": _bounded_stream(out),
            "stderr": _bounded_stream(proc.stderr),
            **source_bundle,
        }
        try:
            best_promoted = promote_if_strictly_better(BEST_PATH, candidate)
        except Exception as exc:
            # A result-artifact failure must not hide or change the real self-check feedback/exit.
            # Surface it in the lightweight trajectory for the maintainer to diagnose.
            snapshot_error = f"best promotion failed: {exc}"

    origin = ORIGIN
    rec = {
        "call_index": call_idx,
        "submission": submission,
        "origin": origin,
        "elapsed_s": elapsed_s,
        "real_exit": proc.returncode,
        "eligible_for_best": score is not None and source_bundle is not None,
        "best_promoted": best_promoted,
    }
    if snapshot_error:
        rec["snapshot_error"] = snapshot_error
    if parsed:
        speed = parsed.get("speed") or {}
        dev = parsed.get("deviation") or {}
        rec.update(
            {
                "route": parsed.get("route"),
                "run_pass": parsed.get("run_pass"),
                "run_reason": parsed.get("run_reason"),
                "speedup": speed.get("speedup"),
                "speedup_score": speed.get("speedup_score"),
                "output_cosine": dev.get("output_cosine")
                if isinstance(dev, dict)
                else None,
                "relative_l2": dev.get("relative_l2")
                if isinstance(dev, dict)
                else None,
                "max_abs_error": dev.get("max_abs_error")
                if isinstance(dev, dict)
                else None,
                "proxy_quality_pass": parsed.get("proxy_quality_pass"),
                "accuracy": parsed.get("accuracy"),
            }
        )
    if origin == "agent":
        rec["agent_call_index"] = (
            sum(r.get("origin") == "agent" for r in _completed_records()) + 1
        )
    try:
        with open(SC_LOG, "a") as lf:
            lf.write(json.dumps(rec, default=str) + "\n")
            lf.flush()
            os.fsync(lf.fileno())
    except Exception:
        pass  # Logging failure must not change the real self-check feedback or exit code.
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
