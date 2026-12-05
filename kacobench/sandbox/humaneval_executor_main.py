# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""One-shot HumanEval code executor for the independent low-privilege jail.

The trusted evaluator sends exactly one bounded JSON request over stdin.  This
process executes the pinned OpenAI HumanEval semantics and returns one bounded
JSON outcome over stdout.  It never imports candidate submission code and it
does not expose an RPC or filesystem result channel.
"""

from __future__ import annotations

import json
import sys
from typing import Any


MAX_REQUEST_BYTES = 1 << 20
MAX_OUTCOME_BYTES = 1024


class _ResultSink:
    def __init__(self) -> None:
        self.value: str | None = None

    def put(self, value: Any) -> None:
        if self.value is not None or type(value) is not str:
            raise ValueError("HumanEval executor produced an invalid outcome")
        self.value = value


def _read_request() -> tuple[dict[str, str], str, float]:
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if not raw or len(raw) > MAX_REQUEST_BYTES:
        raise ValueError("HumanEval executor request is empty or oversized")
    request = json.loads(raw)
    if type(request) is not dict or set(request) != {
        "problem",
        "completion",
        "timeout",
    }:
        raise ValueError("HumanEval executor request schema differs")
    problem = request["problem"]
    if type(problem) is not dict or set(problem) != {
        "task_id",
        "prompt",
        "test",
        "entry_point",
    }:
        raise ValueError("HumanEval executor problem schema differs")
    if any(type(problem[key]) is not str for key in problem):
        raise ValueError("HumanEval executor problem fields must be strings")
    completion = request["completion"]
    timeout = request["timeout"]
    if type(completion) is not str or len(completion.encode("utf-8")) > 256_000:
        raise ValueError("HumanEval executor completion is invalid or oversized")
    if (
        type(timeout) not in (int, float)
        or isinstance(timeout, bool)
        or not 0 < float(timeout) <= 10
    ):
        raise ValueError("HumanEval executor timeout is outside the frozen bound")
    return problem, completion, float(timeout)


def main() -> int:
    from kacobench.evaluation.l3.vendored_humaneval_execution import unsafe_execute

    try:
        problem, completion, timeout = _read_request()
        sink = _ResultSink()
        unsafe_execute(problem, completion, timeout, sink)
        outcome = sink.value or "timed out"
        encoded = outcome.encode("utf-8", errors="replace")
        if len(encoded) > MAX_OUTCOME_BYTES:
            outcome = encoded[:MAX_OUTCOME_BYTES].decode("utf-8", errors="ignore")
        response = {"outcome": outcome}
    except BaseException as exc:
        text = f"executor failed: {type(exc).__name__}: {exc}"
        response = {"outcome": text[:MAX_OUTCOME_BYTES]}
    sys.stdout.write(json.dumps(response, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
