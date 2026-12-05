# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""KacoSolution interface — the submission contract.

A submission file exposes a module-level ``SOLUTION`` class. The harness calls:

    solution = SOLUTION(case_context)  # one-time setup: quantize weights, build indices...
    solution.forward(case_input)       # the TIMED region — see the case card

Construction runs OUTSIDE the timed region (its cost is excluded). forward() is the only
thing timed. Most cases call it once per
rollout and compare the returned tensor with ``torch_ref``. Evaluator-owned
optimizer cases call it once per optimizer step, require one current delta tensor,
and score update windows plus cumulative drift; their card is authoritative.

There is no ``SOLUTION_SPEC`` and no per-track field. A workspace accepts one submission at its
root as ``solution.py``; the implementation strategy is unrestricted by folder taxonomy.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class KacoSolution(Protocol):
    solution_id: str

    def __init__(self, case_context: dict[str, Any]) -> None:
        """One-time, untimed setup."""

    def forward(self, case_input: dict[str, Any]) -> Any:
        """The timed region. Return the tensor specified by the case card."""
