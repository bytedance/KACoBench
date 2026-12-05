# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared KACoBench library.

``inputs`` handles input generation and loading; ``evaluation`` provides reference
execution, metrics and scoring. ``data_assets`` prepares datasets. Configuration,
case interfaces, agent helpers, timing and sandbox support are shared here;
formal grading entry points live in ``kacobench.evaluation.grading``.

Importing this package does not load Torch or model dependencies. It caps the CPU threads of
the process (``runtime_env.limit_cpu_threads``) so parallel grades do not oversubscribe the host.
"""

from __future__ import annotations

from kacobench.runtime_env import limit_cpu_threads as _limit_cpu_threads

_limit_cpu_threads()

__all__: list[str] = []
