# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""workspace_policy.py — the SINGLE SOURCE OF TRUTH for solver-workspace anti-cheat policy.

It names the files in a case folder that are answers/oracles and may never reach a solver sandbox.
The workspace BUILDER — scripts/workspace/prepare_solver_workspace.py (driven by
scripts/workspace/kaco_handoff.py) — copies ONLY the public card and proves the produced tree is
answer-free against this set. The in-workspace SELF-CHECK (scripts/workspace/self_check.py) reads the
proxy-input constants from here. It lives at the package root
because kaco_handoff.py installs a FROZEN copy of that package beside self_check.py in every
produced workspace, so the sandbox resolves this policy without reaching back into scripts/.

This module is intentionally dependency-free (no torch, no third-party imports) so it can be loaded
cheaply and side-effect-free — including by directly exec'ing this file, which both tools do to
avoid pulling in a torch-dependent package __init__.
"""

from __future__ import annotations

import shutil
from pathlib import Path

SOLUTION_FILENAME: str = "solution.py"

# Files that live in a case folder but encode the ANSWER / ORACLE / seeds — the builder never
# copies them, and kaco_handoff's post-build cleanliness gate fails if any is present.
#
# NB: case folders do not ship torch_ref.py / input.py — the baseline and
# input builder are resolved centrally from meta.json via kacobench.dispatch — so they
# should never appear in a source case folder. They are kept here as defense-in-depth so a stray
# copy could never silently leak into a solver workspace.
FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "torch_ref.py",  # the baseline oracle (not emitted per-folder)
        "input.py",  # the input builder (not emitted per-folder)
        "meta.json",  # seeds, thresholds, fixture recipe
        "input.pt",  # the materialized real-weight slice
        "fingerprint.json",  # committed answer statistics
        "__pycache__",  # compiled bytecode of the above
    }
)

# The one solver-visible, materialized self-check input.  This is deliberately distinct from the
# private origin ``input.pt`` above: the latter remains forbidden, while this proxy is generated
# during handoff from a separate, deterministic seed.
PROXY_INPUT_NAME: str = "proxy_input.pt"
PROXY_INPUT_FORMAT: str = "kaco_proxy_input_v2"

# IMPLEMENTATION FREEDOM — the agent-facing note about what a solution may use.
#
# KACo is implementation-language AGNOSTIC. The benchmark fixes only the Python INTERFACE of a
# submission (a module-level ``SOLUTION`` with the documented constructor / ``forward`` contract); HOW the
# solution computes the result is entirely open. Inside that interface a solution may use any approach
# available in the run environment — plain PyTorch, Triton, hand-written CUDA/C++ extensions, TileLang,
# CuTe DSL, or anything else. KACo does NOT maintain an import whitelist, does NOT block any import,
# and does NOT promise that any particular tool is preinstalled: whether a given tool is installed and
# compatible is the responsibility of whoever provisions the run environment. So there is deliberately
# no enumerated "available packages" list here — it would wrongly imply both a guarantee and a limit.
IMPLEMENTATION_FREEDOM: str = (
    "KACoBench fixes only the **Python interface** of your submission (a module-level `SOLUTION` with "
    "the `__init__` / `forward` contract described below). How your solution computes the result is entirely "
    "up to you: use any approach available in the run environment — plain **PyTorch**, **Triton**, "
    "hand-written **CUDA/C++** extensions, **TileLang**, **CuTe DSL**, or anything else.\n\n"
    "KACo does **not** maintain an import whitelist, does **not** block any import, and does **not** "
    "promise any particular tool is preinstalled. Whether a tool is available and compatible is a "
    "property of the environment your solution runs in (the same environment where `self_check.py` "
    "runs) — check there. `torch` is expected to be present (the reference baselines are torch "
    "programs); everything else is opportunistic."
)


def implementation_freedom_markdown() -> str:
    """The static 'Implementation freedom' note injected into every solver-facing README. KACo is
    implementation-agnostic — no enumerated package list, no whitelist (see IMPLEMENTATION_FREEDOM)."""
    return IMPLEMENTATION_FREEDOM


# Package subtrees that never enter a solver workspace: the CLI and agent-run drivers (cli,
# operations), dataset builders (data_assets), private L1 input generators (inputs/l1), formal
# graders and their containment orchestration (evaluation/grading), and the frozen INT8 baselines
# (evaluation/l2/int8_baselines). Everything else under kacobench/ is public runtime and is copied
# as-is, with no per-file exceptions.
MAINTAINER_ONLY_DIRS: tuple[str, ...] = (
    "cli",
    "operations",
    "data_assets",
    "inputs/l1",
    "evaluation/grading",
    "evaluation/l2/int8_baselines",
)


def public_runtime_ignore(directory: str, names: list[str]) -> set[str]:
    """``shutil.copytree`` ignore callback that copies only the public kacobench runtime."""
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc")(directory, names)
    parts = Path(directory).parts
    # Path below the package root (the last ``kacobench`` component; ValueError if absent).
    below = parts[len(parts) - parts[::-1].index("kacobench") :]
    for name in names:
        if "/".join((*below, name)) in MAINTAINER_ONLY_DIRS:
            ignored.add(name)
    return ignored


__all__ = [
    "SOLUTION_FILENAME",
    "FORBIDDEN_NAMES",
    "PROXY_INPUT_NAME",
    "PROXY_INPUT_FORMAT",
    "IMPLEMENTATION_FREEDOM",
    "implementation_freedom_markdown",
    "MAINTAINER_ONLY_DIRS",
    "public_runtime_ignore",
]
