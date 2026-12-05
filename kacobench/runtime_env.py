# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""The one locator for KACoBench's Python environments and native tools.

``make setup`` installs everything under one *install root*:

    <root>/.venv                               main environment
    <root>/.kaco/envs/transformers-4.46        Transformers 4.46 environment (five L3 slots)
    <root>/.kaco/envs/octo                     Octo/JAX worker environment
    <root>/.kaco/envs/bm25                     Pyserini (asset preparation only)
    <root>/.kaco/runtimes/poppler              repo-local Poppler (pdftoppm)
    <root>/.kaco/runtimes/playwright           headless Chromium for the olmOCR scorer

In development the install root is the checkout. In official (contained) mode
``kaco-containment-setup.sh`` runs the same ``make setup`` with the runtime directory as the
install root, outside the 0700 checkout, so the agent and grading users can execute it.

The root is found from the running interpreter: a process started from any of the environments
above walks up from ``sys.prefix`` to the directory holding both ``.venv`` and ``.kaco``. Code
that launches a *different* environment (for example the agent driver choosing a case's
interpreter) passes the root explicitly. ``KACO_INSTALL_ROOT`` overrides the lookup.

This module is stdlib-only and lives at the package root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

INSTALL_ROOT_ENV = "KACO_INSTALL_ROOT"

# L3 source slots whose frozen checkpoints need the Transformers 4.46 environment.
TRANSFORMERS_4_46_L3_SLOTS = frozenset({"M1-1", "T3-2", "V1", "V5", "VD1"})

_RELATIVE = {
    "main_python": ".venv/bin/python",
    "transformers_4_46_python": ".kaco/envs/transformers-4.46/bin/python",
    "octo_python": ".kaco/envs/octo/bin/python",
    "bm25_python": ".kaco/envs/bm25/bin/python",
    "poppler_root": ".kaco/runtimes/poppler/root",
    "playwright_root": ".kaco/runtimes/playwright",
}


def _is_install_root(path: Path) -> bool:
    return (path / ".venv").is_dir() and (path / ".kaco").is_dir()


def install_root() -> Path:
    """Return the install root of the running environment (see module docstring)."""
    configured = os.environ.get(INSTALL_ROOT_ENV, "").strip()
    if configured:
        return Path(configured)
    prefix = Path(sys.prefix).absolute()
    for candidate in (prefix, *prefix.parents):
        if _is_install_root(candidate):
            return candidate
    # Fallback for interpreters outside any install root (e.g. a plain checkout used with a
    # system Python): the checkout that contains this package.
    return Path(__file__).resolve().parents[1]


def tool_path(name: str, root: str | os.PathLike | None = None) -> Path:
    """Path of one environment or tool (keys of ``_RELATIVE``) below ``root``.

    The path is returned unresolved: a venv's ``bin/python`` is a symlink to the base interpreter,
    and resolving it would lose the environment.
    """
    base = Path(root) if root is not None else install_root()
    return base / _RELATIVE[name]


def case_python(meta: dict, root: str | os.PathLike) -> Path:
    """Interpreter that runs one case's self-check and grade, below install root ``root``."""
    level = str(meta.get("level") or "").lower()
    slot = str(meta.get("slot") or "")
    if level == "l3" and slot in TRANSFORMERS_4_46_L3_SLOTS:
        return tool_path("transformers_4_46_python", root)
    return tool_path("main_python", root)


def poppler_environment(root: str | os.PathLike | None = None) -> dict[str, str] | None:
    """``pdftoppm`` path and library path for the install-root Poppler, or None if absent."""
    poppler = tool_path("poppler_root", root)
    executable = poppler / "usr/bin/pdftoppm"
    if not executable.is_file():
        return None
    libraries = [
        str(poppler / "usr/lib/x86_64-linux-gnu"),
        str(poppler / "lib/x86_64-linux-gnu"),
    ]
    return {"pdftoppm": str(executable), "LD_LIBRARY_PATH": os.pathsep.join(libraries)}


def poppler_tool(name: str) -> tuple[str, dict[str, str] | None] | None:
    """A Poppler command (``pdfinfo``, ``pdftoppm``, ...) and the environment to run it with.

    A tool on ``PATH`` is used as is (environment None). Otherwise the install-root Poppler from
    ``make setup`` is used, with its libraries prepended to ``LD_LIBRARY_PATH``. None if neither
    is available.
    """
    import shutil

    found = shutil.which(name)
    if found:
        return found, None
    local = poppler_environment()
    if local is None:
        return None
    executable = Path(local["pdftoppm"]).with_name(name)
    if not executable.is_file():
        return None
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value
        for value in (local["LD_LIBRARY_PATH"], env.get("LD_LIBRARY_PATH", ""))
        if value
    )
    return str(executable), env


def _host_gpu_count() -> int | None:
    """Number of NVIDIA GPUs on the host, ignoring ``CUDA_VISIBLE_DEVICES``; None if unknown."""
    try:
        count = len(os.listdir("/proc/driver/nvidia/gpus"))
    except OSError:
        return None
    return count or None


def limit_cpu_threads() -> None:
    """Give this process an equal share of the host CPUs: cores / GPUs on the host.

    Grades run one per GPU in parallel, each with an evaluator and a candidate worker process.
    PyTorch's default CPU thread count (about half the cores, per process) then oversubscribes
    the host many times over, and a grade that takes seconds alone can stall past the worker
    deadline. This sets ``OMP_NUM_THREADS``, so it only takes effect when called before Torch is
    imported; ``kacobench/__init__.py`` calls it, and every grading process is started as
    ``python -m kacobench...``. Changing the count later with ``torch.set_num_threads`` can crash
    a running grade, so it is not done here. An explicit ``OMP_NUM_THREADS`` is respected, and
    nothing changes when the host GPU count is unknown (no NVIDIA driver).
    """
    if os.environ.get("OMP_NUM_THREADS", "").strip():
        return
    gpus = _host_gpu_count()
    if gpus is None:
        return
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        cores = os.cpu_count() or 1
    os.environ["OMP_NUM_THREADS"] = str(max(1, cores // gpus))
