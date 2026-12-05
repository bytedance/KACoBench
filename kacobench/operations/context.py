# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolve the checkout and configuration for benchmark runs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunContext:
    """Checkout and optional configuration used for a run."""

    repo: Path
    config: Any = None  # kacobench.operations.config.RunConfig | None (typed Any to avoid importing pydantic here)


def _guess_repo() -> Path:
    """Find the checkout containing the agent driver."""
    here = Path(__file__).resolve().parent
    for base in (here, *here.parents):
        if (base / "scripts" / "agent" / "kaco_run_agent.py").is_file():
            return base
    return here  # give up; caller must pass repo / KACO_REPO


def _load_config(repo: Path, config_path: str):
    """Load the run configuration using the selected checkout."""
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from kacobench.operations.config import load_config
    except ImportError as exc:
        raise SystemExit(
            f"--config needs the [run] extra (pydantic + pyyaml): {exc}\n"
            "  install with:  pip install -e '.[run]'   (or: uv sync --extra run)"
        )
    return load_config(config_path)


def resolve_context(
    *, repo_arg: str | None = None, config_path: str | None = None
) -> RunContext:
    """Select the checkout from --repo, run.repo, KACO_REPO, or the driver location, in order."""
    selected = repo_arg or os.environ.get("KACO_REPO")
    repo = Path(selected).resolve() if selected else _guess_repo()
    config = _load_config(repo, config_path) if config_path else None
    if not repo_arg and config is not None and config.run.repo:
        repo = Path(config.run.repo).resolve()

    return RunContext(repo=repo, config=config)


def assert_ws_outside_repo(ctx: RunContext, path: Path) -> Path:
    """Apply the selected checkout's workspace guard and return the resolved path."""
    import importlib.util

    psw_path = ctx.repo / "scripts" / "workspace" / "prepare_solver_workspace.py"
    spec = importlib.util.spec_from_file_location("_kaco_psw_guard", psw_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.assert_workspace_outside_repo(path)


__all__ = ["RunContext", "resolve_context", "assert_ws_outside_repo"]
