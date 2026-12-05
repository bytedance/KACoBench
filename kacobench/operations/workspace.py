# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build a clean workspace for an agent run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from kacobench.operations.context import RunContext, assert_ws_outside_repo


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Echo + run a subprocess, capturing stdout/stderr as text. Shared driver primitive."""
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def build_workspace(
    ctx: RunContext,
    case_rel: str,
    ws: Path,
    device: str = "cpu",
    *,
    suppress_quality_guidance: bool = False,
    strict_quality: bool = False,
    l12_quality_constraint: str | float | None = None,
    l3_quality_constraint: float | None = None,
) -> None:
    """Invoke kaco_handoff.py (under ctx.repo) to build a clean, answer-free problem workspace."""
    # The answer boundary depends on ws living OUTSIDE the repo, and THIS is where the handoff
    # actually writes into it. Guard here (not just in the callers) so a direct caller of this
    # public helper — e.g. the agentic driver — can never point a workspace inside a cases/... oracle
    # tree. CRITICAL: use the guard's RESOLVED absolute path for --out. The guard resolves ws against
    # the current cwd, but the handoff runs with cwd=ctx.repo — so a RELATIVE ws that resolves outside
    # the repo from here would be re-resolved INSIDE the repo by the subprocess. Pinning the absolute
    # path closes that gap. assert_ws_outside_repo is idempotent, so the operation-entry guards which
    # already resolved ws remain harmless.
    ws = assert_ws_outside_repo(ctx, ws)
    command = [
        sys.executable,
        str(ctx.repo / "scripts" / "workspace" / "kaco_handoff.py"),
        case_rel,
        "--out",
        str(ws),
        "--force",
        "--device",
        device,
    ]
    if suppress_quality_guidance:
        command.append("--suppress-quality-guidance")
    if strict_quality:
        command.append("--strict-quality")
    if l12_quality_constraint is not None:
        command += ["--l12-quality-constraint", str(l12_quality_constraint)]
    if l3_quality_constraint is not None:
        command += ["--l3-quality-constraint", str(l3_quality_constraint)]
    p = run(command, cwd=ctx.repo)
    if p.returncode != 0:
        sys.stderr.write(p.stdout + "\n" + p.stderr + "\n")
        raise SystemExit("handoff failed; aborting.")
    print(p.stdout)


__all__ = ["run", "build_workspace"]
