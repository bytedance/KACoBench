# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Dispatch kaco commands to their driver scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NoReturn

# Checkout used when the CLI is invoked outside a repository root.
_PKG_REPO = Path(__file__).resolve().parent.parent.parent


def _repo_root() -> Path:
    """Use the explicit checkout, the current repository root, or the installed checkout."""
    env = os.environ.get("KACO_REPO")
    if env:
        root = Path(env).resolve()
        if not (root / "scripts" / "agent" / "kaco_run_agent.py").is_file():
            raise SystemExit(
                f"error: KACO_REPO={env!r} does not look like a KACoBench checkout "
                f"(no scripts/agent/kaco_run_agent.py under it). Fix or unset KACO_REPO."
            )
        return root
    for root in (Path.cwd(), _PKG_REPO):
        if (root / "scripts" / "agent" / "kaco_run_agent.py").is_file():
            return root
    raise SystemExit(
        "error: cannot locate the KACoBench driver scripts. Run `kaco` from a source checkout "
        "(installed with `uv sync` / `pip install -e .`), or set KACO_REPO to the checkout path."
    )


TOP_VERBS = {
    "grade": "kacobench.evaluation.grading.run_case",
    "suite": "kacobench.evaluation.grading.run_suite",
}
AGENT_VERBS: dict[str, tuple[str, str]] = {
    "run": ("scripts/agent", "kaco_run_agent.py"),
    "batch": ("scripts/agent", "kaco_run_agent_batch.py"),
    "report": ("scripts/agent", "kaco_agent_report.py"),
}

_USAGE = """\
kaco — KACoBench command line (one tool, many verbs).

Usage: kaco <verb> [args...]      (every arg after the verb is passed to the driver unchanged;
                                    use `kaco <verb> --help` for a verb's own options)

Grading:
  grade        score ONE submission against a case        (kacobench/evaluation/grading/run_case.py)
  suite        score a batch -> final_score               (kacobench/evaluation/grading/run_suite.py)

Agentic harness (kaco agent <verb>):
  agent run    one case through a real agent              (scripts/agent/kaco_run_agent.py)
  agent batch  many cases, N agents in parallel           (scripts/agent/kaco_run_agent_batch.py)
  agent report aggregate agent run reports                (scripts/agent/kaco_agent_report.py)

Configure your agent with config.yaml; pass --config to agent run / agent batch. grade / suite /
agent report take no --config. Run `kaco <verb> --help` for a verb's exact options.
"""


def _seed_repo_local_caches(repo: Path) -> None:
    """Use checkout-local Hugging Face caches unless explicitly configured."""
    from kacobench.local_config import STATE_DIRNAME  # torch-free, package-root loader

    hf_root = repo / STATE_DIRNAME / "hf"
    os.environ.setdefault("HF_HOME", str(hf_root))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_root / "datasets"))
    os.environ.setdefault("HF_MODULES_CACHE", str(hf_root / "modules"))


def _exec(subdir: str, script: str, passthrough: list[str]) -> "NoReturn":
    """Replace the CLI process so the driver receives signals and sets the exit status."""
    repo = _repo_root()
    _seed_repo_local_caches(repo)
    target = repo / subdir / script
    if not target.is_file():
        raise SystemExit(f"error: driver not found: {target}")
    os.execv(sys.executable, [sys.executable, str(target), *passthrough])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # `kaco`, `kaco -h`, `kaco --help` -> the verb list.
    if not argv or argv[0] in ("-h", "--help"):
        sys.stdout.write(_USAGE)
        return 0

    verb, rest = argv[0], argv[1:]

    if verb == "agent":
        # `kaco agent`, `kaco agent -h` -> the agent sub-verb list.
        if not rest or rest[0] in ("-h", "--help"):
            sys.stdout.write(
                "kaco agent <verb> [args...]\n  verbs: "
                + " · ".join(AGENT_VERBS)
                + "\n"
            )
            return 0
        sub, sub_rest = rest[0], rest[1:]
        if sub not in AGENT_VERBS:
            sys.stderr.write(
                f"error: unknown agent verb {sub!r}. "
                f"Choose from: {', '.join(AGENT_VERBS)}\n"
            )
            return 2
        return _exec(*AGENT_VERBS[sub], sub_rest)

    if verb in TOP_VERBS:
        repo = _repo_root()
        _seed_repo_local_caches(repo)
        os.environ["KACO_REPO"] = str(repo)
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(repo), os.environ.get("PYTHONPATH", "")])
        )
        os.execv(sys.executable, [sys.executable, "-m", TOP_VERBS[verb], *rest])

    sys.stderr.write(
        f"error: unknown verb {verb!r}. Run `kaco --help` for the verb list.\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
