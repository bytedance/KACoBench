#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""prepare_solver_workspace.py — build a CLEAN, answer-free workspace for a solver.

Given a KACoBench case folder (which contains both the public problem statement AND the
private oracle/answer files — torch_ref.py, input.py, meta.json, input.pt, fingerprint.json),
this tool stamps out a fresh workspace dir containing ONLY what a solver is allowed to see:

  * card.md            — the problem statement (public)
  * README_SOLVER.md   — how to submit + how to self-score
  * solution.py        — canonical submission path (written later by the solver)

It deliberately NEVER copies torch_ref.py / input.py / meta.json / input.pt / fingerprint.json
/ __pycache__ — so a solver living in the workspace cannot read the oracle, the seeds, or the
committed answer statistics.

Imported by kaco_handoff.py and kacobench/operations/context.py; it does not modify harness code.
"""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
from pathlib import Path


# Anti-cheat policy — SINGLE SOURCE OF TRUTH in kacobench/workspace_policy.py. We exec that
# file DIRECTLY (not `import kacobench.workspace_policy`) so this stdlib-only workspace builder
# need not pull in the torch-dependent package __init__. kaco_handoff.py imports the set from
# here, so the forbidden-name set is defined in ONE place.
def _load_workspace_policy():
    policy_path = (
        Path(__file__).resolve().parents[2] / "kacobench" / "workspace_policy.py"
    )
    spec = importlib.util.spec_from_file_location("_kaco_workspace_policy", policy_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"error: cannot load the workspace policy from {policy_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_policy = _load_workspace_policy()
# Files that live in a case folder but encode the ANSWER / ORACLE / seeds — never copy these.
# (kaco_handoff.py imports this set to power its post-build cleanliness gate.)
FORBIDDEN_NAMES = _policy.FORBIDDEN_NAMES
# The static "Implementation freedom" note, injected into README_SOLVER.md at the
# <<IMPLEMENTATION_FREEDOM>> marker. KACo is implementation-agnostic: it fixes only the submission's
# Python interface, keeps no import whitelist, and promises no preinstalled tool list (see
# kacobench/workspace_policy.py). kaco_handoff.py reuses this via the psw module.
implementation_freedom_markdown = _policy.implementation_freedom_markdown

# Default output dir: a portable temp location (no personal/home path baked in). Override with --out.
DEFAULT_OUT = str(Path(tempfile.gettempdir()) / "kaco_solver_workspace")

# Marker file written into every produced workspace. Its presence is what makes a later --force
# rebuild safe: prepare_workspace() will only rmtree an existing dir that carries this marker (i.e.
# one WE created) or is empty — never an arbitrary dir the user pointed --out/--ws at.
WORKSPACE_MARKER = ".kaco_workspace"

# The benchmark repo root (parent of this scripts/ dir). Solver workspaces / run artifacts must live
# OUTSIDE this tree, or a solver could reach a cases/... oracle folder via a parent path.
REPO_ROOT = Path(__file__).resolve().parents[2]


def assert_workspace_outside_repo(path: Path) -> Path:
    """Refuse a workspace/artifact path that is inside the benchmark repo tree.

    The whole answer boundary depends on the solver's workspace living OUTSIDE the repo (else it can
    read `cases/*/meta.json` via a parent dir). A config like ``run.workspace_dir: .`` or any path
    under REPO would silently break that. Every driver routes its resolved workspace/artifact root
    through here BEFORE creating it. There is deliberately NO opt-out flag: the guarantee is only
    meaningful if it cannot be waived, and a maintainer debugging in-repo can just point at a temp
    dir. Returns the resolved path so callers can use it directly.
    """
    path = path.resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise SystemExit(
            f"error: refusing to use {path} — it is inside the benchmark repo ({REPO_ROOT}). The "
            f"solver workspace MUST live outside the repo so a solver can never reach a cases/... "
            f"oracle folder. Use a path outside the repo (the default is a system temp dir)."
        )
    return path


def _assert_safe_to_clobber(out_dir: Path) -> None:
    """Refuse to shutil.rmtree a directory that is not clearly a disposable kaco workspace.

    --force triggers a recursive delete, so a mistyped --ws/--out (``.``, the repo root, ``$HOME``,
    ``/``) or a directory holding the user's own data (e.g. a batch artifact root) must be rejected
    BEFORE the delete. Safe iff: the dir is empty, OR it carries WORKSPACE_MARKER. Sensitive roots
    are rejected even if they somehow carry a marker.
    """
    out_dir = out_dir.resolve()
    # Never delete these, period.
    forbidden = {Path("/").resolve(), Path.home().resolve(), Path.cwd().resolve()}
    # The repo root (module REPO_ROOT) and its cases/ tree.
    forbidden.add(REPO_ROOT)
    forbidden.add((REPO_ROOT / "cases").resolve())
    if out_dir in forbidden or out_dir in REPO_ROOT.parents or out_dir == REPO_ROOT:
        raise SystemExit(
            f"error: refusing to --force-delete {out_dir} (a protected location). Point --out/--ws "
            f"at a disposable directory (a fresh path or a previous kaco workspace)."
        )
    # A non-empty dir must carry our marker to be clobbered; otherwise it may hold real data.
    has_marker = (out_dir / WORKSPACE_MARKER).is_file()
    is_empty = not any(out_dir.iterdir())
    if not (has_marker or is_empty):
        raise SystemExit(
            f"error: refusing to --force-delete {out_dir}: it is not empty and does not look like a "
            f"kaco workspace (no {WORKSPACE_MARKER} marker). If you really mean to wipe it, delete it "
            f"yourself first, or point --out/--ws at a fresh path."
        )


README_TEMPLATE = """# KACoBench solver workspace — `{case_name}`

This is a clean workspace for ONE benchmark case. The problem statement is in
[`card.md`](./card.md). You do NOT have access to the reference implementation, the private
formal/held-out inputs, their construction seeds, or measured grading results. The public quality
gate is stated in the card. Ordinary L1/L2 handoffs include one fixed materialized
`proxy_input.pt` used only by the self-score below.

## What to do

1. Read `card.md` for the task, shapes, interface, and quality gate.
2. Write a solution `.py` file that exposes a module-level `SOLUTION` class implementing
   the KacoSolution contract:

   ```python
   import torch

   class MySolution:
       solution_id = "my_solution"

       def __init__(self, case_context):
           # REQUIRED, UNTIMED one-time setup (e.g. quantize weights, build an index).
           # case_context has {{"meta": ..., "case_input": ...}}; its cost is NOT timed.
           ...

       def forward(self, case_input):
           # REQUIRED, TIMED. Return the tensor specified by card.md.
           # Some optimizer cards call forward once per step and require one delta tensor.
           ...

   SOLUTION = MySolution
   ```

   Most cases call `forward()` once per rollout. Evaluator-owned optimizer cards instead call it
   repeatedly with the current parameter/gradient and `reset` state, and require one delta tensor
   per call; persistent optimizer state belongs inside `SOLUTION`. The selected card is authoritative.

3. Save that file as `solution.py` in the workspace root.

## Implementation freedom

<<IMPLEMENTATION_FREEDOM>>

## How to score it

Your REAL score is computed outside this workspace by the official grader, on GPU against the
private oracle (real input tensors, real datasets, real per-case thresholds, and a held-out
anti-cheat recheck). You cannot run that grader from this workspace, and you should not need to.

Locally, PREDICT your score with the answer-free self-check shipped in this workspace. From the
workspace root, run it on your file:

```bash
python self_check.py solution.py
```

or equivalently:

```bash
python self_check.py --workspace . --submission solution.py
```

It reports RUN (does your SOLUTION import, construct, execute, and return a correctly-shaped output),
SPEED (your timed `forward()` speedup vs the public baseline on the fixed proxy input),
and DEVIATION against the public reference. Formal L1 uses `relative_l2` only and compares it with
the frozen INT8 baseline on the same input; other levels follow their selected card. Passing
self_check is necessary but not sufficient; the official grade is the one described above.

Fast-iteration knobs (fewer timing repeats for a quicker proxy) are passed through:

```bash
python self_check.py solution.py --n-warmup 1 --n-repeat 3
```

> Running `python self_check.py ...` by hand is a **dev self-check**: it uses whatever Python you
> invoke, which is fine for local iteration but is **not guaranteed to match the official grading
> environment**. The **official** flow (`kaco agent run`) pins the single official
> runtime, so its self-check uses the exact interpreter + toolchain the grader uses; a custom tool must
> be installed into that runtime to be visible to the real grade.
"""


TASK_ACCURACY_README_TEMPLATE = """# KACoBench solver workspace — `{case_name}` (downstream-task metric)

This is a clean workspace for ONE benchmark case. The problem statement is in
[`card.md`](./card.md). You do NOT have access to the reference implementation, the
real checkpoint, the eval datasets, the seeds, or the scoring thresholds' internals — only
the public card and the self-score command below.

## IMPORTANT: this is a downstream-TASK-METRIC case (not a tensor case)

Unlike the tensor cases, this case is NOT scored on output cosine / relative-L2 against a
reference tensor, and there is NO latency-repeat knob (`--n-repeat` does not apply here).
Instead:

- The case loads a REAL nn.Module from a pinned checkpoint and scores your solution on
  **absolute relative task-metric error** across the card's eval tasks (see `card.md`).
- Timing is measured on a single genuine forward/decode step; the score rewards speedup
  only if the task metric stays inside the gate.

### This requires a real checkpoint + GPU — it will NOT run on CPU

These cases load real model weights and run a real evaluation harness. You must score them
on a machine with the checkpoint available and a GPU. A plain `--device cpu` run will not
work (it is far too slow and the path expects CUDA).

## What to do

1. Read `card.md` for the task, model, eval tasks, accuracy gate, and exact interface.
2. Write a solution `.py` file that exposes a module-level `SOLUTION` class implementing
   the KacoSolution contract:

   ```python
   import torch

   class MySolution:
       solution_id = "my_solution"

       def __init__(self, case_context):
           # REQUIRED, UNTIMED one-time setup (e.g. quantize weights, build an index).
           # case_context has {{"meta": ..., "case_input": ...}}; its cost is NOT timed.
           ...

       def forward(self, case_input):
           # REQUIRED, TIMED. Must return output comparable to the reference module.
           ...

   SOLUTION = MySolution
   ```

3. Save that file as `solution.py` in this workspace root.

## Implementation freedom

<<IMPLEMENTATION_FREEDOM>>

## How to check it locally, and how it is really graded

This workspace ships a local proxy, `self_check.py`. Run it to confirm your solution
loads and runs, and to get a rough SPEED reading on your machine:

```bash
python self_check.py solution.py
```

For a downstream-task case the proxy will report that **ACCURACY is UNAVAILABLE locally** —
the eval datasets, labels, seeds, and the task-metric gate are withheld, so the formal
metric error cannot be computed here. That is expected.

Your real grade — the absolute relative task-metric error against the gate, the held-out
anti-cheat recheck, and the uncapped speedup score — is computed **by the benchmark maintainer
on a GPU machine with the real checkpoint and eval data**. You do not run that step; just
submit your solution file.

> Running `python self_check.py ...` by hand is a **dev self-check**: it uses whatever Python you
> invoke, fine for local iteration but **not guaranteed to match the official grading environment**.
> The **official** flow (`kaco agent run`) pins the single official runtime, so its
> self-check uses the exact interpreter + toolchain the grader uses.
"""


def prepare_workspace(
    case_dir: Path, out_dir: Path, *, force: bool = False, task_accuracy: bool = False
) -> Path:
    case_dir = case_dir.resolve()
    out_dir = out_dir.resolve()

    card = case_dir / "card.md"
    if not case_dir.is_dir():
        raise SystemExit(f"error: case folder not found: {case_dir}")
    if not card.is_file():
        raise SystemExit(
            f"error: {case_dir} has no card.md — is it a real case folder?"
        )

    if out_dir.exists():
        if not force:
            raise SystemExit(
                f"error: output dir already exists: {out_dir}\n"
                f"       re-run with --force to overwrite it."
            )
        # SAFETY: --force means shutil.rmtree(out_dir). Refuse to recursively delete anything that is
        # not clearly a disposable kaco workspace. A mistyped --ws . / repo root / $HOME, or a
        # pre-existing dir full of the user's data (e.g. a batch artifact root), must NOT be wiped.
        # We allow the delete ONLY when the dir carries our own marker (WORKSPACE_MARKER, written
        # below) or is empty. Sensitive roots are rejected outright.
        _assert_safe_to_clobber(out_dir)
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    # Marker: proves THIS tool created the dir, so a later --force may safely rebuild it.
    (out_dir / WORKSPACE_MARKER).write_text(
        "kaco solver workspace; safe to delete\n", encoding="utf-8"
    )

    # 1) Copy ONLY the public card. Never anything in FORBIDDEN_NAMES.
    shutil.copy2(card, out_dir / "card.md")

    # 2) The solver later writes root-level ``solution.py``. Do not create a placeholder: absence
    # unambiguously means that the agent has not produced a solution.

    template = TASK_ACCURACY_README_TEMPLATE if task_accuracy else README_TEMPLATE
    (out_dir / "README_SOLVER.md").write_text(
        template.format(case_name=case_dir.name).replace(
            "<<IMPLEMENTATION_FREEDOM>>", implementation_freedom_markdown()
        ),
        encoding="utf-8",
    )

    return out_dir
