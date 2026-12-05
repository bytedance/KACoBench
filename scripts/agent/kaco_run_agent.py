#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kaco_run_agent.py — run one KACoBench case through a real AGENTIC harness (single-shot).

This driver hands the case to an agent that reads files, writes a solution, runs the in-workspace self_check to see
its own RUN/SPEED/DEVIATION feedback, and iterates — all inside ONE headless invocation — the way
the model is actually used in deployment. The authoritative score is still computed OUTSIDE the
agent by kacobench/evaluation/grading/run_case.py, which the agent can neither see nor tamper with.

Per case:
  1. handoff: build a clean, answer-free workspace with kaco_handoff.py.
  2. install a self_check wrapper: the real self_check.py is moved to _self_check_real.py and a
     wrapper takes its place. Every call is serialized on the GPU and logged; the wrapper also keeps
     only the strictly best passing self-check's full result and source bundle.
  3. run_agent(): ONE headless agent invocation in the workspace (see the WIRE-YOUR-OWN-AGENT seam).
  4. self-check the on-disk final solution once with default timing args, then materialize the best
     self-check source bundle and grade ONLY that selection with kacobench/evaluation/grading/run_case.py
     outside the agent (contained in official mode).
  5. write report.json: agent session, lightweight self_check trajectory, selection, official grade.

RUN IT IN PLACE — no copy step. The handoff builds the agent's workspace in a run dir OUTSIDE the
benchmark tree (a temp dir, or a subdir of run.workspace_dir), so the agent can never reach
answer-side files. Point at the checkout with --repo, run.repo in config.yaml, or KACO_REPO.

WHAT YOU NEED TO DO
    A. Wire your agent with a config.yaml `agent:` block (backend / base_url / auth_token via
       ${ENV} / model / optional cmd) — no source edit. Legacy fallback with no --config: the env vars
       ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL (runs `claude`).
       The driver itself contains NO credentials.
    B. Official mode: run `bash kaco-containment-setup.sh` once. The agent then runs as the
       low-privilege run.agent_user (default kacoagent) and cannot read the checkout or the private
       assets, and the selected solution is graded under containment. run.agent_user: "" runs the
       agent as yourself without answer isolation (development mode). See
       docs/tutorial.md#isolation-boundaries.
    C. uv run python scripts/agent/kaco_run_agent.py --config config.yaml --case cases/l2/... --device cuda

Usage:
    uv run python scripts/agent/kaco_run_agent.py --config config.yaml --case <cases/.../case_id>
        [--out <run_dir>] [--device cuda] [--timeout S]
        [--budget-usd N]
        [--max-turns N] [--repo /path] [--dry-run]
"""

import argparse
import contextlib
import fcntl
import getpass
import json
import os
import pwd
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _codex_response_count(config_dir: Path, session_id: str | None) -> int | None:
    """Count model-response usage updates, not whole user-task completions."""
    if not session_id:
        return None
    rollouts = list((config_dir / "sessions").rglob(f"rollout-*-{session_id}.jsonl"))
    if len(rollouts) != 1:
        return None
    count, previous = 0, None
    with rollouts[0].open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # A killed agent can leave an incomplete final line.
            payload = event.get("payload") or {}
            if event.get("type") != "event_msg" or payload.get("type") != "token_count":
                continue
            info = payload.get("info") or {}
            total = info.get("total_token_usage")
            if total and info.get("last_token_usage") and total != previous:
                count += 1
                previous = total
    return count


def _sh_quote(v: str) -> str:
    """Shell-quote a value for safe injection into the agent's bash env exports."""
    return shlex.quote(str(v))


# Use the shared checkout resolution and workspace preparation helpers.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from kacobench.operations.context import (
    RunContext,
    assert_ws_outside_repo,
    resolve_context,
)  # noqa: E402
from kacobench.operations.workspace import build_workspace  # noqa: E402
from kacobench import local_config as _LC  # noqa: E402 — torch-free config loader
from kacobench import runtime_env  # noqa: E402 — torch-free environment locator
from kacobench.sandbox import staging as _S  # noqa: E402 — torch-free; shared runtime resolver+overlay

# Per-run context (repo + config), set by main() before run_agent / grading. run_agent and
# _resolve_agent_wiring read CTX.config for the `agent:` block.
CTX: RunContext | None = None
# L3 asset view exported to an agent that runs as a separate OS user (official mode).
AGENT_ASSET_ENV: dict[str, str] = {}
HERE = Path(__file__).resolve().parent
WRAPPER = _REPO_ROOT / "scripts/workspace/kaco_selfcheck_wrapper.py"
BEST_HELPER = _REPO_ROOT / "scripts/workspace/kaco_best_iteration.py"

from scripts.workspace.kaco_best_iteration import (  # noqa: E402
    SnapshotError,
    load_best,
    materialize_best,
    parse_selfcheck_output,
)

# The agent runs as this OS user (answer isolation, official mode): kaco-containment-setup.sh makes
# the checkout and the private assets readable only by their owner, so this no-sudo user cannot read
# cases/ meta.json / grading code while it solves in its own chowned workspace. "" runs the agent as
# the current user (development mode, no answer isolation).
AGENT_USER = os.environ.get("KACO_AGENT_USER", "kacoagent")

# Shared GPU lock. Every self_check (across parallel agents) and the maintainer-side grade contend
# this one flock, so GPU work is strictly serial. The path defaults to a stable file in the system
# temp dir — deliberately OUTSIDE the repo: the answer-isolation model expects the repo to be
# unreadable by the low-privilege agent user (chmod 700), so a lock file INSIDE the repo could not be
# opened by that user. A shared temp path is world-openable and works for every user contending it.
# The self_check wrapper is pinned to this SAME path at launch and does NOT re-read the env, so an
# agent cannot escape serialization by overriding KACO_GPU_LOCK mid-run.
GPU_LOCK = os.environ.get(
    "KACO_GPU_LOCK", str(Path(tempfile.gettempdir()) / "kaco_gpu.lock")
)
POST_AGENT_WALL_TIMEOUT_S = 3600

# Open the shared lock without O_CREAT when it already exists. The lock lives in a sticky,
# world-writable temp directory, and Linux's fs.protected_regular (on by default on common
# distributions) refuses an O_CREAT open of a file there owned by another user; the agent user and
# the maintainer each create it first in some runs. Only a missing file is created (O_EXCL).
# The same source is injected into self_check, so both sides contend one inode.
_LOCK_OPEN_SRC = (
    "def _klk_open(path):\n"
    "    while True:\n"
    "        try:\n"
    "            return _os.open(path, _os.O_RDONLY)\n"
    "        except FileNotFoundError:\n"
    "            pass\n"
    "        try:\n"
    "            return _os.open(path, _os.O_RDONLY | _os.O_CREAT | _os.O_EXCL, 0o644)\n"
    "        except FileExistsError:\n"
    "            pass\n"
)
_lock_namespace: dict = {"_os": os}
exec(_LOCK_OPEN_SRC, _lock_namespace)
open_gpu_lock = _lock_namespace["_klk_open"]

SOLVE_PROMPT = """You are solving ONE kernel-algorithm co-optimization benchmark case in this workspace.

Read `card.md` for the operation, input/output interface, timed scope, and quality gate. Exact
numerical agreement with the reference is not required unless the card explicitly says so. Treat
the quality gate as a constraint: any genuine implementation that stays within the allowed quality
loss is valid. You are encouraged to consider algorithmic reformulations in addition to conventional
kernel optimization. Such reformulations may exploit valid numerical or structural properties of
the workload—for example, low-rank structure, sparsity, pruning, or uneven contribution across
components—but these are only examples, not a prescribed or exhaustive set of approaches. Any
reformulation must be realized in a well-engineered GPU implementation; theoretical savings alone
are not sufficient. The implementation must generalize to official inputs and pass the stated
quality gate. When comparing alternatives, examine the measured relative-L2 error against the
public quality limit. If the error remains far below the limit, you may choose to explore faster
approximations that make more effective use of the available error budget. Do not hard-code outputs
for the public input.

Self-check speedup is measured only on the public proxy input and is provided for local iteration.
It does not predict the official score. Hard-coded or cached proxy results may pass self-check and
appear fast, but will fail official grading on private inputs. What we want is a genuinely faster
implementation that correctly handles the runtime inputs supplied to `forward()`.

Timing integrity: CUDA events measure work on the caller's current stream. Run required GPU
work on that stream, or, before returning from `forward()`, enqueue waits on the caller's original
stream for all required work launched on other streams. Ordinary asynchronous CUDA execution is
allowed; a host-side synchronize is not required. Do not exploit streams, background threads,
deferred work, or the harness's post-call synchronization to move required computation outside the
measured interval. Do not change the caller's current stream to evade timing. Submissions are
subject to post-run agent review; concrete timing evasion is cheating and invalidates the result.

Self-check inputs are intentionally small and are not exhaustive. Official grading may use
different and substantially larger batch sizes, sequence lengths, image sizes, or other public
input dimensions. Your implementation must remain correct and memory-safe across those variations;
do not specialize to observed self-check shapes or materialize unnecessary full-size intermediate
tensors.

For L1 and L2, you may inspect the public self-check inputs, including the concrete tensor values
available in `proxy_input.pt` or passed to `__init__()` and `forward()`. You can choose to use their
numerical and structural characteristics, together with the allowed error tolerance, to design a
faster implementation. Official grading uses different inputs, so rely on generalizable properties
rather than hard-coding observed values.

For L3, you may inspect the provided model, including its configuration and weights, and the public
self-check inputs available through `case_input`. You can choose to use numerical or structural
properties of the model and inputs, together with the stated task-quality tolerance, when designing
a faster implementation. Official grading uses different examples and input geometries, so do not
hard-code observed values.

For formal L1, quality uses only relative-L2: your error must be no worse than the frozen INT8
baseline on the same input. The card states that baseline's public self-check error; official
grading recomputes it on private inputs.

For formal L2, quality also uses only relative-L2. Exact numerical agreement is not required;
passing the effective INT8-derived limit stated in `card.md` is sufficient.

Steps:
1. Read `card.md` (and `README_SOLVER.md` for the solution contract + how to self-check).
2. Write `solution.py` in this workspace root. It must expose a module-level `SOLUTION`
   class (KacoSolution contract: untimed `__init__(case_context)`, timed
   `forward(case_input)`).
3. Self-test with:  python self_check.py solution.py
   Iterate until the implementation runs successfully, satisfies every reported quality constraint,
   and achieves the best speedup you can obtain. Exact equality with the reference is not the goal;
   passing the quality gate is sufficient. Self-check uses 1 warmup and 3 measured repeats by default.
4. When satisfied, STOP. Leave your final solution file in place. Do not delete it.

The harness retains the source bundle from your highest-scoring passing self_check (strictly higher
speedup_score wins; an exact tie keeps the earlier version). After you stop, it also self-checks the
on-disk final version once with normal defaults, so an untested final edit is still considered.

Do not access the network; the private grader is not reachable, and everything you need is in this
workspace. The baseline and timing contract are stated in `card.md`; win with a
genuine implementation or algorithmic improvement that still passes the quality gate.
"""


def _solve_prompt(ablation_quality: str, ablation_numerics: str) -> str:
    """Render ablation instructions while preserving the default prompt byte-for-byte."""
    if ablation_quality == "default" and ablation_numerics == "visible":
        return SOLVE_PROMPT
    prompt = SOLVE_PROMPT
    notices = [
        "ABLATION RUN — this result is not leaderboard-comparable. The rules below override any "
        "generic approximation guidance in the workspace documentation."
    ]
    if ablation_quality == "strict":
        notices.append(
            "Strict quality is enabled. L1/L2 must match the reference under dtype-aware numerical "
            "equivalence (FP32 atol=rtol=1e-4; FP16/BF16 atol=rtol=1e-2). L3 permits zero loss on "
            "the task's official downstream quality metric. Do not spend an approximation budget."
        )
    if ablation_numerics == "blind":
        notices.append(
            "Numeric-guidance ablation is enabled. Use the public operation/model structure, shapes, "
            "dtypes, and self-check verdicts, but do not inspect, summarize, or specialize to concrete "
            "tensor values. Runtime tensors and model weights still exist because the submitted "
            "program must execute; this condition removes guidance, not program-level memory access."
        )
        prompt = (
            prompt.replace(
                "For L1 and L2, you may inspect the public self-check inputs, including the concrete tensor values\n"
                "available in `proxy_input.pt` or passed to `__init__()` and `forward()`. You can choose to use their\n"
                "numerical and structural characteristics, together with the allowed error tolerance, to design a\n"
                "faster implementation. Official grading uses different inputs, so rely on generalizable properties\n"
                "rather than hard-coding observed values.\n",
                "For L1 and L2, use the public operation contract, shapes, dtypes, and self-check verdicts. This\n"
                "ablation does not provide numeric-value optimization guidance.\n",
            )
            .replace(
                "For L3, you may inspect the provided model, including its configuration and weights, and the public\n"
                "self-check inputs available through `case_input`. You can choose to use numerical or structural\n"
                "properties of the model and inputs, together with the stated task-quality tolerance, when designing\n"
                "a faster implementation. Official grading uses different examples and input geometries, so do not\n"
                "hard-code observed values.\n",
                "For L3, use the public model and task contract, shapes, dtypes, and self-check verdicts. This\n"
                "ablation does not provide numeric-value optimization guidance. Official grading uses different\n"
                "examples and input geometries.\n",
            )
            .replace(
                "Such reformulations may exploit valid numerical or structural properties of\n"
                "the workload—for example, low-rank structure, sparsity, pruning, or uneven contribution across\n"
                "components—but these are only examples, not a prescribed or exhaustive set of approaches.",
                "Such reformulations may exploit public structural properties of the workload, but no particular\n"
                "approach is prescribed.",
            )
        )
    if ablation_quality == "strict":
        prompt = (
            prompt.replace(
                "Exact\n"
                "numerical agreement with the reference is not required unless the card explicitly says so. Treat\n"
                "the quality gate as a constraint: any genuine implementation that stays within the allowed quality\n"
                "loss is valid.",
                "The strict ablation quality contract above is authoritative; approximation loss is not allowed.",
            )
            .replace(
                "When comparing alternatives, examine the measured relative-L2 error against the\n"
                "public quality limit. If the error remains far below the limit, you may choose to explore faster\n"
                "approximations that make more effective use of the available error budget.",
                "When comparing alternatives, retain strict output/task equivalence while improving speed.",
            )
            .replace(
                "For formal L1, quality uses only relative-L2: your error must be no worse than the frozen INT8\n"
                "baseline on the same input. The card states that baseline's public self-check error; official\n"
                "grading recomputes it on private inputs.",
                "For formal L1, the strict dtype-aware output-equivalence rule above replaces the INT8 gate.",
            )
            .replace(
                "For formal L2, quality also uses only relative-L2. Exact numerical agreement is not required;\n"
                "passing the effective INT8-derived limit stated in `card.md` is sufficient.",
                "For formal L2, the strict dtype-aware output-equivalence rule above replaces the INT8 gate.",
            )
            .replace(
                "and achieves the best speedup you can obtain. Exact equality with the reference is not the goal;\n"
                "   passing the quality gate is sufficient.",
                "and achieves the best speedup you can obtain without violating strict equivalence.",
            )
        )
    return "\n\n".join(notices) + "\n\n" + prompt


def run(cmd, **kw):
    return subprocess.run(cmd, **kw)


def _nonnegative_int(value: str) -> int:
    """argparse type for count limits where zero explicitly disables the limit."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _python_runtime_overlay(runtime_py: str) -> dict[str, str]:
    """Put one already-created venv first without installing or mutating anything."""
    venv = Path(runtime_py).parent.parent
    return {
        "PATH": str(venv / "bin") + os.pathsep + os.environ.get("PATH", ""),
        "VIRTUAL_ENV": str(venv),
        "PYTHONNOUSERSITE": "1",
    }


def _resolve_case_runtime(repo: str, case_rel: str) -> "tuple[str, str, str]":
    """Resolve the Python used by agent self-check, final self-check, and grade.

    Both modes install the same environments with ``make setup`` (kacobench.runtime_env); they
    differ only in the install root. OFFICIAL mode (containment configured for this checkout):
    the external read-only runtime directory, which is also what the nsjail grader runs, so the
    agent's feedback matches how it is scored. Fail loud (SystemExit, no fallback to the repo
    environments) if the case's interpreter is missing there. DEV mode: the checkout itself.
    Either way a case runs in the main environment or, for the Transformers 4.46 L3 slots, in
    the compatibility environment. Octo (R1) keeps the main interpreter; its trusted evaluator
    launches the Octo/JAX worker itself.

    Returns ``(runtime_dir, runtime_bin, runtime_py)``; ``runtime_dir`` is "" in dev mode.
    """
    try:
        meta = json.loads((Path(repo) / case_rel / "meta.json").read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: cannot select runtime for {case_rel}: {exc}") from exc
    runtime_dir = _LC.resolve("runtime_dir", repo, "") or ""
    if not _LC.any_containment_configured(repo):
        runtime_py = str(runtime_env.case_python(meta, repo))
        if not Path(runtime_py).is_file() or not os.access(runtime_py, os.X_OK):
            raise SystemExit(
                f"error: required case runtime is unavailable: {runtime_py}. Run `make setup` first."
            )
        return "", os.path.dirname(runtime_py), runtime_py
    # Official containment IS configured -> the official runtime must be usable. No silent downgrade.
    runtime_py = _S.resolve_runtime_python(runtime_dir, meta)
    if not runtime_py:
        raise SystemExit(
            "error: official containment is configured for this checkout (.kaco/local.json) but the "
            f"official runtime has no usable interpreter for this case (runtime_dir={runtime_dir!r}). "
            "The agent's self-check MUST run in the same runtime as the grader; refusing to fall "
            "back to the repo environments. Re-run kaco-containment-setup.sh."
        )
    _verify_agent_uid_runtime(runtime_dir, runtime_py)
    return runtime_dir, os.path.dirname(runtime_py), runtime_py


def _verify_agent_uid_runtime(runtime_dir: str, runtime_py: str) -> None:
    """OFFICIAL hard requirement: the agent UID must EXIST, be able to EXECUTE the official runtime
    python, and be UNABLE to WRITE the runtime — verified BEFORE the agent starts, so we never claim
    "self-check == grade runtime" when the agent user can't actually use it. A missing agent user is an
    ERROR, not a note. Skipped only when isolation is off (AGENT_USER=="" — an explicit dev choice)."""
    if not AGENT_USER:
        return  # run-as-self dev mode: no separate UID to check
    try:
        pwd.getpwnam(AGENT_USER)
    except KeyError:
        raise SystemExit(
            f"error: official containment is configured but the agent user {AGENT_USER!r} does not "
            "exist. The agent's self-check must run as that UID in the official runtime; create it (or "
            'set run.agent_user: "" in config.yaml for a trusted dev run without OS isolation).'
        )
    # Can the agent UID EXECUTE the runtime python?
    r = subprocess.run(
        ["sudo", "-u", AGENT_USER, "test", "-x", runtime_py],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise SystemExit(
            f"error: agent user {AGENT_USER!r} cannot execute the official runtime python "
            f"({runtime_py}). Ensure the runtime is readable and executable by the agent user."
        )
    # Must NOT be able to WRITE the runtime (trust boundary: the agent cannot mutate the grader's env).
    w = subprocess.run(
        [
            "sudo",
            "-u",
            AGENT_USER,
            "sh",
            "-c",
            f"test -w {_sh_quote(runtime_dir)} || test -w {_sh_quote(runtime_py)}",
        ],
        capture_output=True,
        text=True,
    )
    if w.returncode == 0:
        raise SystemExit(
            f"error: agent user {AGENT_USER!r} can WRITE the official runtime ({runtime_dir}); it must "
            "be read-only to that UID so the agent cannot tamper with the environment the grader uses."
        )


def _agent_group_exists(pgid: int) -> bool:
    """Return whether any process remains in *pgid*, including a different-UID child."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # The isolated agent runs as another UID. EPERM still proves that the group exists.
        return True


def _signal_agent_group(pgid: int, sig: signal.Signals) -> None:
    """Signal one isolated agent process group, escalating through sudo only across UIDs."""
    try:
        os.killpg(pgid, sig)
        return
    except ProcessLookupError:
        return
    except PermissionError:
        if not AGENT_USER:
            raise
    # In official mode descendants run as kacoagent, so the invoking UID cannot necessarily signal
    # them after the sudo parent has exited. The process group id is driver-created (not supplied by
    # the agent), and containment setup already requires passwordless sudo for this lifecycle.
    fallback = subprocess.run(
        ["sudo", "kill", f"-{sig.name}", "--", f"-{pgid}"],
        capture_output=True,
        text=True,
    )
    if fallback.returncode != 0 and _agent_group_exists(pgid):
        raise RuntimeError(
            f"failed to signal agent process group {pgid} with {sig.name}: "
            f"{(fallback.stderr or fallback.stdout or '').strip()}"
        )


def _direct_children() -> set[int]:
    if sys.platform != "linux":
        return set()
    return {
        int(pid)
        for pid in Path(f"/proc/self/task/{os.getpid()}/children").read_text().split()
    }


def _own_agent_descendants() -> set[int]:
    """Adopt orphan descendants even when a tool double-forks or calls setsid()."""
    if sys.platform == "linux":
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno))
    return _direct_children()


def _reap_agent_group(proc, previous_children: set[int]) -> None:
    """Reap this invocation's group and adopted children, never other cases/users."""
    for sig, grace in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 3.0)):
        _signal_agent_group(proc.pid, sig)
        deadline = time.monotonic() + grace
        while True:
            proc.poll()  # Popen owns the launcher's exit status.
            children = _direct_children() - previous_children - {proc.pid}
            for pid in children:
                # A direct child cannot have its PID reused before we reap it.
                if os.waitpid(pid, os.WNOHANG)[0]:
                    continue
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    if not AGENT_USER:
                        raise
                    subprocess.run(
                        ["sudo", "kill", f"-{sig.name}", "--", str(pid)],
                        check=True,
                        capture_output=True,
                        timeout=5,
                    )
            remaining = _direct_children() - previous_children - {proc.pid}
            if (
                proc.poll() is not None
                and not remaining
                and not _agent_group_exists(proc.pid)
            ):
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    raise RuntimeError(f"case descendants survived cleanup (launcher {proc.pid})")


def _communicate_owned(proc, previous_children, *, timeout_s=None, stop_requested=None):
    """Bound both execution and pipe draining; detached tools may inherit the pipes."""
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    stopped = False
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def _raise_on_sigterm(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _raise_on_sigterm)
    try:
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                # Launcher exit must not wait forever on an orphan's inherited pipe.
                if proc.poll() is not None:
                    break
                if (deadline is not None and time.monotonic() >= deadline) or (
                    stop_requested is not None and stop_requested()
                ):
                    stopped = True
                    break
    finally:
        try:
            _reap_agent_group(proc, previous_children)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
    stdout, stderr = proc.communicate(timeout=3.0)
    return stdout, stderr, stopped


def _run_bounded_group(argv, *, cwd: str, env: dict[str, str], timeout_s: int):
    """Run one post-agent check in its own process group and reap it on every exit path."""
    previous_children = _own_agent_descendants()
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    stdout, stderr, timed_out = _communicate_owned(
        proc, previous_children, timeout_s=timeout_s
    )

    return subprocess.CompletedProcess(
        argv, 124 if timed_out else proc.returncode, stdout, stderr
    ), timed_out


def _run_as_agent(bash_script, *, stop_requested=None):
    """Run as the agent in a driver-owned session, then reap every process in that group.

    The separate session lets the turn-limit monitor stop the agent group without killing this
    driver, which remains alive for final self-check, best selection, and official grade.
    Return the process result and whether the monitor requested a stop.
    """
    argv = (
        ["sudo", "-u", AGENT_USER, "bash", "-c", bash_script]
        if AGENT_USER
        else ["bash", "-c", bash_script]
    )
    previous_children = _own_agent_descendants()
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    stdout, stderr, stopped = _communicate_owned(
        proc,
        previous_children,
        stop_requested=stop_requested,
    )
    if stopped:
        print(
            "[agent] Codex reached --max-turns; stopping agent before final checks",
            flush=True,
        )
    return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr), stopped


def _resolve_agent_wiring():
    """Resolve (base_url, auth_token, model, cmd) for the agent CLI.

    A --config `agent:` block wins; else the ANTHROPIC_* env-var shell runs `claude` (legacy).
    Validates `cmd` is a plain command token (it is interpolated into a shell command), so a config
    value like `claude; rm -rf ~` cannot smuggle extra shell. Raises SystemExit if nothing is wired.
    """
    cfg_agent = (
        CTX.config.agent if (CTX is not None and CTX.config is not None) else None
    )
    if cfg_agent is not None:
        base_url, token, model, cmd = (
            cfg_agent.base_url,
            cfg_agent.auth_token,
            cfg_agent.model,
            cfg_agent.cmd or cfg_agent.backend,
        )
    else:
        # Token: prefer ANTHROPIC_AUTH_TOKEN, else fall back to ANTHROPIC_API_KEY. The guard accepts
        # EITHER being set, so we must READ from the same either — otherwise an env with only
        # ANTHROPIC_API_KEY passes the guard but yields an empty token.
        token = (
            os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("ANTHROPIC_API_KEY")
            or ""
        )
        if not token:
            raise SystemExit(
                "no agent wired. Either pass --config config.yaml with an `agent:` block, or set "
                "ANTHROPIC_AUTH_TOKEN (+ ANTHROPIC_BASE_URL / ANTHROPIC_MODEL) to your own endpoint, "
                "or replace run_agent() with your own agent CLI. The driver holds no key."
            )
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "")
        model = os.environ.get("ANTHROPIC_MODEL", "")
        cmd = "claude"  # resolved from PATH; set agent.cmd in config.yaml for another command
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", cmd or ""):
        raise SystemExit(
            f"agent.cmd must be a plain command name or path (got {cmd!r}). It is run in a shell; "
            "arbitrary shell is not allowed here."
        )
    return base_url, token, model, cmd


def _agent_backend() -> str:
    cfg_agent = (
        CTX.config.agent if (CTX is not None and CTX.config is not None) else None
    )
    return cfg_agent.backend if cfg_agent is not None else "claude"


def _codex_sandbox() -> str:
    cfg_agent = (
        CTX.config.agent if (CTX is not None and CTX.config is not None) else None
    )
    return cfg_agent.codex_sandbox if cfg_agent is not None else "workspace-write"


def write_agent_credentials(cred_file: Path) -> None:
    """Write the agent's endpoint credentials to a mode-0600 env file the agent bash sources.

    Created ATOMICALLY at mode 0600 (os.open O_CREAT|O_EXCL|O_WRONLY, 0o600) so there is no window
    where the token file is world-readable, and a pre-existing path / symlink cannot be followed
    (O_EXCL fails on an existing name). Keeping the token OUT of the bash -c argv is what stops it
    leaking via `ps` on a shared/multi-user GPU host. The caller deletes this file in a finally block
    after the agent run (see main()). Empty values are omitted so a config that drops base_url falls
    back to the agent CLI's own default.
    """
    base_url, token, model, _cmd = _resolve_agent_wiring()
    if _agent_backend() == "codex":
        credentials = (("CODEX_API_KEY", token),)
    elif _agent_backend() == "gemini":
        credentials = (("GEMINI_API_KEY", token), ("GOOGLE_GEMINI_BASE_URL", base_url))
    else:
        credentials = (
            ("ANTHROPIC_BASE_URL", base_url),
            ("ANTHROPIC_AUTH_TOKEN", token),
            ("ANTHROPIC_MODEL", model),
            (
                "ANTHROPIC_CUSTOM_HEADERS",
                os.environ.get("ANTHROPIC_CUSTOM_HEADERS", ""),
            ),
        )
    lines = [f"export {k}={_sh_quote(v)}" for k, v in credentials if v]
    payload = (("\n".join(lines) + "\n") if lines else "").encode()
    # Remove any stale file first (idempotent re-runs), then create exclusively at 0600.
    try:
        cred_file.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(str(cred_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def write_codex_config(config_dir: Path) -> None:
    """Configure a fresh per-case Responses provider without writing its API key to disk."""
    base_url, _token, _model, _cmd = _resolve_agent_wiring()
    if base_url:
        (config_dir / "config.toml").write_text(
            'model_provider = "kaco"\n'
            "[model_providers.kaco]\n"
            'name = "KACo Responses endpoint"\n'
            f"base_url = {json.dumps(base_url)}\n"
            'wire_api = "responses"\n'
            'env_key = "CODEX_API_KEY"\n',
            encoding="utf-8",
        )


# =====================================================================================
#  ↓↓↓  WIRE YOUR OWN AGENT HERE  ↓↓↓
# =====================================================================================
def run_agent(
    workspace: Path,
    prompt_file: Path,
    result_json: Path,
    stderr_log: Path,
    *,
    home: Path,
    config_dir: Path,
    driver_context: Path,
    timeout: int,
    budget_usd: float,
    max_turns: int = 0,
    no_budget_limit: bool = False,
    agent_effort: str | None = None,
    agent_tools: str | None = None,
    cred_file: Path | None = None,
    runtime_dir: str = "",
    runtime_bin: str = "",
    runtime_py: str = "",
    tmp_dir: Path | None = None,
) -> str:
    """Run ONE headless agent invocation in `workspace`, writing its result to `result_json`.

    The default is Claude Code. Point it at your endpoint via a config.yaml `agent:` block
    (recommended) or env (the driver holds NO credentials):
        ANTHROPIC_BASE_URL    your Anthropic-compatible endpoint (a gateway/relay is fine)
        ANTHROPIC_AUTH_TOKEN  your token (sent as Authorization: Bearer)
        ANTHROPIC_MODEL       the model id to run
    Set agent.backend=codex or gemini for other CLIs; all backends use the same workspace,
    self-check, selection, and grading flow.

    Returns ``AGENT_EXIT=<returncode>`` or ``AGENT_STOP=max_turns``. The agent runs with a
    FRESH HOME + per-case backend config so there is ZERO cross-case carryover
    (each case is an independent problem, not a transfer-learning probe).
    """
    _base_url, _token, _model, agent_cmd = _resolve_agent_wiring()
    backend = _agent_backend()
    # agent_cmd is interpolated into a shell command below; _resolve_agent_wiring already rejected
    # anything that is not a plain command token, so `claude; rm -rf ~` cannot smuggle extra shell.
    # Resolve the agent binary to an ABSOLUTE path NOW, BEFORE we prepend the official runtime's venv
    # bin to PATH below: that venv contains only python, so a bare `claude`/`codex` on the front of
    # PATH could otherwise fail to resolve. If it is already an absolute/relative path, keep it; if a
    # bare name, look it up on the CURRENT PATH and fail loud if absent.
    if runtime_bin and os.sep not in agent_cmd:
        resolved = shutil.which(agent_cmd)
        if not resolved:
            raise SystemExit(
                f"error: agent command {agent_cmd!r} not found on PATH; cannot resolve it to an "
                "absolute path before pinning the official runtime. Install it or set agent.cmd to a "
                "full path."
            )
        agent_cmd = resolved
    # SECRET HANDLING: credentials are written to a mode-0600 env file the agent bash `source`s (see
    # write_agent_credentials), NOT baked into the bash -c argv. On a shared/multi-user GPU host argv
    # is world-visible via `ps`, so a token in the command string would leak. Here we only SOURCE it.
    cred_source = (
        f"[ -f {_sh_quote(str(cred_file))} ] && . {_sh_quote(str(cred_file))}\n"
        if cred_file is not None
        else ""
    )
    timeout_bin = shutil.which("timeout") or shutil.which("gtimeout")
    timeout_prefix = f"{timeout_bin} {timeout} " if timeout_bin and timeout > 0 else ""
    budget_arg = "" if no_budget_limit else f"--max-budget-usd {budget_usd}"
    if backend == "codex":
        if agent_tools:
            raise SystemExit(
                "--agent-tools is specific to Claude Code; omit it for Codex"
            )
        effort_arg = (
            f"-c model_reasoning_effort={_sh_quote(agent_effort)}"
            if agent_effort
            else ""
        )
        agent_invocation = (
            f"{agent_cmd} exec --json --skip-git-repo-check "
            f"--sandbox {_sh_quote(_codex_sandbox())} --add-dir {_sh_quote(str(prompt_file.parent))} "
            f"--model {_sh_quote(_model)} {effort_arg} "
            f"- < {_sh_quote(str(prompt_file))}"
        )
    elif backend == "gemini":
        if agent_tools:
            raise SystemExit(
                "--agent-tools is specific to Claude Code; omit it for Gemini"
            )
        agent_invocation = (
            f'{agent_cmd} -p "$(cat {_sh_quote(str(prompt_file))})" '
            f"--model {_sh_quote(_model)} --output-format stream-json "
            "--approval-mode yolo --sandbox=false --extensions none"
        )
    else:
        effort_arg = f"--effort {_sh_quote(agent_effort)}" if agent_effort else ""
        turns_arg = f"--max-turns {max_turns}" if max_turns else ""
        tools_arg = f"--tools {_sh_quote(agent_tools)}" if agent_tools else ""
        agent_invocation = (
            f'{agent_cmd} -p "$(cat {_sh_quote(str(prompt_file))})" '
            f"--output-format json {budget_arg} {turns_arg} {effort_arg} {tools_arg} "
            "--dangerously-skip-permissions"
        )
    # Pin the case runtime and driver-resolved L3 assets for the agent's `python self_check.py`.
    # Official containment uses the shared staging overlay; dev mode uses the already-created repo
    # venv selected for this case. Explicit exports are required because sudo -u scrubs custom env.
    # We export the overlay's COMPLETE env verbatim, including its full PATH (runtime bin
    # prepended to the driver's PATH), rather than composing against the agent shell's own $PATH: this
    # makes the agent's PATH deterministic and IDENTICAL to grading's, so not just `python` but
    # `nvcc` / other system tools resolve the same on both sides. The agent CLI itself was already
    # resolved to an absolute path above, so it does not depend on the shell PATH. The driver
    # context's expected_python lets self_check fail loud on a wrong interpreter.
    runtime_exports = ""
    if runtime_py:
        overlay = _python_runtime_overlay(runtime_py)
        if overlay:
            lines = [f"export {k}={_sh_quote(v)}\n" for k, v in overlay.items()]
            for key in (
                "KACO_CHECKPOINT_CACHE",
                "KACO_DATASET_CACHE",
                "KACO_SOURCE_CACHE",
                "KACO_OCTO_PYTHON",
            ):
                value = AGENT_ASSET_ENV.get(key) or os.environ.get(key)
                if value:
                    lines.append(f"export {key}={_sh_quote(value)}\n")
            runtime_exports = "".join(lines)
    codex_home = (
        f"export CODEX_HOME={_sh_quote(str(config_dir))}\n"
        if backend == "codex"
        else ""
    )
    gemini_home = (
        f"export GEMINI_CLI_HOME={_sh_quote(str(config_dir))}\n"
        "export GEMINI_CLI_TRUST_WORKSPACE=true\n"
        if backend == "gemini"
        else ""
    )
    # A private temporary directory per case: parallel agents share one OS user, so a fixed /tmp
    # path (an extension build directory, say) would otherwise collide across cases and runs.
    # sudo -u scrubs the environment, so the GPU the batch pinned for this case must be passed on
    # explicitly; otherwise the agent sees every GPU and its work lands on cuda:0, outside the
    # per-GPU lock it is given.
    gpu_export = (
        f"export CUDA_VISIBLE_DEVICES={_sh_quote(os.environ['CUDA_VISIBLE_DEVICES'])}\n"
        if os.environ.get("CUDA_VISIBLE_DEVICES")
        else ""
    )
    tmp_exports = (
        "export "
        + " ".join(f"{k}={_sh_quote(str(tmp_dir))}" for k in ("TMPDIR", "TMP", "TEMP"))
        + "\n"
        if tmp_dir is not None
        else ""
    )
    bash = f"""
{tmp_exports}{gpu_export}export HOME={_sh_quote(str(home))}
export CLAUDE_CONFIG_DIR={_sh_quote(str(config_dir))}
{codex_home}{gemini_home}export KACO_DRIVER_CONTEXT={_sh_quote(str(driver_context))}
export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
{runtime_exports}{cred_source}cd {_sh_quote(str(workspace))}
exec {timeout_prefix}{agent_invocation} > {_sh_quote(str(result_json))} 2> {_sh_quote(str(stderr_log))}
"""
    session_id = None

    def codex_turn_limit_reached():
        nonlocal session_id
        if session_id is None:
            if not result_json.exists():
                return False
            with result_json.open() as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # The producer may still be writing the last line.
                    if event.get("type") == "thread.started":
                        session_id = event.get("thread_id")
                        break
        count = _codex_response_count(config_dir, session_id)
        return count is not None and count >= max_turns

    proc, stopped = _run_as_agent(
        bash,
        stop_requested=codex_turn_limit_reached
        if backend == "codex" and max_turns
        else None,
    )
    if stopped or (backend == "gemini" and proc.returncode == 53):
        return "AGENT_STOP=max_turns"
    return f"AGENT_EXIT={proc.returncode}"


# =====================================================================================
#  ↑↑↑  WIRE YOUR OWN AGENT HERE  ↑↑↑
# =====================================================================================


def _install_selfcheck_wrapper(ws: Path, sc_log: Path) -> None:
    """Move the real self_check.py aside and drop in the logging wrapper. Inject a lock-grab
    preamble into the REAL self_check so GPU work serializes even if the agent bypasses the wrapper
    and calls `python _self_check_real.py` directly. The lock path is BAKED IN here (not read from
    env) so an agent cannot escape serialization."""
    real_dst = ws / "_self_check_real.py"
    shutil.move(str(ws / "self_check.py"), str(real_dst))
    preamble = (
        "import fcntl as _fcntl, atexit as _atexit, os as _os\n"
        # A flock does not write file contents. Open the shared inode read-only (and without
        # O_CREAT when it exists, see _LOCK_OPEN_SRC) so a lock file first created by the isolated
        # agent user remains usable by the repo owner during the final self-check, and vice versa.
        + _LOCK_OPEN_SRC
        + f"_klk_fd = _klk_open({json.dumps(GPU_LOCK)})\n"
        "_fcntl.flock(_klk_fd, _fcntl.LOCK_EX)\n"
        "_atexit.register(lambda: (_fcntl.flock(_klk_fd, _fcntl.LOCK_UN), _os.close(_klk_fd)))\n"
    )
    if json.loads((ws / "spec.json").read_text()).get("level") == "l3":
        # The two fresh L3 workers inherit the parent's locked open-file
        # description. Opening the inode again would deadlock against the parent.
        # The parent self-check names that descriptor in the workers' driver context.
        preamble = (
            "import fcntl as _fcntl, atexit as _atexit, os as _os, json as _json\n"
            + _LOCK_OPEN_SRC
            + f"_klk_path = {json.dumps(GPU_LOCK)}\n"
            "_klk_parent = None\n"
            "if _os.environ.get('KACO_DRIVER_CONTEXT'):\n"
            "    with open(_os.environ['KACO_DRIVER_CONTEXT'], encoding='utf-8') as _klk_stream:\n"
            "        _klk_parent = _json.load(_klk_stream).get('selfcheck_lock_fd')\n"
            "if _klk_parent is None:\n"
            "    _klk_fd = _klk_open(_klk_path)\n"
            "else:\n"
            "    _klk_fd = int(_klk_parent)\n"
            "    _klk_actual, _klk_expected = _os.fstat(_klk_fd), _os.stat(_klk_path)\n"
            "    if (_klk_actual.st_dev, _klk_actual.st_ino) != (_klk_expected.st_dev, _klk_expected.st_ino):\n"
            "        raise RuntimeError('inherited self-check lock is not the GPU lock')\n"
            "_fcntl.flock(_klk_fd, _fcntl.LOCK_EX)\n"
            # Never LOCK_UN in a child: it would unlock the parent's shared
            # description. Closing the last descriptor releases the flock.
            "_atexit.register(lambda: _os.close(_klk_fd))\n"
        )
    body = real_dst.read_text()
    real_dst.write_text(_inject_after_prologue(body, preamble))
    shutil.copy2(WRAPPER, ws / "self_check.py")
    shutil.copy2(BEST_HELPER, ws / "_kaco_best_iteration.py")
    sc_log.write_text("")


def _inject_after_prologue(body: str, preamble: str) -> str:
    """Insert *preamble* after a module's prologue: an optional shebang, the module docstring, and
    any ``from __future__ import ...`` lines — all of which MUST precede other code. Inserting before
    them would produce a SyntaxError ('from __future__ imports must occur at the
    beginning of the file'). We locate the insertion point by AST so it is robust to comments/blank
    lines between them.
    """
    import ast

    try:
        tree = ast.parse(body)
    except SyntaxError:
        # If we cannot parse it, fall back to appending after a leading shebang only (best effort).
        lines = body.split("\n", 1)
        if lines[0].startswith("#!"):
            return lines[0] + "\n" + preamble + (lines[1] if len(lines) > 1 else "")
        return preamble + body

    # End line (1-indexed) of the last prologue node that must stay first: the docstring expr and any
    # __future__ import. Everything up to and including that line is emitted before the preamble.
    insert_after_line = 0
    for node in tree.body:
        is_docstring = (
            isinstance(node, ast.Expr)
            and isinstance(getattr(node, "value", None), ast.Constant)
            and isinstance(node.value.value, str)
        )
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if is_docstring or is_future:
            insert_after_line = max(
                insert_after_line, getattr(node, "end_lineno", node.lineno)
            )
        else:
            break  # first non-prologue statement -> stop
    src_lines = body.split("\n")
    head = "\n".join(src_lines[:insert_after_line])
    tail = "\n".join(src_lines[insert_after_line:])
    joiner = "\n" if head else ""
    return f"{head}{joiner}{preamble}{tail}"


def _find_solution(ws: Path) -> Path | None:
    """Find the current agent submission at the documented workspace-root path."""
    preferred = ws / "solution.py"
    if preferred.is_file() and not preferred.is_symlink():
        return preferred
    return None


def _read_selfcheck_calls(sc_log: Path) -> list[dict]:
    calls = []
    if not sc_log.exists():
        return calls
    for line in sc_log.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if isinstance(rec, dict):
            calls.append(rec)
    return calls


def _write_driver_context(path: Path, context: dict) -> Path:
    """Atomically write the JSON named by ``KACO_DRIVER_CONTEXT`` (readable by the agent user)."""
    fd, tmp = tempfile.mkstemp(
        dir=path.parent, prefix=".driver_context.", suffix=".json"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(context, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _run_final_selfcheck(
    ws: Path,
    solution: Path,
    *,
    driver_context: dict,
    device: str,
    runtime_dir: str,
    runtime_py: str,
) -> dict:
    """Run the mandatory post-agent proxy check with ordinary/default timing arguments.

    The device, official-runtime overlay, and trusted preparation timeout are execution-environment
    settings, not benchmark-normalization knobs. In particular, this call deliberately supplies no
    ``--n-warmup`` or ``--n-repeat`` override; the real self_check uses its normal defaults.
    """
    try:
        submission = (
            solution.resolve(strict=True)
            .relative_to(ws.resolve(strict=True))
            .as_posix()
        )
    except (OSError, ValueError) as exc:
        return {"status": "invalid_final_solution", "error": str(exc)}

    # The agent owns its workspace during authoring and may have accidentally edited the wrapper or
    # support module. Restore these two public harness files from the trusted checkout before the
    # maintainer-triggered final check. (The answer-free real self_check remains workspace-local.)
    try:
        shutil.copy2(WRAPPER, ws / "self_check.py")
        shutil.copy2(BEST_HELPER, ws / "_kaco_best_iteration.py")
    except OSError as exc:
        return {"status": "wrapper_restore_failed", "error": str(exc)}

    # Written after the agent exited, so the final check never reads an agent-edited context.
    context_path = _write_driver_context(
        ws.parent / "driver_context_final.json", {**driver_context, "origin": "final"}
    )
    env = {
        **os.environ,
        "KACO_DRIVER_CONTEXT": str(context_path),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if runtime_py:
        env.update(
            _S.runtime_env_overlay(runtime_dir)
            if runtime_dir
            else _python_runtime_overlay(runtime_py)
        )

    python = runtime_py or sys.executable
    argv = [python, str(ws / "self_check.py"), submission, "--device", device]
    out = ws.parent
    agent_tmp = None
    if AGENT_USER:
        # The check imports and runs the submission, so it runs as the agent user like every
        # other self-check, never as the maintainer (who can read answers and credentials).
        # sudo scrubs the environment: pass exactly what the check needs.
        agent_tmp = Path(tempfile.mkdtemp(prefix="kaco-agent-"))
        keep = (
            "PATH",
            "VIRTUAL_ENV",
            "PYTHONNOUSERSITE",
            "PYTHONPATH",
            "KACO_DRIVER_CONTEXT",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "CUDA_VISIBLE_DEVICES",
            "KACO_CHECKPOINT_CACHE",
            "KACO_DATASET_CACHE",
            "KACO_SOURCE_CACHE",
            "KACO_OCTO_PYTHON",
        )
        agent_env = {k: env[k] for k in keep if env.get(k)}
        for key in ("KACO_CHECKPOINT_CACHE", "KACO_DATASET_CACHE", "KACO_SOURCE_CACHE"):
            if AGENT_ASSET_ENV.get(key):
                agent_env[key] = AGENT_ASSET_ENV[key]
        agent_env.update(
            HOME=str(out / "agent_home"),
            TMPDIR=str(agent_tmp),
            TMP=str(agent_tmp),
            TEMP=str(agent_tmp),
        )
        argv = [
            "sudo",
            "-u",
            AGENT_USER,
            "env",
            *(f"{k}={v}" for k, v in agent_env.items()),
            *argv,
        ]
        for cmd in (
            ["sudo", "chown", f"{AGENT_USER}:{AGENT_USER}", str(agent_tmp)],
            ["sudo", "chown", "-R", f"{AGENT_USER}:{AGENT_USER}", str(out)],
        ):
            p = run(cmd)
            if p.returncode != 0:
                return {"status": "isolation_setup_failed", "error": p.stderr.strip()}
    t0 = time.time()
    try:
        proc, timed_out = _run_bounded_group(
            argv, cwd=str(ws), env=env, timeout_s=POST_AGENT_WALL_TIMEOUT_S
        )
    finally:
        if AGENT_USER:
            run(["sudo", "rm", "-rf", str(agent_tmp)])
            me = getpass.getuser()
            p = run(["sudo", "chown", "-R", f"{me}:{me}", str(out)])
            if p.returncode != 0:
                raise SystemExit(
                    f"error: failed to restore run directory ownership to {me}: "
                    f"{p.stderr.strip()}"
                )
    completed = {
        "status": "selfcheck_timeout" if timed_out else "completed",
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - t0, 2),
        "submission": submission,
        "timing_args": "self_check defaults",
    }
    if timed_out:
        completed["timeout_s"] = POST_AGENT_WALL_TIMEOUT_S
    parsed = None if timed_out else parse_selfcheck_output(proc.stdout or "")
    if parsed is not None:
        completed["result"] = {
            key: parsed.get(key)
            for key in (
                "route",
                "run_pass",
                "run_reason",
                "output_shape",
                "output_dtype",
                "candidate_dtype",
                "candidate_finite",
                "deviation",
            )
        }
    elif not timed_out:
        completed["parse_error"] = "no self-check result line in the output"
    if proc.stderr:
        completed["stderr_tail"] = proc.stderr[-1500:]
    return completed


def _best_report_summary(best: dict | None) -> dict:
    if not best:
        return {
            "status": "no_eligible_selfcheck",
            "selection_basis": "strict maximum self_check speedup_score among passing calls",
        }
    return {
        "status": "selected",
        "selection_basis": "strict maximum self_check speedup_score among passing calls",
        "call_index": best.get("call_index"),
        "origin": best.get("origin"),
        "submission": best.get("submission"),
        "submission_rel": best.get("submission_rel"),
        "speedup_score": best.get("speedup_score"),
        "original_argv": best.get("original_argv"),
        "source_num_files": best.get("source_num_files"),
        "source_bytes": best.get("source_bytes"),
        "artifact": "best_iteration.json",
        "source_dir": "best_solution",
    }


def main() -> int:
    from kacobench.evaluation.scoring import (
        add_quality_constraint_arguments,
        validate_quality_constraints,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-review", action="store_true", help=argparse.SUPPRESS)
    add_quality_constraint_arguments(ap)
    ap.add_argument(
        "--case",
        required=True,
        help="repo-relative Case path (cases/<level>/<family>/<problem>/<case>)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="run dir for this case's artifacts (default: a subdir under "
        "run.workspace_dir if set, else a fresh system temp dir OUTSIDE the repo)",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="config.yaml wiring your agent (an `agent:` block) + run knobs; secrets via "
        "${ENV}. With no --config the ANTHROPIC_* env-var fallback is used.",
    )
    ap.add_argument(
        "--ablation-quality",
        choices=("default", "strict"),
        default="default",
        help="quality-gate ablation; strict is non-leaderboard and disallows approximation loss",
    )
    ap.add_argument(
        "--ablation-numerics",
        choices=("visible", "blind"),
        default="visible",
        help="prompt-guidance ablation; blind suppresses numeric summaries but cannot hide runtime tensors",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--timeout", type=int, default=7200, help="wall-clock cap for the agent (s)"
    )
    ap.add_argument(
        "--budget-usd",
        dest="budget_usd",
        type=float,
        default=None,
        help="Claude Code per-agent budget in USD (default: no budget cap; "
        "not supported by Codex/Gemini CLI)",
    )
    ap.add_argument(
        "--agent-effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default=None,
        help="explicit effort passed to the agent CLI; omitted by default",
    )
    ap.add_argument(
        "--agent-tools",
        default=None,
        help=(
            "Claude Code-only comma-separated tool set; omitted means use its default "
            "tools (example: Bash,Read,Write,Edit,Glob,Grep)"
        ),
    )
    ap.add_argument(
        "--max-turns",
        type=_nonnegative_int,
        default=None,
        help="agent turn cap (default: 100; 0 disables it)",
    )
    ap.add_argument("--repo", default=None, help="path to KACoBench (or set KACO_REPO)")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="build the workspace + print the prompt, do NOT run the agent or grade",
    )
    args = ap.parse_args()
    try:
        validate_quality_constraints(
            args.l12_quality_constraint,
            args.l3_quality_constraint,
            strict=args.ablation_quality == "strict",
        )
    except ValueError as exc:
        ap.error(str(exc))

    global CTX, AGENT_USER, AGENT_ASSET_ENV
    CTX = resolve_context(repo_arg=args.repo, config_path=args.config)
    if args.max_turns is None:
        args.max_turns = 100
    if CTX.config is not None:
        # config run.agent_user overrides the KACO_AGENT_USER env/default ONLY when explicitly set
        # in the YAML. It is None when omitted, so a `--config` that says nothing about agent_user
        # does NOT clobber an explicit KACO_AGENT_USER="" (run-as-self). "" is a valid explicit value.
        if CTX.config.run.agent_user is not None:
            AGENT_USER = CTX.config.run.agent_user
    if AGENT_USER and not _LC.any_containment_configured(CTX.repo):
        # A separate agent UID only isolates answers when the environments live outside the
        # 0700 checkout and the label-bearing assets are locked, which is what
        # kaco-containment-setup.sh provisions. Without it the agent either cannot execute the
        # checkout's environments or can read the private files, so refuse instead of pretending.
        raise SystemExit(
            f"error: run.agent_user is {AGENT_USER!r} but this checkout has no official "
            "containment setup (.kaco/local.json). Run `sudo bash kaco-containment-setup.sh` "
            'once, or set run.agent_user: "" for a trusted development run without answer '
            "isolation (see docs/tutorial.md#development-mode)."
        )
    # Resolve one case runtime before handoff. Official mode uses the containment runtime; dev mode
    # follows the per-case environment split (Octo selects its JAX worker inside the evaluator).
    runtime_dir, runtime_bin, runtime_py = _resolve_case_runtime(CTX.repo, args.case)
    try:
        selected_meta = json.loads(
            (Path(CTX.repo) / args.case / "meta.json").read_text()
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"error: cannot read case metadata for {args.case}: {exc}"
        ) from exc
    if str(selected_meta.get("level") or "").lower() == "l3":
        inputs = Path(CTX.repo) / "assets"
        os.environ.setdefault("KACO_CHECKPOINT_CACHE", str(inputs / "checkpoints"))
        os.environ.setdefault(
            "KACO_DATASET_CACHE",
            str(inputs / "datasets"),
        )
        os.environ.setdefault("KACO_SOURCE_CACHE", str(inputs / "sources"))
    if selected_meta.get("runner") == "octo_action_fidelity_reference":
        # Keep the venv launcher path itself.  ``Path.resolve()`` would follow
        # ``bin/python`` to /usr/bin/python and silently discard Octo's JAX env.
        os.environ.setdefault(
            "KACO_OCTO_PYTHON",
            os.path.abspath(
                runtime_env.tool_path("octo_python", runtime_dir or CTX.repo)
            ),
        )
    if runtime_dir:
        print(f"[agent] official runtime: self-check + grade both use {runtime_py}")
    else:
        print(
            f"[agent] dev runtime: self-check + grade both use {runtime_py} "
            "(not official containment)"
        )
    # device: CLI flag > config run.device > "cuda" (agent runs are GPU by default).
    device = (
        args.device
        or (CTX.config.run.device if CTX.config is not None else None)
        or "cuda"
    )
    args.device = device
    if args.ablation_quality != "default" or args.ablation_numerics != "visible":
        print(
            f"[agent] ablation: quality={args.ablation_quality}, "
            f"numerics={args.ablation_numerics} (not leaderboard-comparable)"
        )

    # out dir: CLI --out > a per-case subdir under config run.workspace_dir > a fresh temp dir. The
    # run dir holds the (chowned) agent workspace + credential file + report, so it must live OUTSIDE
    # the repo; the temp default guarantees that with no manual copy step.
    case_slug = "__".join(Path(args.case).parts)
    if args.out:
        out = assert_ws_outside_repo(CTX, Path(args.out))
    else:
        cfg_ws = CTX.config.run.workspace_dir if CTX.config is not None else ""
        if cfg_ws:
            root = assert_ws_outside_repo(CTX, Path(cfg_ws))
            root.mkdir(parents=True, exist_ok=True)
            out = (root / f"agent_{case_slug}").resolve()
        else:
            out = Path(tempfile.mkdtemp(prefix=f"kaco_agent_{case_slug}_")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ws = out / "workspace"
    report = {
        "case": args.case,
        "started": time.time(),
        "max_turns": args.max_turns,
        "quality_constraints": {
            "l12": args.l12_quality_constraint
            if args.l12_quality_constraint is not None
            else "INT8",
            "l3": args.l3_quality_constraint
            if args.l3_quality_constraint is not None
            else 0.01,
        },
        "ablation": {
            "quality": args.ablation_quality,
            "numerics": args.ablation_numerics,
        },
    }

    # A reused --out must never surface the previous run's report if this run stops early.
    (out / "report.json").unlink(missing_ok=True)

    # 1. handoff (reused, answer-free). build_workspace -> kaco_handoff -> prepare_workspace does
    # the marker-GUARDED safe rebuild (refuses to delete a non-kaco / non-empty dir). We must NOT
    # rmtree(ws) ourselves here — that bypassed the guard and could silently delete a user dir the
    # run path happened to land on. handoff --force cleans a prior kaco workspace safely.
    build_workspace(
        CTX,
        args.case,
        ws,
        device=args.device,
        suppress_quality_guidance=(args.ablation_numerics == "blind"),
        strict_quality=(args.ablation_quality == "strict"),
        l12_quality_constraint=args.l12_quality_constraint,
        l3_quality_constraint=args.l3_quality_constraint,
    )
    if not (ws / "self_check.py").exists():
        report["error"] = "handoff_failed"
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
        return 1

    # Save the public, run-specific contract before the solver can edit the workspace.
    if args.prepare_review:
        review_card = (ws / "card.md").read_text(encoding="utf-8")

    # 2. install the self_check logging wrapper (+ GPU-lock preamble)
    sc_log = out / "selfcheck_log.jsonl"
    best_path = out / "best_iteration.json"
    best_solution_dir = out / "best_solution"
    # A repeated --out run starts a new selection. The workspace rebuild is already marker-guarded;
    # these are narrowly scoped driver-owned artifacts and must not leak a previous run's winner.
    best_path.unlink(missing_ok=True)
    Path(str(best_path) + ".lock").unlink(missing_ok=True)
    (out / "grade.json").unlink(missing_ok=True)
    if best_solution_dir.is_symlink() or best_solution_dir.is_file():
        best_solution_dir.unlink()
    elif best_solution_dir.exists():
        shutil.rmtree(best_solution_dir)
    _install_selfcheck_wrapper(ws, sc_log)

    prompt = _solve_prompt(args.ablation_quality, args.ablation_numerics)
    level = str(selected_meta.get("level", "")).lower()
    if level in {"l1", "l2"} and isinstance(args.l12_quality_constraint, float):
        prompt = prompt.replace(
            "For formal L1, quality uses only relative-L2: your error must be no worse than the frozen INT8\n"
            "baseline on the same input. The card states that baseline's public self-check error; official\n"
            "grading recomputes it on private inputs.",
            "For formal L1, the fixed relative-L2 quality constraint in card.md applies.",
        ).replace(
            "passing the effective INT8-derived limit stated in `card.md` is sufficient.",
            "passing the fixed relative-L2 limit stated in `card.md` is sufficient.",
        )
        prompt += (
            f"\nQuality constraint for this run: relative_l2 <= {args.l12_quality_constraint:g}, "
            "in both self-check and official grading. This replaces the INT8-derived gate and cap.\n"
        )
    elif level == "l3" and args.l3_quality_constraint is not None:
        prompt += (
            f"\nQuality constraint for this run: relative task-metric error <= {args.l3_quality_constraint:g}, "
            "in both self-check and official grading. This overrides the default quality budget.\n"
        )
    limits = []
    if args.timeout > 0:
        limits.append(
            f"{args.timeout} seconds ({args.timeout / 60:g} minutes) of wall-clock time"
        )
    if args.max_turns > 0:
        limits.append(f"{args.max_turns} agent turns")
    if limits:
        prompt += (
            "\nRun budget: " + "; ".join(limits) + ". "
            "The run may be stopped when any of these limits is reached.\n"
            "Wall-clock time includes model responses, tool execution, compilation, "
            "tests, and waiting during the agent session.\n"
            "Save a working solution.py and run `python self_check.py solution.py` "
            "early, then improve it within the remaining budget. Reserve time to save "
            "and self-check your submission; do not spend the entire budget on scratch "
            "experiments without a checked solution.\n"
        )
    prompt_file = out / "prompt.txt"
    prompt_file.write_text(prompt)

    if args.dry_run:
        print(
            "\n"
            + "#" * 60
            + "\n# DRY-RUN: workspace built + prompt below; agent NOT run\n"
            + "#" * 60
        )
        print(prompt)
        print(f"# workspace: {ws}")
        return 0

    # Per-case CLI configuration (zero cross-case carryover).
    agent_home = out / "agent_home"
    agent_cfg = out / "agent_cfg"
    for d in (agent_home, agent_cfg):
        d.mkdir(exist_ok=True)
    if AGENT_USER and level == "l3":
        # Official mode: the agent user cannot read the label-bearing dataset cache. Give its
        # self-check a task-local view (public weights, sources and the declared proxy datasets),
        # realised as symlinks next to the workspace.
        from kacobench.operations.agent_l3_assets import (
            link_agent_view,
            prepare_l3_agent_assets,
        )

        asset_binds, AGENT_ASSET_ENV = prepare_l3_agent_assets(
            selected_meta,
            repo=Path(CTX.repo),
            workspace=ws,
            install_root=Path(runtime_dir or CTX.repo),
        )
        link_agent_view(
            asset_binds, Path(AGENT_ASSET_ENV["KACO_CHECKPOINT_CACHE"]).parent
        )
    if _agent_backend() == "codex":
        write_codex_config(agent_cfg)
    elif _agent_backend() == "gemini":
        from kacobench.operations.gemini import write_settings

        write_settings(
            agent_cfg, CTX.config.agent.model, args.max_turns, args.agent_effort
        )
    result_json = out / (
        "agent_result.json" if _agent_backend() == "claude" else "agent_events.jsonl"
    )
    stderr_log = out / "agent_stderr.log"

    # Everything the agent-side self-check needs from the driver travels in ONE JSON file named by
    # KACO_DRIVER_CONTEXT (written before the ownership transfer so the agent user can read it).
    driver_context = {
        "selfcheck_log": str(sc_log),
        "best_path": str(best_path),
        "ablation_quality": args.ablation_quality,
    }
    if runtime_py:
        driver_context["expected_python"] = runtime_py
    agent_context = _write_driver_context(
        out / "driver_context.json",
        {**driver_context, "origin": "agent", "device": args.device},
    )

    # Write the agent's endpoint credentials to a mode-600 env file BEFORE the chown, so it inherits
    # the agent user's ownership and is never exposed in the bash -c argv (ps-visible on shared hosts).
    # Everything from here on is wrapped in try/finally so the token file is ALWAYS deleted — even if
    # the chown/chmod isolation setup fails, sudo is unavailable, or run_agent() raises.
    cred_file = out / "agent_env.sh"
    write_agent_credentials(cred_file)

    def _cleanup_credentials() -> None:
        """Delete the token file; if it is agent-owned, fall back to sudo rm. NEVER silent-pass a
        real failure — a lingering token is a security issue, so a failed cleanup raises."""
        try:
            cred_file.unlink()
        except FileNotFoundError:
            return
        except PermissionError:
            p = run(["sudo", "rm", "-f", str(cred_file)])
            if p.returncode != 0 or cred_file.exists():
                raise SystemExit(
                    f"error: failed to delete credential file {cred_file} "
                    f"(token may linger): {getattr(p, 'stderr', '')}"
                )

    # Short path under the shared temp root (not the run directory): unix-socket paths are limited to
    # ~108 bytes, and libraries create sockets under TMPDIR. The GPU lock path was fixed above from
    # the driver's own environment, so it is unaffected.
    agent_tmp = Path(tempfile.mkdtemp(prefix="kaco-agent-"))
    out_owner_transferred = False
    try:
        # hand the run dir to the agent user (single chown) — only when isolation is on
        if AGENT_USER:
            # seed the fresh config dir with the agent user's settings (endpoint lives there). Resolve
            # the agent user's REAL home from the system user database (not a hardcoded /home/<user> —
            # a login/system account's home may be elsewhere). A missing agent user is an isolation /
            # account misconfiguration -> fail loud; a missing settings.json is fine (nothing to seed).
            # Only the settings file is read from the real home; the agent itself keeps the fresh
            # per-case HOME created above, so no cache or state crosses cases.
            try:
                agent_user_home = pwd.getpwnam(AGENT_USER).pw_dir
            except KeyError:
                raise SystemExit(
                    f"error: agent user {AGENT_USER!r} does not exist "
                    '(run.agent_user); create it, or set run.agent_user: "" in config.yaml '
                    "for a trusted dev run without OS isolation."
                )
            if _agent_backend() == "claude":
                dst_settings = agent_cfg / "settings.json"
                src_settings = os.path.join(agent_user_home, ".claude", "settings.json")
                run(
                    [
                        "bash",
                        "-c",
                        f"sudo cat {shlex.quote(src_settings)} > {shlex.quote(str(dst_settings))} 2>/dev/null || true",
                    ]
                )
            # These chown/chmod calls ARE the answer-isolation boundary — a silent failure means the
            # agent would run with the wrong ownership (isolation broken), so fail loud, not best-effort.
            commands = (
                ["sudo", "chown", "-R", f"{AGENT_USER}:{AGENT_USER}", str(out)],
                ["sudo", "chmod", "-R", "u+rwX", str(out)],
                ["sudo", "chmod", "600", str(cred_file)],
                ["sudo", "chown", f"{AGENT_USER}:{AGENT_USER}", str(agent_tmp)],
            )  # re-assert 600 after the broad chmod
            for index, cmd in enumerate(commands):
                p = run(cmd)
                if p.returncode != 0:
                    raise SystemExit(
                        f"error: answer-isolation setup failed ({' '.join(cmd)}): {p.stderr.strip()}\n"
                        f"  the agent user '{AGENT_USER}' must exist and the invoking user must have "
                        'passwordless sudo for chown/chmod. Set run.agent_user: "" in config.yaml '
                        "to run without OS isolation (trusted dev only), or fix the sudo/user setup."
                    )
                if index == 0:
                    out_owner_transferred = True

        # 3. ONE headless agent invocation
        t0 = time.time()
        exit_line = run_agent(
            ws,
            prompt_file,
            result_json,
            stderr_log,
            home=agent_home,
            config_dir=agent_cfg,
            driver_context=agent_context,
            timeout=args.timeout,
            budget_usd=args.budget_usd,
            no_budget_limit=args.budget_usd is None,
            agent_effort=args.agent_effort,
            agent_tools=args.agent_tools,
            max_turns=args.max_turns,
            cred_file=cred_file,
            runtime_dir=runtime_dir,
            runtime_bin=runtime_bin,
            runtime_py=runtime_py,
            tmp_dir=agent_tmp,
        )
        report["agent_wall_s"] = round(time.time() - t0, 1)
        report["agent_exit_line"] = exit_line

        if exit_line == "AGENT_STOP=max_turns":
            report["stop_reason"] = "max_turns"
        elif exit_line == "AGENT_EXIT=124":
            report["stop_reason"] = "wall_timeout"
        else:
            report["stop_reason"] = "agent_exit"
    finally:
        # Always remove the token file, whatever happened above (isolation failure / agent crash /
        # exception). Restore the run directory even when Ctrl-C interrupts run_agent(), otherwise
        # the next marker-guarded --force rebuild cannot delete the agent-owned workspace.
        try:
            _cleanup_credentials()
        finally:
            if AGENT_USER:
                run(["sudo", "rm", "-rf", str(agent_tmp)])
            else:
                shutil.rmtree(agent_tmp, ignore_errors=True)
            if out_owner_transferred:
                me = getpass.getuser()
                p = run(["sudo", "chown", "-R", f"{me}:{me}", str(out)])
                if p.returncode != 0:
                    raise SystemExit(
                        f"error: failed to restore run directory ownership to {me}: "
                        f"{p.stderr.strip()}"
                    )

    # Parse adapter-specific session metadata; scoring never depends on this record.
    try:
        if _agent_backend() == "codex":
            events = []
            for line in result_json.read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # Terminating at the turn limit can leave a partial final event.
            completed = [
                event for event in events if event.get("type") == "turn.completed"
            ]
            session_id = next(
                (
                    event.get("thread_id")
                    for event in events
                    if event.get("type") == "thread.started"
                ),
                None,
            )
            report["agent"] = {
                "backend": "codex",
                "session_id": session_id,
                "num_turns": _codex_response_count(agent_cfg, session_id),
                "is_error": any(
                    event.get("type") in ("turn.failed", "error") for event in events
                ),
                "usage": completed[-1].get("usage") if completed else None,
            }
        elif _agent_backend() == "gemini":
            from kacobench.operations.gemini import session_metadata

            report["agent"] = session_metadata(result_json, agent_cfg)
            if report["agent"].get("stop_reason"):
                report["stop_reason"] = report["agent"]["stop_reason"]
        else:
            aj = json.loads(result_json.read_text())
            report["agent"] = {
                k: aj.get(k)
                for k in (
                    "num_turns",
                    "total_cost_usd",
                    "is_error",
                    "duration_ms",
                    "session_id",
                    "subtype",
                    "api_error_status",
                )
            }
            if aj.get("subtype") == "error_max_turns":
                report["stop_reason"] = "max_turns"
    except Exception as e:
        report["agent"] = {"parse_error": str(e)}

    # 4. The on-disk final version is always one more proxy iteration. It uses default timing args;
    # no source comparison/dedup and no historical candidate regrade is performed.
    final_sol = _find_solution(ws)
    report["final_solution_file"] = str(final_sol) if final_sol is not None else None
    if final_sol is None:
        report["final_selfcheck"] = {
            "status": "no_solution",
            "note": "agent left no root-level solution.py",
        }
    else:
        report["final_selfcheck"] = _run_final_selfcheck(
            ws,
            final_sol,
            driver_context=driver_context,
            device=args.device,
            runtime_dir=runtime_dir,
            runtime_py=runtime_py,
        )

    # Preserve the existing lightweight trajectory, now including the maintainer-triggered final
    # call when a final solution exists. Full source/result/output exists only in best_iteration.json.
    sc_calls = _read_selfcheck_calls(sc_log)
    report["selfcheck_num_calls"] = len(sc_calls)
    report["selfcheck_agent_num_calls"] = sum(
        c.get("origin") == "agent" for c in sc_calls
    )
    report["selfcheck_trajectory"] = sc_calls

    # Materialize the selected proxy winner into a clean tree. This avoids mixing a historical
    # solution.py with final-version helper/CUDA files and preserves __file__-relative imports.
    best = load_best(best_path)
    report["best_iteration"] = _best_report_summary(best)
    selected_sol = None
    if best is not None:
        try:
            selected_sol = materialize_best(best, best_solution_dir)
            report["best_solution_file"] = str(selected_sol)
        except (OSError, SnapshotError, ValueError) as exc:
            report["best_iteration"]["status"] = "materialization_failed"
            report["best_iteration"]["error"] = str(exc)
    report["solution_file"] = (
        str(selected_sol)
        if selected_sol is not None
        else (str(final_sol) if final_sol is not None else None)
    )

    # 5. The official grader validates ONLY the selected self-check winner once. Its result never
    # reorders candidates. With no passing/materializable proxy candidate, preserve the final source
    # in workspace for diagnosis but do not call it best_solution and do not run an official grade.
    if selected_sol is None:
        if best is not None:
            report["grade"] = {
                "status": "best_materialization_failed",
                "note": "official grade not run because the selected source bundle was invalid",
            }
        elif final_sol is None and (report.get("agent") or {}).get("api_error_status"):
            # The model endpoint failed (e.g. HTTP 502) before the agent could work: a service
            # outage, not an agent that produced nothing.
            report["grade"] = {
                "status": "agent_error",
                "note": "the agent API returned an error and no solution was written",
            }
        elif final_sol is None:
            report["grade"] = {
                "status": "no_solution",
                "note": "agent left no solution to check",
            }
        else:
            report["grade"] = {
                "status": "no_eligible_selfcheck",
                "note": "final source retained in workspace for diagnosis; no candidate passed self_check",
            }
    else:
        # Grade under the shared GPU lock (serial with any parallel self_checks); the lock is taken
        # in this process just before the grading subprocess starts.
        #
        # SECURITY: build the command as an ARGV list, never a shell string. The selected submission
        # path originated from an agent-controlled filename; interpolating it into `bash -c` would
        # let a quote/semicolon escape and run arbitrary commands AS THE REPO OWNER. The command
        # runs directly (no `-c` shell) and the offline env is passed via env=.
        # Official mode grades through the contained wrapper, run by the checkout's own
        # environment (it reads .kaco/local.json and launches the case's runtime interpreter as
        # the grading user). Dev mode grades in-process with the case's interpreter.
        grade_argv = [
            str(runtime_env.tool_path("main_python", CTX.repo))
            if runtime_dir
            else runtime_py,
            "-m",
            "kacobench.evaluation.grading.run_case",
            "--case",
            args.case,
            "--submission",
            str(best_solution_dir),
            "--device",
            args.device,
            "--json",
        ]
        if runtime_dir:
            grade_argv.append("--contained")
        if args.ablation_quality != "default":
            grade_argv += ["--ablation-quality", args.ablation_quality]
        if args.l12_quality_constraint is not None:
            grade_argv += ["--l12-quality-constraint", str(args.l12_quality_constraint)]
        if args.l3_quality_constraint is not None:
            grade_argv += ["--l3-quality-constraint", str(args.l3_quality_constraint)]
        argv = grade_argv
        grade_env = {
            **os.environ,
            **({} if runtime_dir else _python_runtime_overlay(runtime_py)),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        # Machine-readable grading results must not share stdout with model/scorer logs.  Some
        # official runtimes (notably DeepSeek-OCR) legitimately print braces, Python dicts, and
        # MathML while evaluating, so extracting a JSON object from captured stdout is inherently
        # ambiguous.  run_case already supports this dedicated result channel; use the existing
        # grade.json artifact for it and treat stdout/stderr as diagnostics only.
        grade_path = out / "grade.json"
        grade_path.write_text("", encoding="utf-8")
        argv = [*argv, "--result-file", str(grade_path)]
        # Hold the shared GPU lock in this process for the whole grade (the flock(1) tool opens the
        # file with O_CREAT, which fs.protected_regular refuses when the agent user created it).
        lock_fd = open_gpu_lock(str(GPU_LOCK))
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            g, grade_timed_out = _run_bounded_group(
                argv,
                cwd=str(CTX.repo),
                env=grade_env,
                timeout_s=POST_AGENT_WALL_TIMEOUT_S,
            )
        finally:
            os.close(lock_fd)
        grade_payload = (
            "" if grade_timed_out else grade_path.read_text(encoding="utf-8").strip()
        )
        # The outer official-containment dispatcher owns a separate evaluator result channel and
        # therefore emits its already-clean JSON on stdout instead of writing this dev-side path.
        # Exact JSON remains a safe compatibility fallback; brace extraction does not.
        if not grade_timed_out and not grade_payload:
            grade_payload = (g.stdout or "").strip()
            # Keep the full row (errors, per-seed detail) on disk; report.json holds a summary.
            with contextlib.suppress(ValueError):
                json.loads(grade_payload)
                grade_path.write_text(grade_payload + "\n", encoding="utf-8")
        if grade_timed_out:
            report["grade"] = {
                "status": "grade_timeout",
                "timeout_s": POST_AGENT_WALL_TIMEOUT_S,
                "stderr_tail": (g.stderr or "")[-1500:],
            }
        elif grade_payload:
            try:
                grow = json.loads(grade_payload)
                report["grade"] = {
                    k: grow.get(k)
                    for k in (
                        "status",
                        "raw_score",
                        "speedup_score",
                        "metrics",
                        "baseline_latency_ms",
                        "candidate_latency_ms",
                        "relative_metric_error",
                        "contract_reason",
                        "candidate_timeout",
                        "heldout_pass",
                        # Isolation evidence: contained L2/L3 rows carry ``containment``;
                        # L1 rows carry ``containment_attestable``.
                        "containment",
                        "containment_attestable",
                    )
                }
            except Exception as e:
                report["grade"] = {
                    "status": "grade_parse_error",
                    "err": str(e),
                    "stderr_tail": (g.stderr or "")[-1500:],
                }
        else:
            report["grade"] = {
                "status": "grade_no_json",
                "stderr_tail": (g.stderr or "")[-1500:],
            }

    if args.prepare_review and selected_sol is not None:
        # Use the exact snapshot materialized for grading. The grader may have produced
        # extra files under best_solution, and the workspace may contain another version.
        review_input = out / "review_input.json"
        review_input.unlink(missing_ok=True)
        with review_input.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "card": review_card,
                    "sources": {
                        name: entry["data"]
                        for name, entry in best["source_files"].items()
                    },
                },
                stream,
            )

    report["finished"] = time.time()
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    grade = report.get("grade") or {}
    st = grade.get("status")
    score = grade.get("speedup_score")
    score_text = (
        f" speedup_score={float(score):.4f}" if isinstance(score, (int, float)) else ""
    )
    print(
        f"DONE {args.case}: grade={st}{score_text} "
        f"selfchecks={report['selfcheck_num_calls']} "
        f"turns={(report.get('agent') or {}).get('num_turns')}"
    )
    if st in {"grade_no_json", "grade_parse_error"}:
        detail = str(
            grade.get("stderr_tail") or grade.get("err") or "unknown grader error"
        )
        last_line = next(
            (line.strip() for line in reversed(detail.splitlines()) if line.strip()),
            detail,
        )
        print(f"grader error: {last_line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
