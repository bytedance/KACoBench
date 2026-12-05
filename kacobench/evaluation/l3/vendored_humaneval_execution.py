# SPDX-License-Identifier: MIT
# Derived from OpenAI HumanEval; modified for KACo execution and isolation.
# Copyright (c) OpenAI (https://openai.com).
# MIT: see THIRD_PARTY_LICENSES/HumanEval.txt and THIRD_PARTY_NOTICES.md.

"""Minimal vendored OpenAI HumanEval execution helper.

Source: https://github.com/openai/human-eval/blob/6d43fb980f9fee3c892a914eda09951f772ad10d/human_eval/execution.py
The runtime semantics are kept intentionally aligned with that pinned source.
"""

from __future__ import annotations

import contextlib
import contextvars
import faulthandler
import io
import os
import platform
import signal
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

SOURCE_REVISION = "6d43fb980f9fee3c892a914eda09951f772ad10d"
SOURCE_SHA256 = "79901c6f5b59701c465b164aed290fa53abc35abc80a5378fc10f4dac1f9a84c"


class HumanEvalExecutorError(RuntimeError):
    """The independent executor could not be launched or returned invalid IPC."""


_EXECUTION_CONTEXT: contextvars.ContextVar[tuple[Any, str | None] | None] = (
    contextvars.ContextVar("kaco_humaneval_execution_context", default=None)
)


@contextlib.contextmanager
def execution_containment(config: Any, *, parent_dir: str | None = None):
    """Bind the evaluator's existing containment config for nested code execution.

    Attested L3 grading passes its nsjail + grading-UID config here.  Direct
    development/test calls omit it and use the same one-shot subprocess in the
    explicitly non-attestable run-as-self mode.
    """

    token = _EXECUTION_CONTEXT.set((config, parent_dir))
    try:
        yield
    finally:
        _EXECUTION_CONTEXT.reset(token)


def unsafe_execute(problem: Dict, completion: str, timeout: float, result):
    with create_tempdir():
        import shutil

        rmtree = shutil.rmtree
        rmdir = os.rmdir
        chdir_fn = os.chdir
        reliability_guard()
        check_program = (
            problem["prompt"]
            + completion
            + "\n"
            + problem["test"]
            + "\n"
            + f"check({problem['entry_point']})"
        )
        try:
            exec_globals = {}
            with swallow_io():
                with time_limit(timeout):
                    exec(check_program, exec_globals)
            result.put("passed")
        except TimeoutException:
            result.put("timed out")
        except BaseException as exc:
            result.put(f"failed: {exc}")
        shutil.rmtree = rmtree
        os.rmdir = rmdir
        os.chdir = chdir_fn


def check_correctness(
    problem: Dict, completion: str, timeout: float, completion_id: Optional[int] = None
) -> Dict:
    outcome = _run_independent_executor(problem, completion, timeout)
    return {
        "task_id": problem["task_id"],
        "passed": outcome == "passed",
        "result": outcome,
        "completion_id": completion_id,
    }


def _run_independent_executor(problem: Dict, completion: str, timeout: float) -> str:
    """Execute generated code only in a one-shot child, under nsjail/setuid when attested."""

    from pathlib import Path
    import dataclasses
    import json
    import shutil

    from kacobench.sandbox import staging

    bound = _EXECUTION_CONTEXT.get()
    if bound is None:
        config = staging.ContainmentConfig(grading_user="")
        parent_dir = None
    else:
        config, parent_dir = bound
    if config.attestable:
        if not config.humaneval_executor_user:
            raise HumanEvalExecutorError(
                "dedicated HumanEval executor UID is not configured"
            )
        config = dataclasses.replace(
            config,
            grading_user=config.humaneval_executor_user,
        )
    request = json.dumps(
        {"problem": problem, "completion": completion, "timeout": float(timeout)},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if len(request) > (1 << 20):
        raise HumanEvalExecutorError("HumanEval executor request exceeds 1 MiB")

    work = tempfile.mkdtemp(prefix="kaco_humaneval_exec_", dir=parent_dir)
    os.chmod(work, 0o711)
    try:
        runtime_python = (
            staging._runtime_python(config) if config.attestable else sys.executable
        )
        inner = [runtime_python, "-m", "kacobench.sandbox.humaneval_executor_main"]
        jail_env = staging.runtime_env_overlay(config.runtime_dir)
        if not config.attestable:
            repo = str(Path(__file__).resolve().parents[3])
            existing = os.environ.get("PYTHONPATH", "")
            jail_env["PYTHONPATH"] = f"{repo}:{existing}" if existing else repo
        argv = staging.worker_argv(
            config,
            inner_argv=inner,
            cwd=work,
            jail_env=jail_env,
        )
        env = dict(os.environ)
        env.update(jail_env)
        try:
            proc = subprocess.run(
                argv,
                input=request,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=work,
                env=env,
                timeout=float(timeout) + 5.0,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return "timed out"
        except OSError as exc:
            raise HumanEvalExecutorError(
                f"could not launch independent HumanEval executor: {exc}"
            ) from exc
        if proc.returncode != 0:
            return f"failed: executor exited {proc.returncode}"
        if len(proc.stdout) > 4096:
            return "failed: executor response oversized"
        try:
            response = json.loads(proc.stdout)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return "failed: executor response invalid"
        if (
            type(response) is not dict
            or set(response) != {"outcome"}
            or type(response["outcome"]) is not str
            or len(response["outcome"].encode("utf-8")) > 1024
        ):
            return "failed: executor response schema differs"
        return response["outcome"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


@contextlib.contextmanager
def time_limit(seconds: float):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")

    signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.signal(signal.SIGALRM, signal_handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore[attr-defined]
    _stream = "stdin"


@contextlib.contextmanager
def chdir(root):
    if root == ".":
        yield
        return
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(cwd)


def reliability_guard(maximum_memory_bytes: Optional[int] = None):
    if maximum_memory_bytes is not None:
        import resource

        resource.setrlimit(
            resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes)
        )
        resource.setrlimit(
            resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes)
        )
        if platform.uname().system != "Darwin":
            resource.setrlimit(
                resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes)
            )

    faulthandler.disable()
    import builtins

    builtins.exit = None
    builtins.quit = None
    os.environ["OMP_NUM_THREADS"] = "1"
    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    import subprocess

    subprocess.Popen = None  # type: ignore[assignment]
    builtins.help = None
    import sys

    for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[name] = None
