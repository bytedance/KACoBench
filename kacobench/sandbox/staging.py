# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.sandbox.staging — the nsjail-based containment setup for the grading subprocess.

The ONLY place that knows how the low-privilege grading UID is invoked and how a job is confined +
torn down. The launch/teardown policy lives here (the argv builders + preflight are pure, so they are
unit-testable on a laptop), while the parts that need Linux + nsjail + a real grading UID fail loud
when absent. The subprocess this stages runs the FULL ``kacobench/evaluation/grading/run_case.py`` scoring (baseline +
candidate in the SAME process, identical to the non-contained path). Label-isolated L3 grading
instead jails only a separate candidate worker (see :mod:`kacobench.evaluation.grading.containment.grade_l3_isolated`).

MODEL:
  * nsjail with ``--chroot /`` (NOT a minimal rootfs) — the jail sees the host root; the answer tree
    is protected by a dedicated grading UID + file permissions (maintainer-owned, chmod 700), not by
    mount-view absence.
  * HOST PID namespace — nsjail's new PID namespace is DISABLED. A new PID ns breaks CUDA init
    (CUDA Error 304). So cleanup can NOT rely on PID-ns auto-reaping; it is a process-scan + kill of
    the grading UID's leftovers after each (serial) job — see :func:`kill_grading_user_procs`.
  * The worker runs as ``--user <grading_user>`` from a maintainer-owned, UID-read-only runtime;
    ``/dev/nvidia*`` is bound so CUDA works; ``--time_limit`` is always emitted (default 0 = off;
    the parent deadline is the wall-clock kill).

TWO MODES (mirrors scripts/agent/kaco_run_agent.py's posture):
  * ATTESTABLE ("real"): nsjail + grading UID. Only this mode produces official results.
  * DEV-DEGRADE: run the worker as the current user, no nsjail. Explicitly NOT attestable — the SAME
    child/protocol runs on a laptop for tests.

SECURITY NOTES
  * Pure argv everywhere (nsjail flags + ``--`` + the worker command). Never ``bash -c``.
  * The worker executes from a maintainer-owned, UID-unwritable runtime (only read-mounted here);
    asserted by :func:`preflight`. This module never relaxes a permission itself.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

DEFAULT_GRADING_USER = "kacograder"
DEFAULT_HUMANEVAL_EXECUTOR_USER = "kacoexecutor"
# The nvidia control nodes that must exist for CUDA to initialize inside the jail (checked at
# preflight).
_NVIDIA_CONTROL_NODES = ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")


@dataclass(frozen=True)
class ContainmentConfig:
    """How to launch + confine the grading subprocess with nsjail.

    ``grading_user`` — dedicated low-priv UID (attestable). Empty string = dev-degrade (run as self,
                       NOT attestable), mirroring KACO_AGENT_USER="" in the agent driver.
    ``runtime_dir``  — maintainer-owned, UID-read-only dir holding the venv + this package (bound
                       read-only into the jail; the subprocess runs from here, never the answer repo).
    ``python``       — the interpreter inside ``runtime_dir`` to exec run_case with.
    ``nsjail_bin``   — path to the nsjail binary (built by setup).
    ``time_limit_s`` — nsjail wall-clock limit. DEFAULT 0 = NO nsjail time limit: the PARENT's own
                       deadline (grade_contained's ``deadline_s``) is the single source of truth for
                       the wall-clock kill, so a legitimately slow L3 grade (a fused-kernel-less path
                       can run tens of minutes) is never silently killed by a second, independent jail
                       timer. Set non-zero ONLY as an explicit coarse backstop derived from the same
                       deadline; a fixed 1800 (or 600/900) here would mis-kill slow honest candidates.
    """

    grading_user: str = DEFAULT_GRADING_USER
    humaneval_executor_user: str = DEFAULT_HUMANEVAL_EXECUTOR_USER
    runtime_dir: str = ""
    python: str = "python3"
    nsjail_bin: str = "nsjail"
    time_limit_s: int = 0

    @property
    def attestable(self) -> bool:
        """True only when a real grading UID is configured. Dev-degrade (empty user) is never
        attestable, exactly like KACO_AGENT_USER="" in scripts/agent/kaco_run_agent.py."""
        return bool(self.grading_user)


@dataclass
class PreflightResult:
    attestable: bool
    ok: bool
    problems: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# SINGLE official-runtime resolver + env overlay (shared by ALL official paths) #
# --------------------------------------------------------------------------- #
# KACo's official execution environment is a configured external read-only runtime.
# It must be used IDENTICALLY by every official path — the agent executing a submission, the
# agent's self-check, AND the nsjail grader — so a tool installed once is seen
# everywhere and a submission's own `subprocess.run(["python"/"nvcc", ...])` resolves the SAME
# toolchain. resolve_runtime_python is the ONE resolver; runtime_env_overlay is the ONE env builder.
def resolve_runtime_python(runtime_dir: str, meta: dict | None = None) -> str:
    """Canonical resolver: absolute path of the official runtime's venv python for ``runtime_dir``, or
    "" if none is usable. This is the SINGLE source — grading, the agent driver, and
    preflight all go through it, so the interpreter can never differ between paths.

    Usable means the candidate (``<runtime_dir>/.venv/bin/python3`` then ``<runtime_dir>/bin/python3``)
    both EXISTS and is EXECUTABLE. Returns ``os.path.abspath(cand)`` — the venv LAUNCHER path — and
    deliberately does NOT ``realpath`` it: a venv's ``bin/python3`` is normally a symlink to the system
    interpreter, and following it would make ``sys.prefix`` the SYSTEM env (bypassing the venv, hiding
    its installed packages). Executing the launcher path preserves the venv. Returns "" when
    ``runtime_dir`` is empty or no candidate is an executable file. With ``meta``, the case's own
    interpreter below the runtime is returned (see kacobench.runtime_env.case_python)."""
    if not runtime_dir:
        return ""
    if meta is not None:
        # The runtime is a ``make setup`` install root: a case that needs a compatibility
        # environment (kacobench.runtime_env.case_python) runs in that environment.
        from kacobench.runtime_env import case_python

        cand = os.fspath(case_python(meta, runtime_dir))
        return (
            os.path.abspath(cand)
            if os.path.isfile(cand) and os.access(cand, os.X_OK)
            else ""
        )
    for cand in (
        os.path.join(runtime_dir, ".venv", "bin", "python3"),
        os.path.join(runtime_dir, "bin", "python3"),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    return ""


def _runtime_python(cfg: ContainmentConfig) -> str:
    """Compatibility shim over :func:`resolve_runtime_python` (the single resolver). Returns the
    validated runtime python, else falls back to ``cfg.python`` (default ``python3``) for the
    no-runtime / dev-degrade case grading uses."""
    return resolve_runtime_python(cfg.runtime_dir) or cfg.python


def private_tmp_env(path: str) -> dict:
    """Create a world-writable per-job temporary directory and return the env that points
    ``tempfile`` (and most tools) at it.

    Graded code must not use the system ``/tmp``: it is shared with the agent, so a fixed path the
    agent created there during self-check is owned by the agent user and not writable by the grading
    user, and files left there could leak between jobs. The directory must exist, otherwise
    ``tempfile.gettempdir()`` silently falls back to ``/tmp``."""
    os.makedirs(path, exist_ok=True)
    os.chmod(path, 0o777)
    return {"TMPDIR": path, "TMP": path, "TEMP": path}


def runtime_env_overlay(
    runtime_dir: str, *, base_path: str | None = None, meta: dict | None = None
) -> dict:
    """Env vars that pin the official runtime for a launched process (and its child processes).

    Returns ``{}`` when ``runtime_dir`` has no usable runtime python (dev mode / not configured), else:
      * ``PATH``             — the runtime's bin dir PREPENDED to ``base_path`` (or the current PATH),
                               so a submission's ``subprocess.run(["python"/"nvcc"/...])`` resolves the
                               runtime toolchain — identical in self-check and grade.
      * ``VIRTUAL_ENV``      — the runtime venv dir (so tools that read it agree with PATH).
      * ``PYTHONNOUSERSITE`` — ``"1"``: never let a user-site (~/.local) package leak in on one side
                               and be absent on the other.
    The runtime's bin dir is derived from the RESOLVED python (its parent), so both the ``.venv/bin``
    and plain ``bin`` layouts align, and ``VIRTUAL_ENV`` is that bin dir's parent."""
    py = resolve_runtime_python(runtime_dir, meta)
    if not py:
        return {}
    bindir = os.path.dirname(py)
    base = os.environ.get("PATH", "") if base_path is None else base_path
    path_val = f"{bindir}:{base}" if base else bindir
    return {
        "PATH": path_val,
        "VIRTUAL_ENV": os.path.dirname(bindir),
        "PYTHONNOUSERSITE": "1",
    }


def worker_argv(
    cfg: ContainmentConfig,
    *,
    inner_argv: list[str],
    cwd: str,
    jail_env: dict[str, str] | None = None,
) -> list[str]:
    """Build the pure-argv command to launch a grading subprocess under containment.

    ``inner_argv`` is the command to run INSIDE the jail — for the contained grade this is the full
    ``run_case`` CLI (``<runtime-py> <run_case.py> --case ... --submission ... --json``), which runs
    baseline + candidate in the SAME process (identical to the non-contained path). ``cwd`` is
    the per-case scoring dir the subprocess runs from (the ONLY case data it is pointed at).

    ``jail_env`` are environment variables that MUST reach the jailed process. This matters because
    ``sudo`` scrubs the environment before nsjail runs, so a var merely present in the parent's env is
    NOT inherited by the child — it has to be forwarded explicitly with nsjail ``--env KEY=VALUE``.
    The contained-grade wrapper uses this to pass the cache roots, the HF modules dir and the runtime
    overlay into the jail.

    Attestable (nsjail under sudo, host PID + host mount ns, --chroot /):
        sudo -n nsjail --chroot / --user <uid> --group <uid> --disable_clone_new{user,pid,ns,net,ipc,
               uts,cgroup} --rlimit_*=max --env K=V ... --time_limit <s> --cwd <cwd> -- <inner_argv...>
    Dev-degrade:
        <inner_argv...>   (current user, no nsjail; caller passes cwd + jail_env to subprocess)

    Reasons for the namespace and resource-limit flags:
      * nsjail runs UNDER sudo (real root) so it can REALLY setuid to a different user. The new user
        namespace is DISABLED (``--disable_clone_newuser``) so the process genuinely setuids to the
        grading UID on the host (``/proc/self/status`` Uid: 999); the 0700 answer tree is then
        unreadable by a REAL uid-999, not by cap-dropping.
      * With the user ns off, the other namespaces can no longer be created unprivileged, so they are
        disabled too. Isolation is the low-priv UID + the 0700 answer tree (permission model). Host
        PID ns is required for CUDA (a new PID ns => Error 304); host mount ns avoids the /proc
        remount failure.
      * CUDA mmaps large shared libs + GPU memory; nsjail's default RLIMIT_AS (~4 GB) makes those
        fail. Lift the caps to the hard limit.
    No ``bash -c`` anywhere.
    """
    if not cfg.attestable:
        return list(
            inner_argv
        )  # dev-degrade: current user, no nsjail (caller sets cwd + env)
    argv = [
        cfg.nsjail_bin,
        "--quiet",
        "--chroot",
        "/",  # host root; answer tree guarded by real UID + 0700
        "--user",
        cfg.grading_user,  # REAL setuid (under sudo) — see docstring
        "--group",
        cfg.grading_user,
        "--disable_clone_newuser",  # no userns => a REAL host setuid, not an inside->0 map
        "--disable_clone_newpid",  # host PID ns (new PID ns breaks CUDA -> Error 304)
        "--disable_clone_newns",  # host mount ns (new mount ns fails to remount /proc)
        "--disable_clone_newnet",  # (userns off => these can't be created unprivileged)
        "--disable_clone_newipc",
        "--disable_clone_newuts",
        "--disable_clone_newcgroup",
        "--rlimit_as",
        "max",
        "--rlimit_fsize",
        "max",
        "--rlimit_nofile",
        "max",
        "--rlimit_stack",
        "max",
        # ALWAYS emit --time_limit, INCLUDING 0. nsjail's default when the flag is OMITTED is 600s
        # (not unlimited), which would silently kill a legitimately slow L3 grade at 10 min — shorter
        # than the parent deadline. 0 means NO nsjail limit: the PARENT deadline (grade_contained's deadline_s) is the single source of
        # truth for the wall-clock kill. A non-zero value is an explicit coarse backstop.
        "--time_limit",
        str(int(cfg.time_limit_s)),
        "--cwd",
        cwd,
    ]
    # Forward required env into the jail explicitly (sudo scrubbed the parent env). PATH is passed so
    # the runtime interpreter's shared-lib resolution works; the caller's jail_env carries the rest.
    forwarded = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    forwarded.update(jail_env or {})
    for k, v in forwarded.items():
        argv += ["--env", f"{k}={v}"]
    argv += ["--", *inner_argv]
    # nsjail must run as ROOT to setuid to a DIFFERENT user (kacograder); the invoking maintainer is
    # not root, so prefix `sudo -n` (non-interactive; fails loud if passwordless sudo is absent).
    return ["sudo", "-n", *argv]


def _grading_uid_can_access(grading_user: str, path: str) -> bool:
    """True iff the grading UID can READ or TRAVERSE ``path`` — the AUTHORITATIVE check (real access
    attempts as that user via ``sudo -n -u``), not a mode-bit guess (ACLs/groups can differ).

    Checks BOTH ``test -r`` (readable) and, for a directory, ``test -x`` (traversable) — a dir that
    is x-but-not-r still lets the UID reach named children (e.g. a known case path), so traversal is
    a leak too. Returns False only when the path exists AND is neither readable nor traversable.
    Raises AssertionError-free; a nonexistent path returns False (the caller separately requires
    existence)."""
    if not os.path.exists(path):
        return False

    def _probe(flag: str) -> bool:
        rc = subprocess.run(
            ["sudo", "-n", "-u", grading_user, "test", flag, path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return rc.returncode == 0

    if _probe("-r"):
        return True
    if os.path.isdir(path) and _probe("-x"):
        return True
    return False


# Alias under the read-only name.
_grading_uid_can_read = _grading_uid_can_access


def _grading_uid_can_execute(grading_user: str, path: str) -> bool:
    """True iff the grading UID can EXECUTE ``path`` (real ``test -x`` as that user via ``sudo -n``).
    Used by preflight to confirm the grading account can actually run the official runtime python —
    an authoritative access attempt, not a mode-bit guess. Nonexistent path -> False."""
    if not os.path.exists(path):
        return False
    rc = subprocess.run(
        ["sudo", "-n", "-u", grading_user, "test", "-x", path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return rc.returncode == 0


def preflight(
    cfg: ContainmentConfig,
    *,
    answer_roots: list[str] | None = None,
    answer_repo_root: str | None = None,
) -> PreflightResult:
    """Fail-loud checks BEFORE any candidate runs (run ONCE at grading startup, not per-case).
    Attestable requires: Linux; nsjail binary; grading UID exists; runtime dir configured + exists;
    nvidia control nodes present (CUDA); and — the key answer-isolation gate — a NON-EMPTY set of
    ``answer_roots`` that ALL EXIST and are each NEITHER READABLE NOR TRAVERSABLE by the grading UID.
    An empty answer_roots, a missing root, or any readable/traversable root => not ok => the caller
    must NOT mark the run attestable (a vacuous empty-roots pass is explicitly rejected).

    The access check is a real ``sudo -u <uid> test -r`` / ``test -x`` (authoritative), not a mode-bit
    guess. ``answer_repo_root`` is a single-path arg, folded into ``answer_roots``.
    Dev-degrade: report cleanly that it is not attestable. This module never flips a permission; it
    refuses when not contained."""
    problems: list[str] = []
    if not cfg.attestable:
        return PreflightResult(
            attestable=False,
            ok=True,
            problems=["dev-degrade: running as current user, NOT attestable"],
        )

    import sys

    if sys.platform != "linux":
        problems.append(f"attestable containment requires Linux, got {sys.platform}")
    if shutil.which(cfg.nsjail_bin) is None and not os.path.isfile(cfg.nsjail_bin):
        problems.append(
            f"nsjail not found ({cfg.nsjail_bin}); run the containment setup first"
        )
    try:
        import pwd

        pwd.getpwnam(cfg.grading_user)
    except KeyError:
        problems.append(
            f"grading user {cfg.grading_user!r} does not exist; run the setup"
        )
    except Exception as exc:  # pragma: no cover
        problems.append(f"could not resolve grading user {cfg.grading_user!r}: {exc}")
    if not cfg.runtime_dir:
        problems.append(
            "no runtime_dir configured (worker must run from a maintainer-owned runtime)"
        )
    elif not os.path.isdir(cfg.runtime_dir):
        problems.append(f"runtime_dir does not exist: {cfg.runtime_dir}")
    else:
        # The runtime dir exists -> it MUST expose an executable venv python (the single official
        # interpreter grading + agent both use, resolved by resolve_runtime_python). Reject a
        # runtime with no usable interpreter, and (attestable) require the grading UID itself can
        # execute it — else the grade would fall back / fail mid-run.
        rt_py = resolve_runtime_python(cfg.runtime_dir)
        if not rt_py:
            problems.append(
                f"runtime_dir has no executable venv python "
                f"({cfg.runtime_dir}/.venv/bin/python3); re-run the containment setup"
            )
        elif cfg.grading_user and not _grading_uid_can_execute(cfg.grading_user, rt_py):
            problems.append(
                f"grading user {cfg.grading_user!r} cannot execute the runtime python {rt_py}"
            )
    missing_dev = [n for n in _NVIDIA_CONTROL_NODES if not os.path.exists(n)]
    if missing_dev:
        problems.append(
            f"nvidia device node(s) absent, CUDA will not init in the jail: {missing_dev}"
        )

    # THE answer-isolation gate: a NON-EMPTY set of answer roots, all existing, each neither
    # readable nor traversable by the grading UID. An empty set is REJECTED (a vacuous pass would
    # attest a run that checked no answer material at all).
    roots = list(answer_roots or [])
    if answer_repo_root:
        roots.append(answer_repo_root)
    if not roots:
        problems.append(
            "no answer_roots given to preflight — refusing to attest without verifying the answer "
            "trees (the protected checkout) are unreadable by the grading UID"
        )
    # only meaningful if the grading user resolved (else the access-probe is moot)
    elif not any("does not exist" in p for p in problems):
        for root in roots:
            if not os.path.exists(root):
                problems.append(
                    f"answer root {root} does not exist — every declared answer root must exist so "
                    f"its inaccessibility can be verified (a typo would silently skip the check)"
                )
                continue
            if _grading_uid_can_access(cfg.grading_user, root):
                problems.append(
                    f"answer root {root} is READABLE/TRAVERSABLE by grading UID {cfg.grading_user!r} "
                    f"— lock it 0700 (run the containment setup); refusing to attest an isolated run"
                )
    return PreflightResult(attestable=True, ok=not problems, problems=problems)


def _copy_submission_file(
    source: str, destination: str, *, writable: bool = False
) -> None:
    """Copy one regular file without following its final symlink."""
    try:
        src_fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ValueError(
            f"cannot stage submission file {source!r} (symlink or unreadable): {exc}"
        ) from exc
    try:
        st = os.fstat(src_fd)
        import stat as _stat

        if not _stat.S_ISREG(st.st_mode):
            raise ValueError(f"submission source {source!r} is not a regular file")
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        with os.fdopen(os.dup(src_fd), "rb") as src, open(destination, "wb") as out:
            shutil.copyfileobj(src, out)
        # A single-file submission is read-only to the grading UID. Bundle files are writable: their
        # directory already is (so a file could be replaced anyway), and a solution may rewrite a
        # build file it shipped (e.g. regenerate a .cu source before compiling it).
        os.chmod(destination, (0o666 if writable else 0o444) | (st.st_mode & 0o111))
    finally:
        os.close(src_fd)


def stage_submission(submission_path: str, staging_dir: str, grading_user: str) -> str:
    """Copy a submission into a grading-UID-readable staging dir; return its staged entry path.

    The real submission may live in a 0700 answer/workspace tree the grading UID cannot read; the
    worker imports code, so it must read the file. A file path preserves the original single-file
    contract and writes ``submission.py``. A directory path is an explicit source bundle: its
    complete contents are copied below ``submission/`` with relative layout intact and its fixed
    entrypoint is ``solution.py``.

    Every source file is opened with O_NOFOLLOW and must be regular. Symlinked files/directories are
    refused, so bundle staging cannot be used to follow a link into the answer tree.

    The bundle (directories and files) is writable by the grading UID, as the agent's workspace is
    during self-check: a solution may build an extension, rewrite a shipped build file or write a
    cache next to its own files. The bundle is a per-job copy holding only the submission's code,
    never case inputs or answers."""
    os.makedirs(staging_dir, exist_ok=True)
    os.chmod(staging_dir, 0o755)  # traversable + readable by the grading UID
    if not os.path.isdir(submission_path):
        dst = os.path.join(staging_dir, "submission.py")
        _copy_submission_file(submission_path, dst)
        return dst

    root = os.path.abspath(submission_path)
    if os.path.islink(root) or not os.path.isdir(root):
        raise ValueError(
            f"submission bundle is not a regular directory: {submission_path!r}"
        )
    entry_rel = "solution.py"
    if not os.path.isfile(os.path.join(root, entry_rel)):
        raise ValueError("submission bundle has no root-level solution.py")

    bundle_dst = os.path.join(staging_dir, "submission")
    os.makedirs(bundle_dst, exist_ok=False)
    os.chmod(bundle_dst, 0o777)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        for name in dirnames:
            if os.path.islink(os.path.join(dirpath, name)):
                raise ValueError(
                    f"submission bundle contains a symlinked directory: {name!r}"
                )
        relative_dir = os.path.relpath(dirpath, root)
        out_dir = (
            bundle_dst
            if relative_dir == "."
            else os.path.join(bundle_dst, relative_dir)
        )
        os.makedirs(out_dir, exist_ok=True)
        os.chmod(out_dir, 0o777)
        for name in filenames:
            source = os.path.join(dirpath, name)
            destination = os.path.join(out_dir, name)
            _copy_submission_file(source, destination, writable=True)

    staged_entry = os.path.join(bundle_dst, entry_rel)
    if not os.path.isfile(staged_entry):
        raise ValueError("submission entry was not copied from its source root")
    return staged_entry


def ensure_traversable(path: str) -> None:
    """Make every ancestor dir of ``path`` traversable (o+x) by the grading UID, so it can reach the
    staging dir / socket. Only sets the execute bit on directories; never touches file contents or
    the answer tree (callers pass a staging path outside the answer tree). Best-effort per level."""
    p = os.path.abspath(path)
    parts = p.split(os.sep)
    cur = os.sep
    for seg in parts:
        if not seg:
            continue
        cur = os.path.join(cur, seg)
        try:
            if os.path.isdir(cur):
                mode = os.stat(cur).st_mode
                if not (mode & 0o001):
                    os.chmod(cur, mode | 0o001)  # o+x only (traverse), not o+r
        except OSError:
            pass  # a level we don't own; the caller's staging root is one we created


def _proc_state(pid: int) -> str:
    """One-letter process state from /proc/<pid>/stat ("" if unreadable)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as stream:
            stat = stream.read()
        return stat[stat.rindex(")") + 2 :].split(" ", 1)[0]
    except (OSError, ValueError):
        return ""


def _describe_pids(pids: list[int]) -> str:
    """Short ``pid state command`` lines for an error message."""
    lines = []
    for pid in pids[:5]:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as stream:
                command = stream.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            command = "?"
        lines.append(f"pid={pid} state={_proc_state(pid) or '?'} cmd={command[:160]}")
    return "; ".join(lines)


def _grading_uid_pids(uid: int, exclude: set[int]) -> list[int]:
    """Live PIDs owned by ``uid`` right now (excluding ``exclude``), read from /proc.

    Zombies are skipped: they have exited and run no code; only their parent's reaping is pending."""
    proc_root = "/proc"
    if not os.path.isdir(proc_root):
        return []
    pids: list[int] = []
    for entry in os.listdir(proc_root):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid in exclude:
            continue
        try:
            if (
                os.stat(os.path.join(proc_root, entry)).st_uid == uid
                and _proc_state(pid) != "Z"
            ):
                pids.append(pid)
        except OSError:
            continue  # process gone / not ours to stat
    return pids


def remove_job_dir(path: str | os.PathLike, cfg: ContainmentConfig) -> None:
    """Delete one grading job directory, including files the low-privilege users created in it.

    Directories created inside the job by the grading or HumanEval-executor user (library caches,
    compiler output) belong to that user, so the maintainer can neither list nor empty them. The
    maintainer walks the tree, and each such directory is opened (``chmod 0777``) by its owner
    through ``sudo -n -u``, the same delegation used to reap that user's processes; the walk repeats
    until nothing new is found, then the maintainer removes the tree. Best effort, like
    ``rmtree(ignore_errors=True)``.
    """
    path = os.fspath(path)
    users = {cfg.grading_user, cfg.humaneval_executor_user} - {""}
    if cfg.attestable and users and os.path.isdir(path):
        import pwd

        uids = {}
        for user in users:
            try:
                uids[pwd.getpwnam(user).pw_uid] = user
            except KeyError:
                pass
        opened: set[str] = set()
        for _ in range(64):  # nesting depth bound
            pending: dict[str, list[str]] = {}
            for current, dirs, _files in os.walk(path):
                for name in dirs:
                    full = os.path.join(current, name)
                    try:
                        owner = uids.get(os.lstat(full).st_uid)
                    except OSError:
                        continue
                    if owner and full not in opened:
                        pending.setdefault(owner, []).append(full)
            if not pending:
                break
            for user, dirs in pending.items():
                subprocess.run(
                    ["sudo", "-n", "-u", user, "chmod", "0777", "--", *dirs],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    cwd="/",
                )
                opened.update(dirs)
    shutil.rmtree(path, ignore_errors=True)


def grading_slot_user(base: str, slots: int) -> str:
    """The grading user for the GPU this process grades on, with ``slots`` per-GPU users.

    ``kaco-containment-setup.sh`` creates ``<base>0`` .. ``<base><slots-1>``. The slot is the first
    physical GPU index in ``CUDA_VISIBLE_DEVICES`` (the batch driver pins one GPU per case), or 0 when
    it is unset. Grades on different GPUs therefore run under different users and can proceed in
    parallel; grades on the same GPU share a user and are serialized by :func:`grading_user_lock`.
    ``slots`` of 0 means an older single-user setup and returns ``base`` unchanged.
    """
    if not base or slots <= 0:
        return base
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    slot = int(first) if first.isdigit() else 0
    if slot >= slots:
        raise RuntimeError(
            f"GPU {slot} has no grading user: kaco-containment-setup.sh created {slots} grading "
            f"slot(s); re-run it with KACO_GRADING_SLOTS={slot + 1} or more"
        )
    return f"{base}{slot}"


@contextlib.contextmanager
def grading_user_lock(cfg: ContainmentConfig):
    """Hold the host-wide lock for one attested grade under ``cfg.grading_user``.

    Every job ends by killing its grading UID's leftover processes (:func:`kill_grading_user_procs`),
    so two concurrent jobs under the same UID would kill each other. Attested grades are therefore
    serialised per grading user; with per-GPU users (:func:`grading_slot_user`) that means per GPU.
    Dev-degrade (no grading user) does not lock.
    """
    if not cfg.attestable:
        yield
        return
    path = os.path.join(tempfile.gettempdir(), f"kaco-grading-{cfg.grading_user}.lock")
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def kill_grading_user_procs(
    grading_user: str,
    *,
    exclude_pids: set[int] | None = None,
    deadline_s: float = 30.0,
    wait_s: float = 0.5,
) -> int:
    """Kill every process owned by the grading UID (SIGKILL via sudo), LOOPING until none remain or
    ``deadline_s`` passes. GPU work is SERIAL, so after a job ends there must be NO grading-UID
    process left — a survivor is a setsid/background escapee. This REPLACES PID-ns auto-reaping
    (unusable: a new PID ns breaks CUDA). Killed via ``sudo -n -u <user> kill -9`` (the invoking
    maintainer is not the grading UID / root); one pass can miss a process mid-fork, so we re-scan.
    A killed process can take a while to exit on a busy host, so the loop waits up to ``deadline_s``
    (it returns as soon as nothing is left; a clean job pays one scan).

    Returns the number of PIDs still alive at the deadline (0 = fully clean) and prints them to
    stderr. No-op (returns 0) when the grading user does not exist or on non-Linux.
    """
    import time as _time

    try:
        import pwd

        uid = pwd.getpwnam(grading_user).pw_uid
    except (KeyError, ImportError):
        return 0
    exclude = exclude_pids or set()
    deadline = _time.monotonic() + max(0.0, deadline_s)
    while True:
        pids = _grading_uid_pids(uid, exclude)
        if not pids:
            return 0
        if _time.monotonic() >= deadline:
            print(
                f"[containment] {len(pids)} {grading_user} process(es) still alive "
                f"{deadline_s:.0f}s after SIGKILL: {_describe_pids(pids)}",
                file=sys.stderr,
            )
            return len(pids)
        # SIGKILL them as the grading UID via sudo (kills exactly that user's processes, nothing else).
        subprocess.run(
            ["sudo", "-n", "-u", grading_user, "kill", "-9", *[str(p) for p in pids]],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        _time.sleep(
            wait_s
        )  # let the kills land + any mid-fork child appear, then re-scan


__all__ = [
    "private_tmp_env",
    "DEFAULT_GRADING_USER",
    "ContainmentConfig",
    "PreflightResult",
    "worker_argv",
    "preflight",
    "stage_submission",
    "ensure_traversable",
    "grading_slot_user",
    "grading_user_lock",
    "remove_job_dir",
    "kill_grading_user_procs",
]
