# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Small, stdlib-only helpers for the agent harness's best-self-check snapshot.

The self-check wrapper is copied into an answer-free solver workspace, so this module is copied
beside it as ``_kaco_best_iteration.py``.  Keep it dependency-free: both the agent's Python and the
maintainer-side driver must be able to import it before torch or the benchmark package is loaded.
"""

from __future__ import annotations

import base64
import fcntl
import json
import math
import os
import shutil
import stat
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any


ROOT_SUBMISSION = "solution.py"
SOURCE_SUFFIXES = {
    ".py",
    ".pyi",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".inc",
    ".inl",
    ".cu",
    ".cuh",
    ".ptx",
    ".hip",
    ".triton",
    ".tl",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".cfg",
    ".ini",
    ".txt",
    ".cmake",
    ".sh",
    ".jinja",
    ".jinja2",
}
SOURCE_BASENAMES = {"Makefile", "CMakeLists.txt"}
IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
}
WORKSPACE_INFRA_DIRS = {"kacobench"}
# Scratch directories self_check creates in the workspace (L3 baseline/candidate legs). One left by
# an interrupted self-check holds compiler caches, not solution code.
WORKSPACE_INFRA_DIR_PREFIXES = (".l3-selfcheck-",)
WORKSPACE_INFRA_FILES = {
    "self_check.py",
    "_self_check_real.py",
    "_kaco_best_iteration.py",
    "spec.json",
}
MAX_SOURCE_FILE_BYTES = 16 * 1024 * 1024
MAX_SOURCE_BUNDLE_BYTES = 32 * 1024 * 1024
SNAPSHOT_SCHEMA_VERSION = 1


class SnapshotError(ValueError):
    """The submitted source tree cannot be captured or safely materialized."""


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _has_symlink_component(path: Path, stop: Path) -> bool:
    """Return whether ``path`` or one of its descendants relative to ``stop`` is a symlink."""
    cur = path
    while cur != stop:
        if cur.is_symlink():
            return True
        parent = cur.parent
        if parent == cur or not _inside(parent, stop):
            return True
        cur = parent
    return stop.is_symlink()


def _validated_submission(workspace: Path, submission: str) -> tuple[Path, Path, str]:
    """Resolve the canonical workspace-root submission."""
    ws = workspace.resolve(strict=True)
    submitted = Path(submission)
    candidate = submitted if submitted.is_absolute() else ws / submitted

    # Check the lexical path before resolve(): resolving alone would make a file symlink look
    # harmless. A snapshot must never follow an agent-created link out of the workspace.
    try:
        lexical = candidate.absolute()
        lexical.relative_to(ws)
    except (OSError, ValueError) as exc:
        raise SnapshotError("submission is outside the workspace") from exc
    if lexical.suffix.lower() != ".py" or not lexical.is_file():
        raise SnapshotError("submission must be an existing .py file")

    if lexical == ws / ROOT_SUBMISSION:
        if _has_symlink_component(lexical, ws):
            raise SnapshotError("submission path contains a symlink")
        try:
            resolved = lexical.resolve(strict=True)
        except OSError as exc:
            raise SnapshotError("submission cannot be resolved") from exc
        if resolved != lexical or not _inside(resolved, ws):
            raise SnapshotError("submission resolves outside the workspace")
        return resolved, ws, "root"

    raise SnapshotError("submission must be the workspace-root solution.py")


def _is_source_file(path: Path) -> bool:
    return path.name in SOURCE_BASENAMES or path.suffix.lower() in SOURCE_SUFFIXES


def capture_source_bundle(workspace: Path | str, submission: str) -> dict[str, Any]:
    """Capture submission source/config files without following symlinks.

    Paths in the returned bundle are POSIX paths relative to the workspace, so materialization keeps
    ``__file__``-relative Python/CUDA/helper references intact.  Build products and cache directories
    are omitted by an allowlist, and bounded sizes prevent an accidental generated file from making
    a run artifact enormous.
    """
    ws = Path(workspace).resolve(strict=True)
    submitted, source_root, source_scope = _validated_submission(ws, submission)
    files: dict[str, dict[str, Any]] = {}
    total = 0

    for dirpath, dirnames, filenames in os.walk(
        source_root, topdown=True, followlinks=False
    ):
        directory = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in IGNORED_DIRS
            and (
                source_scope != "root"
                or (
                    name not in WORKSPACE_INFRA_DIRS
                    and not name.startswith(WORKSPACE_INFRA_DIR_PREFIXES)
                )
            )
            and not name.endswith(".egg-info")
            and not (directory / name).is_symlink()
        )
        for name in sorted(filenames):
            path = directory / name
            if (
                path.is_symlink()
                or not path.is_file()
                or not _is_source_file(path)
                or (source_scope == "root" and name in WORKSPACE_INFRA_FILES)
            ):
                continue
            try:
                file_stat = path.stat(follow_symlinks=False)
                data = path.read_bytes()
            except OSError as exc:
                raise SnapshotError(f"cannot read source file: {path}") from exc
            if not stat.S_ISREG(file_stat.st_mode):
                continue
            if len(data) > MAX_SOURCE_FILE_BYTES:
                raise SnapshotError(
                    f"source file exceeds {MAX_SOURCE_FILE_BYTES} bytes: {path.name}"
                )
            total += len(data)
            if total > MAX_SOURCE_BUNDLE_BYTES:
                raise SnapshotError(
                    f"source bundle exceeds {MAX_SOURCE_BUNDLE_BYTES} bytes"
                )
            rel = path.relative_to(ws).as_posix()
            files[rel] = {
                "encoding": "base64",
                "data": base64.b64encode(data).decode("ascii"),
                "size": len(data),
                "mode": stat.S_IMODE(file_stat.st_mode),
            }

    submission_rel = submitted.relative_to(ws).as_posix()
    if submission_rel not in files:
        raise SnapshotError("submission was not captured as a source file")
    return {
        "submission_scope": source_scope,
        "submission_rel": submission_rel,
        "source_files": files,
        "source_num_files": len(files),
        "source_bytes": total,
    }


def parse_selfcheck_output(text: str) -> dict | None:
    """Return the self-check result printed by ``self_check.py --raw``, or ``None``.

    The real self-check prints its result as the last single-line JSON object. A submission's own
    prints (dict-shaped logs included) come before it, so read lines from the end instead of
    matching from the first ``{`` to the last ``}``.
    """
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if (
            isinstance(parsed, dict)
            and parsed.get("proxy") is True
            and "route" in parsed
        ):
            return parsed
    return None


def eligible_score(parsed: Any, real_exit: int) -> float | None:
    """Return a comparable self-check score, or ``None`` when this candidate cannot win."""
    if (
        real_exit != 0
        or not isinstance(parsed, dict)
        or parsed.get("run_pass") is not True
    ):
        return None
    speed = parsed.get("speed")
    if not isinstance(speed, dict):
        return None
    score = speed.get("speedup_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    score = float(score)
    return score if math.isfinite(score) else None


def load_best(path: Path | str) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def promote_if_strictly_better(path: Path | str, candidate: dict[str, Any]) -> bool:
    """Atomically replace the durable snapshot iff ``candidate`` strictly improves its score."""
    target = Path(path)
    score = candidate.get("speedup_score")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
    ):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    # GPU timing is serialized, but background wrappers can still overlap while parsing/promoting
    # after their child exits. Lock the complete compare-and-replace transaction. O_NOFOLLOW refuses
    # an agent-created lock symlink when the maintainer later performs the final check.
    lock_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    lock_fd = os.open(str(target) + ".lock", lock_flags, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        prior = load_best(target)
        prior_score = None if prior is None else prior.get("speedup_score")
        if (
            isinstance(prior_score, (int, float))
            and not isinstance(prior_score, bool)
            and math.isfinite(float(prior_score))
            and float(score) <= float(prior_score)
        ):
            return False  # strict improvement only: an exact tie keeps the earlier candidate

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(candidate, f, indent=2, default=str)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise
        return True
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _safe_bundle_rel(raw: str) -> PurePosixPath:
    rel = PurePosixPath(raw)
    if (
        rel.is_absolute()
        or not rel.parts
        or any(p in ("", ".", "..") for p in rel.parts)
    ):
        raise SnapshotError(f"unsafe source path in snapshot: {raw!r}")
    return rel


def materialize_best(snapshot: dict[str, Any], destination: Path | str) -> Path:
    """Materialize one trusted snapshot into a clean directory and return its submission path."""
    files = snapshot.get("source_files")
    submission_raw = snapshot.get("submission_rel")
    if not isinstance(files, dict) or not isinstance(submission_raw, str):
        raise SnapshotError("best snapshot has no valid source bundle")
    submission_rel = _safe_bundle_rel(submission_raw)
    if submission_raw not in files:
        raise SnapshotError("best snapshot does not contain its submission")

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    old = None
    total = 0
    try:
        for raw_rel, entry in sorted(files.items()):
            if not isinstance(raw_rel, str) or not isinstance(entry, dict):
                raise SnapshotError("best snapshot contains a malformed source entry")
            rel = _safe_bundle_rel(raw_rel)
            if entry.get("encoding") != "base64" or not isinstance(
                entry.get("data"), str
            ):
                raise SnapshotError(f"unsupported source encoding for {raw_rel!r}")
            try:
                payload = base64.b64decode(entry["data"], validate=True)
            except Exception as exc:
                raise SnapshotError(f"invalid source payload for {raw_rel!r}") from exc
            if len(payload) > MAX_SOURCE_FILE_BYTES:
                raise SnapshotError(
                    f"materialized source file is too large: {raw_rel!r}"
                )
            total += len(payload)
            if total > MAX_SOURCE_BUNDLE_BYTES:
                raise SnapshotError("materialized source bundle is too large")
            expected_size = entry.get("size")
            if isinstance(expected_size, int) and expected_size != len(payload):
                raise SnapshotError(f"source size mismatch for {raw_rel!r}")
            out = tmp.joinpath(*rel.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(payload)
            mode = entry.get("mode")
            if isinstance(mode, int) and not isinstance(mode, bool):
                out.chmod(mode & 0o777)

        if dest.exists():
            old = Path(tempfile.mkdtemp(prefix=f".{dest.name}.old.", dir=dest.parent))
            old.rmdir()
            os.replace(dest, old)
        os.replace(tmp, dest)
        if old is not None:
            # The new materialization is already installed. A stale backup cleanup failure must not
            # turn that success into a reported selection failure (best effort is enough here).
            shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp)
        if old is not None and old.exists() and not dest.exists():
            os.replace(old, dest)
        raise
    return dest.joinpath(*submission_rel.parts)
