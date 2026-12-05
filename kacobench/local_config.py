# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.local_config — the ONE loader for machine-local, gitignored config.

Why this exists
---------------
Official containment grading needs several machine-specific ABSOLUTE paths (the nsjail binary, the
read-only runtime, the protected grading checkout, the low-priv grading user, and the external
checkpoint/dataset caches). Rather than ``export`` six ``KACO_*`` vars in every shell, resolved
paths can be stored in a gitignored
``<repo>/.kaco/local.json``, and every consumer (ContainmentContext, doctor) reads
through this single loader. Environment variables still WIN when set (temporary override / CI); the
local file is only the fallback — so no existing env-driven usage breaks.

This module is torch-free stdlib only and lives at the PACKAGE ROOT so it is present in the
answer-free solver workspace too.

Precedence for every path/user key: ``env KACO_<KEY>``  >  ``.kaco/local.json``  >  ``default``.
Numeric tunables (``resolve_float``: ``deadline_l1/l2/l3``) are read from ``.kaco/local.json``
only.

Scalar keys (``resolve``): grading_user, humaneval_executor_user, runtime_dir, nsjail_bin,
grading_checkout, checkpoint_cache, dataset_cache. ``grading_slots`` (numeric, written by setup)
is the number of per-GPU grading user pairs.

NOTE: the ORDINARY (non-contained) run's cache paths are deliberately NOT resolved here —
``kacobench.asset_paths`` keeps its own ``env KACO_*_CACHE > repo-default`` logic. local.json's external caches are for CONTAINED grading only; mixing them would blur the two
resource paths (and those modules import into the answer-free workspace, which has no ``.kaco/``).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# The gitignored local-state directory + config file, relative to the repo root.
STATE_DIRNAME = ".kaco"
CONFIG_BASENAME = "local.json"

# Scalar keys and their environment-variable names. The env name is always KACO_<UPPER(key)>.
_SCALAR_KEYS = (
    "grading_user",
    "humaneval_executor_user",
    "runtime_dir",
    "nsjail_bin",
    "grading_checkout",
    "checkpoint_cache",
    "dataset_cache",
)


def _env_name(key: str) -> str:
    return "KACO_" + key.upper()


def config_path(repo: str | os.PathLike) -> Path:
    return Path(repo) / STATE_DIRNAME / CONFIG_BASENAME


class LocalConfigError(RuntimeError):
    """Raised when ``.kaco/local.json`` EXISTS but is unusable (bad JSON / wrong shape / bad types).

    A file that does not exist is fine (returns ``{}``) — that is the ordinary un-provisioned case.
    But a PRESENT-yet-broken file must FAIL LOUD, never silently return ``{}``: silently dropping a
    provisioned official config would downgrade an attested grade to dev-degrade without anyone
    noticing. So a corrupt/unreadable/mis-typed local config aborts."""


def load_local_config(repo: str | os.PathLike) -> dict:
    """The parsed ``.kaco/local.json`` for this checkout.

    Returns ``{}`` ONLY when the file does not exist. If it exists it MUST be valid: unreadable,
    non-JSON, or a non-object top level raises :class:`LocalConfigError` (fail-loud — a broken
    provisioned config must not silently degrade official grading to dev-degrade)."""
    p = config_path(repo)
    if not p.exists():
        return {}
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise LocalConfigError(f"{p} exists but is unreadable: {exc}") from exc
    try:
        cfg = json.loads(text)
    except ValueError as exc:
        raise LocalConfigError(f"{p} is not valid JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise LocalConfigError(
            f"{p} top level must be a JSON object, got {type(cfg).__name__}"
        )
    return cfg


def resolve(
    key: str, repo: str | os.PathLike, default: str | None = None
) -> str | None:
    """Resolve one SCALAR key: ``env KACO_<KEY>`` > ``local.json[key]`` > ``default``.

    An env var set to the empty string is treated as UNSET, so ``KACO_RUNTIME_DIR=`` does not shadow a real local.json value."""
    env_val = os.environ.get(_env_name(key), "").strip()
    if env_val:
        return env_val
    cfg = load_local_config(repo)
    if key not in cfg:
        return default
    v = cfg[key]
    if not isinstance(v, str):
        raise LocalConfigError(
            f"{config_path(repo)}: {key!r} must be a string, got {type(v).__name__}"
        )
    return v.strip() or default


def resolve_float(
    key: str, repo: str | os.PathLike, default: float | None = None
) -> float | None:
    """Resolve one NUMERIC key: ``local.json[key]`` > ``default`` (no environment override).

    Used for machine-local tunables that are numbers, not paths (the per-level candidate-preparation
    timeouts and contained-grade deadlines). A non-number in local.json raises
    :class:`LocalConfigError` (fail-loud — a typo'd budget must not silently fall back to the default
    and hide that the override was ignored). Keys here are NOT in ``_SCALAR_KEYS`` (those are the path
    keys ``write_local_config``/preflight care about); numeric keys are free-form."""
    cfg = load_local_config(repo)
    if key not in cfg:
        return default
    v = cfg[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise LocalConfigError(
            f"{config_path(repo)}: {key!r} must be a number, got {type(v).__name__}"
        )
    return float(v)


def any_containment_configured(repo: str | os.PathLike) -> bool:
    """True if ANY of the three official-mode markers is set (via env OR local.json)."""
    return any(resolve(k, repo) for k in ("grading_user", "runtime_dir", "nsjail_bin"))


def write_local_config(repo: str | os.PathLike, mapping: dict) -> Path:
    """MERGE ``mapping`` into ``<repo>/.kaco/local.json`` and write it atomically.
    Only non-empty values are written; keys with a falsy value are left as-is / dropped.
    Returns the config path."""
    p = config_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    merged = load_local_config(repo)
    for k, v in mapping.items():
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        merged[k] = v
    # atomic replace (same dir, so os.replace is a rename, not a cross-fs copy)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".local.", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


__all__ = [
    "STATE_DIRNAME",
    "CONFIG_BASENAME",
    "config_path",
    "LocalConfigError",
    "load_local_config",
    "resolve",
    "resolve_float",
    "any_containment_configured",
    "write_local_config",
]
