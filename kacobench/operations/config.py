# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Typed agent and run configuration with environment-based secrets."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# --------------------------------------------------------------------------- #
# ${ENV_VAR} interpolation                                                     #
# --------------------------------------------------------------------------- #
# Only ``${NAME}`` with a bare word inside is interpolated. Anything else ($FOO, ${env:X}) is left
# untouched, so a literal ``$`` in a prompt or a value that is not an env reference survives. The
# real environment always wins over a .env file (load_dotenv uses setdefault), so a one-off
# ``ANTHROPIC_AUTH_TOKEN=... kaco agent run ...`` still overrides the file.
_ENV_RE = re.compile(r"\$\{(\w+)\}")

DOTENV_PATH = ".env"


def load_dotenv(path: str | Path = DOTENV_PATH) -> None:
    """Fill env vars from a gitignored ``KEY=value`` file (real env wins).

    A bare ``KEY=`` (an un-filled template line) is treated as "not set" and skipped, so a
    ``.env`` copied from ``.env.example`` with blanks does not shadow a real environment value.
    Missing file is a no-op.
    """
    p = Path(path)
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip().removeprefix("export ")
        if line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip("\"'")
        if value:  # bare ``KEY=`` means "not set"
            os.environ.setdefault(key.strip(), value)


def _resolve_env_vars(obj: Any) -> Any:
    """Recursively replace ``${ENV_VAR}`` placeholders in every string in a nested dict/list."""
    if isinstance(obj, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env_vars(item) for item in obj]
    return obj


def _unresolved_env_var(value: str) -> str | None:
    """Return the name of the first ``${VAR}`` left unresolved in *value* (else None)."""
    m = _ENV_RE.search(value or "")
    return m.group(1) if m else None


# --------------------------------------------------------------------------- #
# Schema                                                                       #
# --------------------------------------------------------------------------- #
class _Base(BaseModel):
    # extra="forbid": a mistyped key (e.g. ``base_ url``) fails at load instead of being dropped.
    model_config = ConfigDict(extra="forbid")


class AgentConfig(_Base):
    """An agentic CLI backend (Claude Code by default, Codex, or Gemini CLI).

    Consumed by the agentic drivers (kaco_run_agent / kaco_run_agent_batch). ``auth_token`` should
    be ``${ENV_VAR}``. ``cmd`` defaults to the selected backend (resolved from PATH).
    """

    backend: Literal["claude", "codex", "gemini"] = Field(
        "claude", description="Agent CLI protocol."
    )
    base_url: str = Field(
        "", description="Backend endpoint; empty uses the CLI's default."
    )
    auth_token: str = Field(
        ...,
        description="Agent auth token. Write ${ENV_VAR} to reference the environment / .env.",
        examples=["${ANTHROPIC_AUTH_TOKEN}", "${CODEX_API_KEY}"],
    )
    model: str = Field(..., description="Agent model id.", examples=["your-model-id"])
    cmd: str = Field(
        "", description="Agent CLI binary; empty selects the backend default."
    )
    codex_sandbox: Literal["workspace-write", "danger-full-access"] = Field(
        "workspace-write",
        description=(
            "Codex CLI sandbox. GPU benchmark runs require danger-full-access; "
            "Claude Code ignores this field."
        ),
    )

    @model_validator(mode="after")
    def _reject_unresolved_secret(self) -> "AgentConfig":
        name = _unresolved_env_var(self.auth_token)
        if name:
            raise ValueError(
                f"agent.auth_token references ${{{name}}}, which is not set. Export {name}=<token>, "
                f"or add {name}=<token> to .env in the repo root (.env is gitignored)."
            )
        return self


class RunKnobs(_Base):
    """Run-level knobs that are otherwise CLI flags / env vars. CLI flags still override these."""

    # None leaves the agent driver’s default unchanged.
    device: str | None = Field(
        None, description="'cpu' or 'cuda'. None -> use the driver's own default."
    )
    workspace_dir: str = Field(
        "",
        description="Where the driver builds the clean solver workspace. Empty -> a system temp dir "
        "OUTSIDE the repo (so the solver can never reach a cases/... answer folder). Set to pin it.",
    )
    repo: str = Field(
        "",
        description="Path to the KACoBench checkout (empty -> $KACO_REPO or an upward guess).",
    )
    # agent_user is None-by-default (NOT "kacoagent") for the same reason as device: a config that
    # sets no agent_user must NOT override an explicit KACO_AGENT_USER="" (run-as-self, dev). None
    # means "config does not override"; the driver keeps its env/default. Only a YAML-explicit value
    # (including "" to force run-as-self) overrides.
    agent_user: str | None = Field(
        None,
        description="Low-privilege OS user the agentic driver runs the agent as (answer isolation). "
        "None = don't override the driver's KACO_AGENT_USER/default; \"\" = run as current user "
        "(weaker isolation; dev only); a name = that user.",
    )

    @model_validator(mode="after")
    def _validate_device(self) -> "RunKnobs":
        if self.device is not None and self.device not in ("cpu", "cuda"):
            raise ValueError(
                f"run.device must be 'cpu' or 'cuda' (or unset), got {self.device!r}"
            )
        return self


class RunConfig(_Base):
    """Optional agent settings and run options."""

    agent: AgentConfig | None = None
    run: RunKnobs = Field(default_factory=RunKnobs)


def _find_dotenv(start: Path) -> Path | None:
    """Search for a ``.env`` from *start* directory upward, BOUNDED at the project root.

    Returns the first ``.env`` found walking up from *start*, stopping once we reach (and check) the
    directory that looks like the project root — one containing ``pyproject.toml`` or ``.git``. This
    keeps ``.env`` discovery independent of the CURRENT WORKING DIRECTORY (so a driver launched from
    anywhere finds the secret next to its config) WITHOUT walking all the way to the filesystem root,
    where an unrelated ``/.env`` or ``$HOME/.env`` could be read by accident.
    """
    start = start.resolve()
    for base in (start, *start.parents):
        candidate = base / DOTENV_PATH
        if candidate.is_file():
            return candidate
        # Stop at the project root (inclusive: we already checked base/.env above).
        if (base / "pyproject.toml").is_file() or (base / ".git").exists():
            break
    return None


def load_config(path: str | Path) -> RunConfig:
    """Load + validate a ``config.yaml``: read YAML -> load .env -> interpolate ${ENV} -> validate.

    The ``.env`` is located by walking UP from the config file's directory (not the cwd), so secrets
    are found relative to the config regardless of where the driver was launched. Raises a readable
    error if the file is missing, is not a mapping, references an unset secret, or carries an unknown
    key (``extra="forbid"``).
    """
    p = Path(path).resolve()
    if not p.is_file():
        raise SystemExit(f"error: config file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise SystemExit(
            f"error: config {p} must be a YAML mapping (got {type(raw).__name__})."
        )
    dotenv = _find_dotenv(p.parent)
    if dotenv is not None:
        load_dotenv(dotenv)
    resolved = _resolve_env_vars(raw)
    try:
        return RunConfig(**resolved)
    except ValidationError as exc:
        # Turn pydantic's multi-line traceback into a clean, actionable message. Each error's own
        # message already names the field + the fix (see the _reject_unresolved_secret validators).
        problems = "\n".join(
            f"  - {'.'.join(str(x) for x in e['loc']) or '(top level)'}: {e['msg']}"
            for e in exc.errors()
        )
        raise SystemExit(f"error: invalid config {p}:\n{problems}")


__all__ = [
    "RunConfig",
    "AgentConfig",
    "RunKnobs",
    "load_config",
    "load_dotenv",
    "DOTENV_PATH",
]
