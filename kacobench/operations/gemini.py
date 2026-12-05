# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Gemini CLI 0.61.0 settings and session metadata; evaluation stays in the driver."""

from __future__ import annotations

import json
from pathlib import Path


def write_settings(
    config_dir: Path, model: str, max_turns: int, effort: str | None
) -> None:
    """Write settings beneath the per-case GEMINI_CLI_HOME, never the user's home."""
    if effort is not None and effort not in {"low", "medium", "high"}:
        raise ValueError("Gemini --agent-effort accepts low, medium, or high")
    settings = {
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False},
        "security": {"auth": {"selectedType": "gemini-api-key"}},
        "model": {"name": model, "maxSessionTurns": max_turns or -1},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
    }
    if effort:
        settings["modelConfigs"] = {
            "customOverrides": [
                {
                    "match": {"model": model},
                    "modelConfig": {
                        "generateContentConfig": {
                            "thinkingConfig": {"thinkingLevel": effort.upper()},
                        }
                    },
                }
            ]
        }
    directory = config_dir / ".gemini"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


def _json_lines(path: Path):
    with path.open() as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # Timeout/termination can leave a partial final line.


def _response_count(config_dir: Path, session_id: str | None) -> int | None:
    if not session_id:
        return None
    for path in (config_dir / ".gemini" / "tmp").glob(
        f"*/chats/session-*-{session_id[:8]}.jsonl"
    ):
        rows = iter(_json_lines(path))
        if next(rows, {}).get("sessionId") != session_id:
            continue
        # Gemini appends updated copies of a message; count each response only once.
        return len(
            {
                row["id"]
                for row in rows
                if row.get("type") == "gemini" and row.get("id") and row.get("tokens")
            }
        )
    return None


def session_metadata(events_path: Path, config_dir: Path) -> dict:
    events = list(_json_lines(events_path))
    init = next((event for event in events if event.get("type") == "init"), {})
    result = next(
        (event for event in reversed(events) if event.get("type") == "result"), {}
    )
    stats = result.get("stats") or {}
    errors = [
        event
        for event in events
        if event.get("type") == "error" and event.get("severity") == "error"
    ]
    limit_reached = any(
        "Maximum session turns" in event.get("message", "") for event in errors
    )
    limit_reached |= (result.get("error") or {}).get("type") == "FatalTurnLimitedError"
    return {
        "backend": "gemini",
        "session_id": init.get("session_id"),
        "model": init.get("model"),
        "num_turns": _response_count(config_dir, init.get("session_id")),
        "duration_ms": stats.get("duration_ms"),
        "usage": stats,
        "error": result.get("error"),
        "is_error": bool(errors) or result.get("status") != "success",
        "stop_reason": "max_turns" if limit_reached else None,
    }
