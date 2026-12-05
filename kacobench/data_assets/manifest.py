# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Small, dependency-free primitives shared by dataset authoring commands."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping
from urllib.request import Request, urlopen

# Re-exported: the source-archive check is also used at evaluation time, so it lives in the
# shipped runtime; dataset builders keep importing both names from here (one AssetError class).
from kacobench.inputs.l3.source_archive import AssetError, validate_source_archive  # noqa: F401


def canonical_json_bytes(value: Any) -> bytes:
    """Return the repository's canonical, finite JSON representation."""

    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AssetError("value is not canonical finite JSON") from exc


def sha256_file(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path: Path, payload: bytes) -> None:
    """Atomically replace ``path`` with ``payload``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> tuple[int, str, int]:
    """Write canonical JSON Lines and return ``(rows, sha256, bytes)``."""

    parts: list[bytes] = []
    count = 0
    for row in rows:
        parts.append(canonical_json_bytes(row))
        count += 1
    payload = b"".join(parts)
    write_atomic(path, payload)
    return count, hashlib.sha256(payload).hexdigest(), len(payload)


def download_verified_file(*, url: str, target: Path) -> None:
    """Stream a version-pinned HTTPS file; publish only a complete transfer."""

    if target.exists():
        if not target.is_file() or not target.stat().st_size:
            raise AssetError(f"existing source is missing or empty: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.download.", dir=target.parent
    )
    temporary_path = Path(temporary)
    request = Request(url, headers={"User-Agent": "KACoBench-data-authoring/1"})
    try:
        try:
            observed_bytes = 0
            with (
                os.fdopen(fd, "wb") as output,
                urlopen(request, timeout=60) as response,
            ):
                if response.status != 200:
                    raise AssetError("server did not return a complete file response")
                declared = response.headers.get("Content-Length")
                while chunk := response.read(1024 * 1024):
                    observed_bytes += len(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        except AssetError:
            raise
        except Exception as exc:
            raise AssetError(f"failed to download official source {url}") from exc
        if not observed_bytes or (
            declared is not None and observed_bytes != int(declared)
        ):
            raise AssetError("downloaded source is incomplete or has the wrong size")
        os.replace(temporary_path, target)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
