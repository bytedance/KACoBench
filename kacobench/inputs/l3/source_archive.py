# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Integrity check for pinned, commit-named source archives used at evaluation time.

``AssetError`` is the shared asset-contract error; the dataset builders in
``kacobench.data_assets`` raise the same class (re-exported by ``kacobench.data_assets.manifest``)."""

from __future__ import annotations

import gzip
import tarfile
from pathlib import Path


class AssetError(ValueError):
    """A source or processed dataset asset violated its frozen contract."""


def validate_source_archive(path: Path, root_name: str) -> None:
    """Check a commit-named tar.gz is readable without binding its compression bytes."""
    if not path.is_file() or path.stat().st_size == 0:
        raise AssetError(f"source archive is missing or empty: {path}")
    with gzip.open(path, "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            count = 0
            for member in archive:
                if member.name.split("/", 1)[0] != root_name:
                    raise AssetError(f"source archive version differs: {path}")
                count += member.isfile()
        # Finish the gzip stream so truncation/CRC errors cannot be mistaken for success.
        while stream.read(1024 * 1024):
            pass
    if not count:
        raise AssetError(f"source archive has no files: {path}")


__all__ = ["AssetError", "validate_source_archive"]
