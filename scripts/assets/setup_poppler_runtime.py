#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Install the native PDF/scorer libraries used by M1-1 into a repo-local runtime.

This deliberately downloads Debian packages without installing them through
dpkg/apt.  Their files are extracted below ``.kaco`` so no system path is
modified and no root privilege is required.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


PACKAGES = (
    "fontconfig-config",
    "libdeflate0",
    "libexpat1",
    "libfontconfig1",
    "libdrm2",
    "libjbig0",
    "libjpeg62-turbo",
    "liblcms2-2",
    "liblerc4",
    "liblzma5",
    "libnspr4",
    "libnss3",
    "libopenjp2-7",
    "libpoppler126",
    "libasound2",
    "libatk-bridge2.0-0",
    "libatk1.0-0",
    "libatspi2.0-0",
    "libgbm1",
    "libsqlite3-0",
    "libtiff6",
    "libwebp7",
    "libwayland-server0",
    "libxcomposite1",
    "libxdamage1",
    "libxfixes3",
    "libxkbcommon0",
    "libxrandr2",
    "libxrender1",
    "libxi6",
    "libzstd1",
    "poppler-utils",
)

CHROMIUM_LIBRARIES = (
    "libasound.so.2",
    "libatk-1.0.so.0",
    "libatk-bridge-2.0.so.0",
    "libatspi.so.0",
    "libgbm.so.1",
    "libXcomposite.so.1",
    "libXdamage.so.1",
    "libXfixes.so.3",
    "libXi.so.6",
    "libxkbcommon.so.0",
    "libXrandr.so.2",
    "libXrender.so.1",
    "libdrm.so.2",
    "libwayland-server.so.0",
)


def _complete(root: Path) -> bool:
    libraries = root / "usr/lib/x86_64-linux-gnu"
    return (root / "usr/bin/pdftoppm").is_file() and all(
        (libraries / name).is_file() for name in CHROMIUM_LIBRARIES
    )


def _runtime_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    libraries = root / "usr/lib/x86_64-linux-gnu"
    root_libraries = root / "lib/x86_64-linux-gnu"
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        part for part in (str(libraries), str(root_libraries), existing) if part
    )
    return env


def _verify(root: Path) -> None:
    executable = root / "usr/bin/pdftoppm"
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError(f"repo-local pdftoppm is unavailable: {executable}")
    missing = [
        name
        for name in CHROMIUM_LIBRARIES
        if not (root / "usr/lib/x86_64-linux-gnu" / name).is_file()
    ]
    if missing:
        raise RuntimeError(f"repo-local Chromium libraries are unavailable: {missing}")
    completed = subprocess.run(
        [str(executable), "-v"],
        env=_runtime_env(root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"repo-local pdftoppm failed ({completed.returncode}): {completed.stdout.strip()}"
        )
    version = next(
        (line.strip() for line in completed.stdout.splitlines() if line.strip()),
        "version unavailable",
    )
    print(f"Poppler runtime ready: {executable} ({version})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    args = parser.parse_args()
    runtime_dir = args.runtime_dir.resolve()
    root = runtime_dir / "root"
    if _complete(root):
        _verify(root)
        return 0

    for command in ("apt-get", "dpkg-deb"):
        if shutil.which(command) is None:
            raise RuntimeError(
                f"{command} is required to prepare the repo-local Poppler runtime "
                "(currently supported on Debian 12 Linux hosts)"
            )

    runtime_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".poppler-download-", dir=runtime_dir.parent
    ) as temporary_text:
        temporary = Path(temporary_text)
        subprocess.run(["apt-get", "download", *PACKAGES], cwd=temporary, check=True)
        staged = temporary / "root"
        staged.mkdir()
        archives = sorted(temporary.glob("*.deb"))
        if len(archives) != len(PACKAGES):
            raise RuntimeError(
                f"expected {len(PACKAGES)} Poppler packages, downloaded {len(archives)}"
            )
        for archive in archives:
            subprocess.run(
                ["dpkg-deb", "--extract", str(archive), str(staged)], check=True
            )
        _verify(staged)
        if runtime_dir.exists():
            shutil.rmtree(runtime_dir)
        runtime_dir.mkdir(parents=True)
        staged.rename(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
