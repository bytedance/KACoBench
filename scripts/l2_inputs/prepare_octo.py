#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Run Octo activation capture and L2 packaging in their required environments."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402


def _run(command: list[str]) -> None:
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"Octo source stage failed ({completed.returncode}): {' '.join(command)}"
        )


def capture(
    *,
    repo_root: Path,
    checkpoint_dir: Path,
    candidate_source: Path,
    input: Path,
    reference: Path,
    package_python: Path,
    asset_root: Path,
) -> None:
    target = repo_root / "scripts/l2_inputs/octo_stages.py"
    with tempfile.TemporaryDirectory(
        prefix=".octo_cli_capture_", dir=asset_root
    ) as directory:
        capture_npz = Path(directory) / "capture.npz"
        capture_json = Path(directory) / "capture.json"
        # Both stages inherit this process environment, including the panel
        # purpose selected by the unified pipeline.
        _run(
            [
                sys.executable,
                str(target),
                "capture",
                "--case-meta",
                str(
                    repo_root
                    / "cases/l3/robotics/octo_bridge_action_fidelity/full/meta.json"
                ),
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--candidate-source",
                str(candidate_source),
                "--input",
                str(input),
                "--reference",
                str(reference),
                "--capture-npz",
                str(capture_npz),
                "--capture-json",
                str(capture_json),
            ]
        )
        _run(
            [
                # Preserve the venv launcher path. Resolving it follows the
                # ``bin/python`` symlink to the host interpreter and loses the
                # package environment's site-packages.
                str(package_python),
                str(target),
                "package",
                "--capture-npz",
                str(capture_npz),
                "--capture-json",
                str(capture_json),
                "--asset-root",
                str(asset_root),
            ]
        )


def main() -> int:
    return run_capture_cli(
        capture,
        repo_root=ROOT,
        checkpoint_dir=None,
        candidate_source=None,
        input=None,
        reference=None,
        package_python=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
