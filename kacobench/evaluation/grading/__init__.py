# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal grading orchestration for L1, L2 and L3."""

import os
from pathlib import Path


def repository_root() -> Path:
    """Locate checkout resources; installed, staged graders use their working directory."""
    configured = os.environ.get("KACO_REPO")
    if configured:
        return Path(configured).expanduser().resolve()
    for root in (Path.cwd(), Path(__file__).resolve().parents[3]):
        try:
            if (root / "cases").is_dir():
                return root
        except PermissionError:
            # A low-privilege grading user started inside the locked (0700) checkout.
            continue
    return Path.cwd()
