# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Enable `python -m kacobench.cli` (mirrors the `kaco` console-script entry point)."""

from __future__ import annotations

from kacobench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
