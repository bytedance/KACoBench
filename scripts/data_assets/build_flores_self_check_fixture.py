#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned 64-row optional FLORES-200 dev translation fixture."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.data_assets.flores_fixture import (  # noqa: E402
    build_manifest,
    process_sources,
    stage_sources,
)
from kacobench.data_assets.manifest import canonical_json_bytes, write_atomic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    args = parser.parse_args()
    paths = stage_sources(args.source_root or args.output_root / "raw")
    payload = canonical_json_bytes(
        build_manifest(process_sources(paths, args.output_root))
    )
    write_atomic(args.output_root / "manifest.json", payload)
    write_atomic(args.manifest_output, payload)
    print(args.output_root / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
