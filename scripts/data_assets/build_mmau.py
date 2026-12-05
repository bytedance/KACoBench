#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen MMAU v05.15.25 test-mini full scoring asset."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from kacobench.data_assets.manifest import canonical_json_bytes, write_atomic  # noqa: E402
from kacobench.data_assets.mmau import (
    DATASET_KEY,
    build_manifest,
    download_sources,
    process_sources,
)  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--manifest-output", type=Path)
    a = p.parse_args()
    download_sources(a.source_root)
    payload = canonical_json_bytes(
        build_manifest(process_sources(a.source_root, a.output_root))
    )
    local = a.output_root / f"{DATASET_KEY}.manifest.json"
    write_atomic(local, payload)
    if a.manifest_output is not None:
        write_atomic(a.manifest_output, payload)
    print(local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
