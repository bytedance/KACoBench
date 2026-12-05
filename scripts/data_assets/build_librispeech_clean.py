#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build LibriSpeech clean train proxy and complete test-clean scoring assets."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.librispeech_clean import (
    DATASET_KEY,
    build_manifest,
    download_sources,
    process_sources,
)  # noqa: E402
from kacobench.data_assets.manifest import canonical_json_bytes, write_atomic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    download_sources(args.source_root)
    processed = process_sources(args.source_root, args.output_root)
    payload = canonical_json_bytes(build_manifest(processed))
    local = args.output_root / f"{DATASET_KEY}.manifest.json"
    write_atomic(local, payload)
    if args.manifest_output is not None:
        write_atomic(args.manifest_output, payload)
    print(local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
