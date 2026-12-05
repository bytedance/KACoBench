#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen 12-complete-assay ProteinGym v1.3 data asset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.manifest import canonical_json_bytes, write_atomic  # noqa: E402
from kacobench.data_assets.proteingym import (  # noqa: E402
    DATASET_KEY,
    build_manifest,
    download_source_files,
    process_sources,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    sources = download_source_files((args.source_root or args.output_root / "raw"))
    processed = process_sources(sources, args.output_root / "processed")
    payload = canonical_json_bytes(build_manifest(processed))
    local = args.output_root / f"{DATASET_KEY}.manifest.json"
    write_atomic(local, payload)
    if args.manifest_output is not None:
        write_atomic(args.manifest_output, payload)
    print(local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
