#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen FLEURS German-to-English speech-translation asset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.data_assets.fleurs_de_en import (  # noqa: E402
    build_asset,
    build_manifest,
    REPOSITORY,
    REVISION,
    SOURCE_FILES,
)
from kacobench.data_assets.manifest import canonical_json_bytes, write_atomic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    args = parser.parse_args()
    missing = [name for name in SOURCE_FILES if not (args.source_root / name).is_file()]
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(
            REPOSITORY,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=missing,
            local_dir=str(args.source_root),
        )
    payload = canonical_json_bytes(
        build_manifest(build_asset(args.source_root, args.output_root))
    )
    write_atomic(args.output_root / "manifest.json", payload)
    write_atomic(args.manifest_output, payload)
    print(args.output_root / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
