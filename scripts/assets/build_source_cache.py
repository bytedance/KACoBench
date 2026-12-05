#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fetch the pinned source trees used by the current L3 loaders."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.assets.asset_utils import ROOT, checkout, download
from kacobench import asset_paths
from kacobench.data_assets.manifest import validate_source_archive

SOURCES = {
    "DeepSeek-VL-681bffb4519856ad27cc17531aacde31ddf6f1a7": (
        "deepseek-ai/DeepSeek-VL",
        "681bffb4519856ad27cc17531aacde31ddf6f1a7",
    ),
    "yolox-0.1.1rc0": (
        "Megvii-BaseDetection/YOLOX",
        "e1052df71842031413f6030723c3607b839c80ce",
    ),
    "internimage-31c962d": (
        "OpenGVLab/InternImage",
        "31c962dc6c1ceb23e580772f7daaa6944694fbe6",
    ),
    "NVlabs-VILA-36f6adcd": ("NVlabs/VILA", "36f6adcd11a10be1580caeb7e647e1b6f8517f89"),
    "mattergen-v1.0.3": (
        "microsoft/mattergen",
        "842ffe735f7d06cec89d56aa23d9f001e1124b30",
    ),
    "prithvi-wxc-v1.0.0": (
        "NASA-IMPACT/Prithvi-WxC",
        "ecfd69b2e94b6505d3accbdecf095b92fd18411e",
    ),
    "octo-v0.1.0": ("octo-models/octo", "37951e4e6d708fd76374f6e09e716763fe2673b1"),
    "kaco-olmocr-f7cfe4c": (
        "allenai/olmocr",
        "f7cfe4c22098b154c76b6ec950d1c0a464eecf8d",
    ),
    "dlimp-d08da385": ("kvablack/dlimp", "d08da3852c149548aaa8551186d619d87375df08"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = asset_paths.source_cache(repo_root=ROOT)
    failed = []
    for name, (repo, revision) in SOURCES.items():
        try:
            checkout(
                f"https://github.com/{repo}.git",
                revision,
                root / name,
                verify_only=args.verify_only,
            )
            print(f"READY {name}", flush=True)
        except Exception as exc:
            failed.append(name)
            print(f"FAIL {name}: {exc}", flush=True)
    # Octo's existing input author and worker require the exact upstream archive.
    try:
        archive = download(
            "https://github.com/octo-models/octo/archive/37951e4e6d708fd76374f6e09e716763fe2673b1.tar.gz",
            root / "archives/octo-37951e4.tar.gz",
            verify_only=args.verify_only,
        )
        validate_source_archive(
            archive, "octo-37951e4e6d708fd76374f6e09e716763fe2673b1"
        )
    except Exception as exc:
        failed.append("octo-archive")
        print(f"FAIL octo-archive: {exc}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
