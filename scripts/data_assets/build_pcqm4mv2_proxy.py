#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Extract the first 128 labeled official PCQM4Mv2 train molecules for self-check."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.data_assets.build_pcqm4mv2_panel import (
    RECIPE,
    prepare_source,
)

SOURCE_URL = json.loads(RECIPE.read_text())["source"]["archive"]["url"]
COUNT = 128


def build(source_root: Path, output_root: Path) -> dict:
    import torch

    raw_root = prepare_source(source_root)

    # The official OGB split is a torch-serialized dictionary of NumPy indices.
    split = torch.load(
        raw_root / "split_dict.pt", map_location="cpu", weights_only=False
    )
    train_order = [int(index) for index in split["train"]]
    needed = set(train_order[:COUNT])
    selected = {}
    with gzip.open(
        raw_root / "raw/data.csv.gz", "rt", encoding="utf-8", newline=""
    ) as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if index not in needed:
                continue
            target = float(row["homolumogap"])
            if not math.isfinite(target):
                raise ValueError(
                    f"official train molecule {index} lacks a finite label"
                )
            selected[index] = {
                "molecule_id": f"pcqm4mv2_train_{index}",
                "smiles": row["smiles"],
                "homolumogap_ev": target,
            }
            if len(selected) == COUNT:
                break
    if len(selected) != COUNT:
        raise ValueError(f"expected {COUNT} train molecules, found {len(selected)}")
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "train_proxy.jsonl").open("w", encoding="utf-8") as handle:
        for index in train_order[:COUNT]:
            handle.write(json.dumps(selected[index]) + "\n")
    return {
        "source": SOURCE_URL,
        "release": 1,
        "split": "train",
        "rows": COUNT,
        "selection": "first 128 entries in official train split order",
        "output": "train_proxy.jsonl",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    manifest = build(args.source_root, args.output_root)
    if args.manifest_output:
        args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PCQM4Mv2 public quality: {COUNT} train molecules -> {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
