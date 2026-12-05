#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the frozen Graphormer valid panel from the official OGB archive."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.assets.asset_utils import download
from kacobench.data_assets.recipes import RECIPE_DIR

KEY = "ogb_pcqm4mv2_valid_4096"
RECIPE = RECIPE_DIR / f"{KEY}.json"


def prepare_source(source_root: Path, *, allow_download: bool = True) -> Path:
    members = ("pcqm4m-v2/raw/data.csv.gz", "pcqm4m-v2/split_dict.pt")
    if all((source_root / member).is_file() for member in members):
        return source_root / "pcqm4m-v2"
    recipe = json.loads(RECIPE.read_text())
    spec = recipe["source"]["archive"]
    archive = download(
        spec["url"], source_root / spec["path"], verify_only=not allow_download
    )
    with zipfile.ZipFile(archive) as bundle:
        for member in members:
            path = source_root / member
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
                    with bundle.open(member) as src:
                        shutil.copyfileobj(src, tmp)
                    tmp.flush()
                    try:
                        os.link(tmp.name, path)
                    except FileExistsError:
                        pass
    return source_root / "pcqm4m-v2"


def build(source_root: Path, output_root: Path) -> None:
    import torch

    raw = prepare_source(source_root)
    # This legacy NumPy pickle comes from the fixed official release in the
    # trusted resource cache. Archive extraction checks CRC and member sizes.
    split = torch.load(raw / "split_dict.pt", map_location="cpu", weights_only=False)
    valid = [int(index) for index in split["valid"]]
    if len(valid) != 73545 or len(set(valid)) != len(valid):
        raise ValueError("PCQM4Mv2 valid split differs")
    seed = "kaco-pcqm4mv2-valid-panel-v1"
    selected = sorted(
        sorted(valid, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())[
            :4096
        ]
    )
    needed = set(selected)
    inputs, references = [], []
    with gzip.open(
        raw / "raw/data.csv.gz", "rt", encoding="utf-8", newline=""
    ) as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if index not in needed:
                continue
            molecule_id = (
                "pcqm4mv2_"
                + hashlib.sha256(
                    f"pcqm4mv2-valid-panel-v1:{index}".encode()
                ).hexdigest()[:32]
            )
            inputs.append({"molecule_id": molecule_id, "smiles": row["smiles"]})
            references.append(
                {
                    "molecule_id": molecule_id,
                    "homolumogap_ev": float(row["homolumogap"]),
                }
            )
    recipe = json.loads(RECIPE.read_text())
    for role, rows in [("inputs", inputs), ("references", references)]:
        binding = recipe["processed"][role]
        path = output_root / "processed" / binding["relative_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(
                json.dumps(
                    row,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
                for row in rows
            )
        )
    # Keep source and output bindings alongside the generated panel.
    shutil.copyfile(RECIPE, output_root / f"{KEY}.manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    build(args.source_root, args.output_root)
    print(f"READY Graphormer: {args.output_root}")


if __name__ == "__main__":
    main()
