#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Freeze the official NTREX-128 English-to-Simplified-Chinese test set."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.recipes import load_recipe
from kacobench.data_assets.manifest import (
    AssetError,
    canonical_json_bytes,
    download_verified_file,
    write_atomic,
    write_jsonl,
)  # noqa: E402


_RECIPE = load_recipe("ntrex")
REPOSITORY = _RECIPE["repository"]
REVISION = _RECIPE["revision"]
FILES = _RECIPE["files"]
ROWS = 1_997


def _stage(output_root: Path) -> Path:
    destination = output_root / "_sources" / f"ntrex_{REVISION}"
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{expected['repo_path']}"
        download_verified_file(url=url, target=destination / name)
    return destination


def _lines(path: Path) -> list[str]:
    lines = path.read_text("utf-8").splitlines()
    if len(lines) != ROWS or any(not line.strip() for line in lines):
        raise AssetError(f"NTREX row universe drifted: {path.name}")
    return lines


def build(output_root: Path, source_root: Path | None = None) -> dict:
    source = _stage(source_root or output_root)
    english = _lines(source / "newstest2019-src.eng.txt")
    chinese = _lines(source / "newstest2019-ref.zho-CN.txt")
    document_ids = _lines(source / "DOCUMENT_IDS.tsv")
    inputs, references = [], []
    for ordinal, (src, ref, document_id) in enumerate(
        zip(english, chinese, document_ids, strict=True)
    ):
        canonical = f"ntrex128:eng-zho-CN:{ordinal}:{document_id}"
        sample_id = (
            "ntrex_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
        )
        inputs.append(
            {"sample_id": sample_id, "source_text": src, "source_language": "eng"}
        )
        references.append(
            {"sample_id": sample_id, "reference_text": ref, "target_language": "zho-CN"}
        )
    processed = output_root / "ntrex128_eng_zho_cn"
    input_path = processed / "ntrex_eng_inputs.jsonl"
    reference_path = processed / "ntrex_zho_cn_references.jsonl"
    n1, sha1, bytes1 = write_jsonl(input_path, inputs)
    n2, sha2, bytes2 = write_jsonl(reference_path, references)
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": "ntrex128_eng_zho_cn",
        "source": {
            "repository": f"https://github.com/{REPOSITORY}",
            "revision": REVISION,
            "config": "NTREX-128 eng source with zho-CN reference",
            "split": "newstest2019 full",
            "files": [{"path": name, **FILES[name]} for name in sorted(FILES)],
        },
        "proxy": {
            "source": "FLORES-200 English/Simplified Chinese dev fixture; separate from NTREX scoring",
            "selected_rows": 64,
            "formal_candidate_mount": False,
        },
        "scoring": {
            "selection": "all 1997 official aligned lines in physical file order; no sampling",
            "selected_rows": n1,
            "candidate_visible_fields": ["current English source sentence only"],
            "evaluator_only_fields": [
                "Simplified Chinese reference",
                "document id",
                "sample identity",
                "future rows",
            ],
            "metric": "chrF++ (character order 6, word order 2, beta 2) via a pinned scorer implementation at case integration",
            "input": {
                "path": input_path.name,
                "rows": n1,
                "bytes": bytes1,
                "sha256": sha1,
            },
            "reference": {
                "path": reference_path.name,
                "rows": n2,
                "bytes": bytes2,
                "sha256": sha2,
                "evaluator_only": True,
            },
        },
        "isolation": {
            "input_and_reference_files_separate": True,
            "worker_receives_current_source_only": True,
            "metric_recipe_public": True,
        },
        "license": {
            "evidence": "pinned repository LICENSE.md contains source-component and translation licensing terms",
            "uniform_spdx": None,
            "redistribution_review_open": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    payload = canonical_json_bytes(build(args.output_root, args.source_root))
    if args.manifest_output:
        write_atomic(args.manifest_output, payload)
    write_atomic(args.output_root / "ntrex128_eng_zho_cn" / "manifest.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
