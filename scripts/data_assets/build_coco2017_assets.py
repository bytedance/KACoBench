#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Download and normalize frozen COCO 2017 proxy and scoring assets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kacobench.data_assets.coco2017 import (  # noqa: E402
    TRAIN_IMAGE_URL,
    build_manifest,
    download_annotation_file,
    download_source_files,
    process_sources,
)
from kacobench.data_assets.coco2017_proxy import (  # noqa: E402
    _parse_selected_train,
    _read_train_member,
    augment_manifest,
    process_train_proxy,
)
from kacobench.data_assets.manifest import (  # noqa: E402
    AssetError,
    canonical_json_bytes,
    write_atomic,
)


def _download_proxy_images(annotation_zip: Path, destination: Path) -> None:
    parsed = _parse_selected_train(_read_train_member(annotation_zip))
    destination.mkdir(parents=True, exist_ok=True)
    selected_ids = tuple(parsed["selected_ids"])
    ready = sum(
        (destination / parsed["images"][image_id]["file_name"]).is_file()
        for image_id in selected_ids
    )
    print(
        f"COCO train2017 proxy images: {ready} ready, {len(selected_ids) - ready} to download"
    )

    def download_one(image_id: int) -> None:
        filename = parsed["images"][image_id]["file_name"]
        target = destination / filename
        if target.exists():
            return
        request = Request(
            TRAIN_IMAGE_URL.format(filename=filename),
            headers={"User-Agent": "KACoBench-data-authoring/1"},
        )
        last_error: BaseException | None = None
        for attempt in range(3):
            fd, temporary = tempfile.mkstemp(prefix=f".{filename}.", dir=destination)
            temp_path = Path(temporary)
            try:
                with (
                    os.fdopen(fd, "wb") as output,
                    urlopen(request, timeout=60) as response,
                ):
                    while chunk := response.read(1 << 20):
                        output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temp_path, target)
                return
            except (TimeoutError, URLError) as exc:
                last_error = exc
            finally:
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass
            time.sleep(2**attempt)
        raise AssetError(
            f"could not download COCO proxy image: {filename}"
        ) from last_error

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(download_one, selected_ids))
    print(f"COCO train2017 proxy images: {len(selected_ids)} ready")


def build(output_root: Path) -> dict:
    raw = output_root / "_sources" / "coco2017"
    scoring_dir = output_root / "coco_val2017_instances"
    proxy_dir = output_root / "coco_train2017_proxy"
    val_archive, annotation_archive = download_source_files(raw)
    proxy_images = raw / "train_proxy_images_category_first_v2"
    _download_proxy_images(annotation_archive, proxy_images)
    scoring = process_sources(val_archive, annotation_archive, scoring_dir)
    proxy = process_train_proxy(annotation_archive, proxy_images, proxy_dir)
    return augment_manifest(build_manifest(scoring), proxy)


def build_proxy(output_root: Path) -> dict:
    """Build only the 80-image category-first train2017 self-check proxy."""

    raw = output_root / "_sources" / "coco2017"
    annotation_archive = download_annotation_file(raw)
    proxy_images = raw / "train_proxy_images_category_first_v2"
    _download_proxy_images(annotation_archive, proxy_images)
    return process_train_proxy(
        annotation_archive,
        proxy_images,
        output_root / "coco_train2017_proxy",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument(
        "--proxy-only",
        action="store_true",
        help="prepare only the 80-image category-first train2017 self-check proxy",
    )
    args = parser.parse_args()
    if args.proxy_only:
        proxy = build_proxy(args.output_root)
        payload = canonical_json_bytes(
            {
                "artifact_kind": "dataset_asset_manifest",
                "schema_version": 1,
                "dataset_key": "coco_train2017_proxy",
                "proxy": proxy,
            }
        )
        local = args.output_root / "coco_train2017_proxy" / "manifest.json"
    else:
        payload = canonical_json_bytes(build(args.output_root))
        local = args.output_root / "coco2017_detection_proxy_and_scoring.manifest.json"
    if args.manifest_output:
        write_atomic(args.manifest_output, payload)
    write_atomic(local, payload)
    print(local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
