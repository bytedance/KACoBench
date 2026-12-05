#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare every dataset consumed by the active L3 case tree.

Completed local assets are reused. Missing public assets are downloaded and
processed by their builders, including the pinned model-generated panels.
The active case tree remains the source of the dataset inventory.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CASES_ROOT = ROOT / "cases" / "l3"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assets.asset_utils import install_asset
from kacobench.data_assets.recipes import load_recipe
from scripts.data_assets.build_l3_panels import BASE_DATASETS
from kacobench.inputs.l3.datasets import (  # noqa: E402
    DATASET_CACHE_DIR,
    DatasetMissing,
    DatasetRecipe,
    _cache_path,
    load_examples,
    process_rows,
)
from kacobench.evaluation.l3.official_ifeval import (  # noqa: E402
    REVISION as IFEVAL_REVISION,
    SOURCE_MEMBERS as IFEVAL_SOURCE_MEMBERS,
)
from kacobench.inputs.l3.public_panel import (  # noqa: E402
    fixture_for,
)


# These are execution adapters, not a second dataset census. The active keys
# still come exclusively from cases/l3/**/meta.json; this table only says how a
# missing public asset can be built with the existing authoring scripts.
DIRECT_BUILDERS: dict[str, tuple[tuple[str, ...], ...]] = {
    "pcqm4mv2_train_proxy": (
        (
            "scripts/data_assets/build_pcqm4mv2_proxy.py",
            "--source-root",
            "{sources}/pcqm4mv2",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "fleurs_de_en_alignment": (
        (
            "scripts/data_assets/build_fleurs_de_en.py",
            "--source-root",
            "{sources}/fleurs",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "proteingym_v1_3_stratified_12_complete_single_assays": (
        (
            "scripts/data_assets/build_proteingym.py",
            "--source-root",
            "{sources}/proteingym",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "uniprot_swissprot_2026_02_continuation_1000": (
        (
            "scripts/data_assets/build_swissprot_continuation.py",
            "--source-root",
            "{sources}/swissprot",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "ade20k_segmentation": (
        (
            "scripts/data_assets/build_ade20k_segmentation.py",
            "--source-root",
            "{base}",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "cifar100_knn": (
        (
            "scripts/data_assets/build_cifar100_knn.py",
            "--source-root",
            "{base}",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "coco_train2017_proxy": (
        (
            "scripts/data_assets/build_coco2017_assets.py",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
            "--proxy-only",
        ),
    ),
    "coco_val2017_instances": (
        (
            "scripts/data_assets/build_coco2017_assets.py",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "coco_caption_panels": (
        (
            "scripts/data_assets/build_coco2017_assets.py",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest_dir}/coco2017.json",
        ),
        (
            "scripts/data_assets/build_coco_caption_panels.py",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "coco_t2i_clipscore": (
        (
            "scripts/data_assets/build_stable_diffusion_panel.py",
            "--source-root",
            "{base}/coco_caption_panels",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "genomic_benchmarks_v1_human_enhancers_cohn": (
        (
            "scripts/data_assets/build_genomic_benchmarks.py",
            "--source-root",
            "{sources}/genomic_benchmarks_v1",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "hotpotqa_distractor": (
        (
            "scripts/data_assets/build_hotpotqa.py",
            "--source-root",
            "{base}",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "humaneval_official_164": (
        (
            "scripts/data_assets/build_humaneval.py",
            "--source-root",
            "{base}",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "ifeval_checker_coverage_25_self_check": (
        (
            "scripts/data_assets/build_ifeval_self_check_fixture.py",
            "--source-dir",
            "{base}/_sources/ifeval_1eb8bb0cbe5fd9072311ae3fd760e3644fee690b",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "ifeval_official_prefix_60": (
        (
            "scripts/data_assets/build_ifeval.py",
            "--source-root",
            "{base}",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "lambada_openai_test_full_5153": (
        (
            "scripts/data_assets/build_lambada_openai.py",
            "--source-root",
            "{sources}/lambada_openai",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "librispeech_clean_train_proxy_test_scoring": (
        (
            "scripts/data_assets/build_librispeech_clean.py",
            "--source-root",
            "{sources}/librispeech_clean",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "flores200_eng_latn_zho_hans_dev_64_self_check": (
        (
            "scripts/data_assets/build_flores_self_check_fixture.py",
            "--source-root",
            "{sources}/flores200",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "mmau_v05_15_25_test_mini_full": (
        (
            "scripts/data_assets/build_mmau.py",
            "--source-root",
            "{sources}/mmau",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "msrvtt_test_1k_full_train_proxy_128": (
        (
            "scripts/data_assets/build_msrvtt.py",
            "--source-root",
            "{sources}/msrvtt",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "ntrex128_eng_zho_cn": (
        (
            "scripts/data_assets/build_ntrex_eng_zho.py",
            "--source-root",
            "{base}",
            "--output-root",
            "{root}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "ocrbench_v1_full_1000": (
        (
            "scripts/data_assets/build_ocrbench.py",
            "--source-root",
            "{sources}/ocrbench",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "synthetic_ocr_6x4_self_check": (
        (
            "scripts/data_assets/build_ocr_self_check_fixture.py",
            "--font-source-root",
            "{sources}/dejavu_fonts_2_37",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "synthetic_document_ocr_8_self_check": (
        (
            "scripts/data_assets/build_document_self_check_fixture.py",
            "--font-source-root",
            "{sources}/dejavu_fonts_2_37",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "pcam_knn_train10000_test5000": (
        (
            "scripts/data_assets/build_pcam.py",
            "--source-root",
            "{sources}/pcam",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
        ),
    ),
    "cnndm_3_0_0_summarization": (
        (
            "scripts/data_assets/build_cnndm_summarization.py",
            "--source-root",
            "{base}",
            "--output-root",
            "{root}",
            "--manifest",
            "{manifest}",
        ),
    ),
}

# Every special dataset has a source-to-panel preparation command.
for _key in (
    "beir_trec_covid_anserini_bm25_top100",
    "ogb_pcqm4mv2_valid_4096",
    "mattergen_denoiser_panel",
    "octo_bridge_debug_action_fidelity",
    "olmocr_bench_official_full_1403",
    "prithvi_wxc_official_rollout",
):
    DIRECT_BUILDERS[_key] = (
        (
            "scripts/data_assets/build_special_datasets.py",
            "--key",
            _key,
            "--source-root",
            "{base}/_sources"
            if _key == "prithvi_wxc_official_rollout"
            else "{sources}",
            "--output-root",
            "{target}",
            "--manifest-output",
            "{manifest}",
            "--device",
            "{device}",
        ),
    )


def collect_recipes() -> dict[str, dict[str, Any]]:
    recipes: dict[str, dict[str, Any]] = {}
    for meta_path in sorted(CASES_ROOT.rglob("meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("quality_mode") != "task_accuracy":
            continue
        blocks = [
            (meta.get("eval") or {}, (meta.get("eval") or {}).get("max_examples")),
        ]
        proxy = meta.get("proxy_recipe")
        if isinstance(proxy, dict):
            blocks.append((proxy, proxy.get("max_examples")))
        for block, cap in blocks:
            for raw in block.get("dataset_recipe") or []:
                recipe = {**raw, **load_recipe(raw["task"])}
                key = "__".join(
                    str(recipe.get(field, ""))
                    for field in ("task", "hf_id", "revision", "split")
                )
                recipes.setdefault(
                    key,
                    {"recipe": recipe, "max_examples": cap},
                )

        for info in (meta.get("eval") or {}).get("dataset_preparation", []):
            raw = info["recipe"]
            recipe = {**raw, **load_recipe(raw["task"])}
            key = "__".join(
                str(recipe[field]) for field in ("task", "hf_id", "revision", "split")
            )
            recipes.setdefault(key, {**info, "recipe": recipe})
    return recipes


def cached_source_rows(recipe: DatasetRecipe, limit: int | None):
    """Read the exact HF revision already prepared under datasets/source."""
    from datasets import config
    from datasets.naming import camelcase_to_snakecase
    from datasets.packaged_modules.cache.cache import Cache

    namespace, name = recipe.hf_id.split("/")
    root = Path(config.HF_DATASETS_CACHE)
    dataset_name = camelcase_to_snakecase(name)
    directory = (
        root / f"{namespace}___{dataset_name}" / (recipe.config_name or "default")
    )
    info = next(directory.glob(f"*/{recipe.revision}/dataset_info.json"), None)
    if info is None:
        return None
    builder = Cache(
        cache_dir=str(root),
        repo_id=recipe.hf_id,
        dataset_name=name,
        config_name=recipe.config_name,
        version=info.parent.parent.name,
        hash=recipe.revision,
    )
    if recipe.split not in builder.info.splits:
        return None
    split = recipe.split if limit is None else f"{recipe.split}[:{limit}]"
    rows = builder.as_dataset(split=split)
    return process_rows([dict(row) for row in rows], recipe.processing)


def collect_dataset_assets() -> set[str]:
    keys: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            key = value.get("dataset_key")
            if isinstance(key, str) and key:
                keys.add(key)
            subdir = value.get("asset_subdir")
            if isinstance(subdir, str) and subdir not in {"", "."}:
                keys.add(subdir)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for meta_path in sorted(CASES_ROOT.rglob("meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        visit(meta)
        # The reranker contract keeps its dataset record at the
        # metadata root with ``key`` rather than ``dataset_key``.
        legacy_asset = meta.get("dataset_asset") or {}
        legacy_key = legacy_asset.get("key")
        if isinstance(legacy_key, str) and legacy_key:
            keys.add(legacy_key)
    return keys


# Additional preparation outputs not listed in the scoring case bindings.
_PREPARATION_FILES = {
    "ade20k_segmentation": (
        "ade20k_train_proxy_inputs.jsonl",
        "ade20k_train_proxy_references.jsonl",
    ),
    "coco_train2017_proxy": (
        "coco_train2017_proxy_attribution.jsonl",
        "coco_train2017_proxy_inputs.jsonl",
        "coco_train2017_proxy_references.jsonl",
    ),
    "fleurs_de_en_alignment": ("scoring/inputs.jsonl", "scoring/references.jsonl"),
    "flores200_eng_latn_zho_hans_dev_64_self_check": (
        "inputs.jsonl",
        "references.jsonl",
    ),
    "hotpotqa_distractor": ("proxy_inputs.jsonl", "proxy_references.jsonl"),
    "ifeval_checker_coverage_25_self_check": ("inputs.jsonl", "references.jsonl"),
    "librispeech_clean_train_proxy_test_scoring": (
        "librispeech_test_clean.audio",
        "librispeech_train100_proxy.audio",
    ),
    "mmau_v05_15_25_test_mini_full": ("audio",),
    "msrvtt_test_1k_full_train_proxy_128": (
        "scoring_inputs.jsonl",
        "scoring_references.jsonl",
        "videos",
    ),
    "ocrbench_v1_full_1000": (
        "images",
        "ocrbench_inputs.jsonl",
        "ocrbench_references.jsonl",
    ),
    "olmocr_bench_official_full_1403": (
        "evaluator_only/fact_tests.jsonl",
        "inputs.jsonl",
    ),
    "pcam_knn_train10000_test5000": (
        "train_proxy_images.npy",
        "train_proxy_inputs.jsonl",
        "train_proxy_references.jsonl",
    ),
    "synthetic_document_ocr_8_self_check": ("inputs.jsonl", "references.jsonl"),
}


def _required_dataset_files(key: str) -> set[str]:
    """Use case file declarations plus preparation outputs needed for reuse."""
    files: set[str] = set()

    def collect(value):
        if isinstance(value, list):
            for child in value:
                collect(child)
        elif isinstance(value, dict):
            other_key = value.get("dataset_key")
            if other_key and other_key != key:
                return
            name = value.get("relative_path") or value.get("path")
            if isinstance(name, str) and not name.startswith("/"):
                parts = Path(name).parts
                # Frozen subsets are prepared by the subsequent panels stage.
                if not ("scoring_panel" in parts or parts[:2] == ("scoring", "panel")):
                    files.add(name)
            for field, child in value.items():
                if field not in {
                    "source",
                    "source_member",
                    "model_binding",
                    "panel_freeze",
                }:
                    collect(child)
            for name in (
                (value.get("files") or {}).values()
                if isinstance(value.get("files"), dict)
                else ()
            ):
                if isinstance(name, str):
                    files.add(str(Path(value.get("source_subdir", "")) / name))

    def visit(value):
        if isinstance(value, dict):
            if (
                value.get("dataset_key") == key
                or value.get("asset_subdir") == key
                or value.get("key") == key
            ):
                collect(value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for meta in CASES_ROOT.rglob("meta.json"):
        visit(json.loads(meta.read_text()))
    files.update(_PREPARATION_FILES.get(key, ()))
    # These two case contracts do not list their base preparation leaves.
    if key == "coco_val2017_instances":
        files.update({"coco_val2017_inputs.jsonl", "coco_val2017_references.jsonl"})
    elif key == "synthetic_ocr_6x4_self_check":
        files.update({"inputs.jsonl", "references.jsonl"})
    elif key == "proteingym_v1_3_stratified_12_complete_single_assays":
        from kacobench.evaluation.l3.protein_dms_runtime.data import (
            MANIFEST_RELATIVE_PATH,
            PROCESSED_MEMBERS,
        )

        files = {name for name, _ in PROCESSED_MEMBERS.values()}
        files.add(MANIFEST_RELATIVE_PATH)
    return files


def _dataset_path(dataset_root: Path, key: str) -> Path:
    return dataset_root / key


def _cifar100_knn_ready(path: Path) -> bool:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = (("train", 7_500), ("test", 1_000))
        for split, row_count in expected:
            inputs = path / f"cifar100_{split}_inputs.jsonl"
            references = path / f"cifar100_{split}_references.jsonl"
            input_rows = [json.loads(line) for line in inputs.read_text().splitlines()]
            reference_rows = [
                json.loads(line) for line in references.read_text().splitlines()
            ]
            if len(input_rows) != row_count or len(reference_rows) != row_count:
                return False
            for row in input_rows:
                digest = row.get("image_sha256")
                if (
                    type(digest) is not str
                    or not (path / "images" / digest[:2] / f"{digest}.png").is_file()
                ):
                    return False
        return (
            manifest.get("dataset_key") == "cifar100_knn"
            and manifest.get("reference_bank", {}).get("selected_rows") == 7_500
            and manifest.get("scoring", {}).get("selected_rows") == 1_000
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _msrvtt_ready(path: Path) -> bool:
    """Reject scoring-only caches that lack the public train proxy."""

    proxy_path = path / "proxy.jsonl"
    if not proxy_path.is_file():
        return False
    try:
        rows = [
            json.loads(line)
            for line in proxy_path.read_text(encoding="utf-8").splitlines()
        ]
        if len(rows) != 128:
            return False
        for row in rows[:3]:
            video = row.get("video")
            captions = row.get("captions")
            if (
                not isinstance(video, dict)
                or not isinstance(video.get("relative_path"), str)
                or not (path / video["relative_path"]).is_file()
                or not isinstance(captions, list)
                or len(captions) != 20
            ):
                return False
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _usable_dataset(path: Path, key: str) -> bool:
    if not path.is_dir():
        return False
    if key == "coco_t2i_clipscore":
        try:
            return all(
                sum(1 for _ in (path / name).open(encoding="utf-8")) == 256
                for name in (
                    "scoring_inputs.jsonl",
                    "evaluator_only/scoring_references.jsonl",
                )
            )
        except OSError:
            return False
    if key == "cifar100_knn":
        return _cifar100_knn_ready(path)
    if key == "msrvtt_test_1k_full_train_proxy_128":
        return _msrvtt_ready(path)
    files = _required_dataset_files(key)
    return bool(files) and all(
        (path / name).is_dir()
        and any((path / name).iterdir())
        or (path / name).is_file()
        and (path / name).stat().st_size > 0
        for name in files
    )


def _ifeval_scorer_ready(dataset_root: Path) -> bool:
    root = dataset_root / "_sources" / f"ifeval_{IFEVAL_REVISION}"
    return all((root / name).is_file() for name in IFEVAL_SOURCE_MEMBERS)


def _ifeval_tokenizer_ready(dataset_root: Path) -> bool:
    english = (
        dataset_root / "_runtime" / "nltk_data" / "tokenizers" / "punkt_tab" / "english"
    )
    return all(
        (english / name).is_file()
        for name in (
            "abbrev_types.txt",
            "collocations.tab",
            "ortho_context.tab",
            "sent_starters.txt",
        )
    )


def _download_ifeval_tokenizer(dataset_root: Path, source_root: Path | None) -> None:
    cache = source_root or dataset_root
    destination = cache / "_runtime" / "nltk_data"
    if not _ifeval_tokenizer_ready(cache):
        import nltk

        destination.mkdir(parents=True, exist_ok=True)
        if not nltk.download(
            "punkt_tab", download_dir=str(destination), quiet=True, raise_on_error=True
        ):
            raise RuntimeError("NLTK did not prepare punkt_tab")
    if source_root:
        english = destination / "tokenizers/punkt_tab/english"
        target = dataset_root / english.relative_to(cache)
        target.mkdir(parents=True, exist_ok=True)
        for member in english.iterdir():
            shutil.copyfile(member, target / member.name)


def _run_direct_builder(
    key: str, dataset_root: Path, source_root: Path | None, device: str = "cuda:0"
) -> None:
    target = _dataset_path(dataset_root, key)
    if (
        target.is_symlink()
        or target.is_file()
        or (target.is_dir() and any(target.iterdir()))
    ):
        raise FileExistsError(
            f"CONFLICT refusing to rebuild existing dataset: {target}"
        )
    commands = DIRECT_BUILDERS[key]
    state = (source_root or dataset_root) / ".kaco"
    manifest_dir = state / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    values = {
        "root": str(dataset_root),
        "target": str(_dataset_path(dataset_root, key)),
        "sources": str(source_root or dataset_root / "_sources"),
        "base": str(source_root or dataset_root),
        "manifest": str(manifest_dir / f"{key}.json"),
        "manifest_dir": str(manifest_dir),
        "device": device,
    }
    env = os.environ.copy()
    for raw in commands:
        if key == "coco_caption_panels" and raw[0].endswith("build_coco2017_assets.py"):
            # Caption preparation only needs the already processed image indices.
            if all(
                (dataset_root / leaf).is_file()
                for leaf in (
                    "coco_val2017_instances/coco_val2017_inputs.jsonl",
                    "coco_train2017_proxy/coco_train2017_proxy_inputs.jsonl",
                )
            ):
                continue
        if raw[0].endswith("build_coco2017_assets.py") and "--proxy-only" not in raw:
            for name in ("coco_val2017_instances", "coco_train2017_proxy"):
                existing = dataset_root / name
                if existing.is_symlink() or (
                    existing.is_dir() and any(existing.iterdir())
                ):
                    raise FileExistsError(
                        f"CONFLICT COCO builder would replace {existing}; preserved"
                    )
        command = [sys.executable, str(ROOT / raw[0])]
        command.extend(part.format(**values) for part in raw[1:])
        subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="directory for dataset preparation inputs",
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="use the local cache only"
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="device for model-generated datasets (MatterGen capture)",
    )
    args = parser.parse_args()

    recipes = collect_recipes()
    dataset_keys = collect_dataset_assets()
    quality_cases = [
        json.loads(path.read_text()) for path in sorted(CASES_ROOT.rglob("meta.json"))
    ]
    quality_cases = [meta for meta in quality_cases if fixture_for(meta)]
    if not recipes and not dataset_keys:
        print("no L3 dataset asset matched")
        return 1

    if not args.verify_only:
        DATASET_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    generic_ok = custom_ok = missing = failed = 0
    if any(key.startswith("ifeval_official_") for key in dataset_keys):
        if _ifeval_scorer_ready(DATASET_CACHE_DIR):
            print(f"  USE   IFEval checker@{IFEVAL_REVISION}")
        elif args.verify_only:
            print(f"  MISS  IFEval checker@{IFEVAL_REVISION}")
            missing += 1
        else:
            try:
                print(f"  BUILD IFEval checker@{IFEVAL_REVISION}")
                base = args.source_root or DATASET_CACHE_DIR
                from scripts.data_assets.build_ifeval import prepare_source

                prepare_source(base)
                for name in (*IFEVAL_SOURCE_MEMBERS, "LICENSE"):
                    install_asset(
                        base,
                        DATASET_CACHE_DIR,
                        Path("_sources") / f"ifeval_{IFEVAL_REVISION}" / name,
                    )
                print(f"  OK    IFEval checker@{IFEVAL_REVISION}")
            except Exception as exc:
                print(f"  FAIL  IFEval checker ({type(exc).__name__}: {exc})")
                failed += 1
        if _ifeval_tokenizer_ready(DATASET_CACHE_DIR):
            print("  USE   IFEval NLTK punkt_tab")
        elif args.verify_only:
            print("  MISS  IFEval NLTK punkt_tab")
            missing += 1
        else:
            try:
                print("  BUILD IFEval NLTK punkt_tab")
                _download_ifeval_tokenizer(DATASET_CACHE_DIR, args.source_root)
                print("  OK    IFEval NLTK punkt_tab")
            except Exception as exc:
                print(f"  FAIL  IFEval NLTK punkt_tab ({type(exc).__name__}: {exc})")
                failed += 1
    for _, info in sorted(recipes.items()):
        # Cache preparation accepts the declared HF recipe as a download recipe.
        # ``frozen_processed_cache`` is an evaluator-side offline policy, not a
        # reason for the user-facing asset command to refuse the same source.
        raw = {**info["recipe"], "fingerprint": None, "carrier": None}
        task = str(raw.get("task", "?"))
        cap = info["max_examples"]
        try:
            recipe = DatasetRecipe.from_mapping(raw)
            path = _cache_path(recipe, DATASET_CACHE_DIR)
            if path.is_symlink() and not path.exists():
                raise FileExistsError(f"CONFLICT broken dataset link: {path}")
            if args.verify_only and not path.exists():
                print(f"  MISS  {task}  ({path.name})")
                missing += 1
                continue
            if not args.verify_only and not path.exists():
                cached = cached_source_rows(recipe, cap)
                if cached is not None:
                    path.write_text(json.dumps(cached, ensure_ascii=False))
            rows = load_examples(
                recipe,
                max_examples=cap,
                cache_dir=DATASET_CACHE_DIR,
                allow_download=not args.verify_only,
            )
            # An existing train cache may contain only a short proxy prefix. Grow
            # just the two train recipes used by the public panels.
            public_count = next(
                (
                    int(fixture_for(meta)["max_examples"])
                    for meta in quality_cases
                    if fixture_for(meta)["kind"] == task
                ),
                None,
            )
            if recipe.split == "train" and public_count is not None:
                ready = len(rows) >= public_count
                if task == "sst2":
                    ready = all(
                        sum(row["label"] == label for row in rows) >= public_count // 2
                        for label in (0, 1)
                    )
                if not ready:
                    raise ValueError(
                        f"CONFLICT existing train cache lacks required public rows: {path}; preserved"
                    )
            print(f"  OK    {task}  ({len(rows)} rows cached)")
            generic_ok += 1
        except DatasetMissing as exc:
            print(f"  MISS  {task}  ({exc})")
            missing += 1
        except Exception as exc:
            print(f"  FAIL  {task}  ({type(exc).__name__}: {exc})")
            failed += 1

    for key in sorted(dataset_keys):
        build_root = (
            args.source_root
            if args.source_root and key in BASE_DATASETS
            else DATASET_CACHE_DIR
        )
        path = _dataset_path(build_root, key)
        try:
            if _usable_dataset(path, key):
                print(f"  USE   {key} -> {path}")
                custom_ok += 1
                continue
            if (
                path.is_symlink()
                or path.is_file()
                or (path.is_dir() and any(path.iterdir()))
            ):
                absent = [
                    name
                    for name in sorted(_required_dataset_files(key))
                    if not (path / name).exists()
                ]
                raise ValueError(
                    f"CONFLICT existing dataset incomplete or incompatible: {path}; missing={absent}; preserved"
                )
            if args.verify_only:
                print(f"  MISS  {key}  ({path})")
                missing += 1
                continue
            if key not in DIRECT_BUILDERS:
                print(
                    f"  MISS  {key}  ({path}; frozen asset has no direct "
                    "download builder)"
                )
                missing += 1
                continue
            print(f"  BUILD {key}")
            _run_direct_builder(key, build_root, args.source_root, args.device)
            if not _usable_dataset(path, key):
                raise FileNotFoundError(f"builder did not create {path}")
            print(f"  OK    {key}  -> {path}")
            custom_ok += 1
        except Exception as exc:
            print(f"  FAIL  {key}  ({type(exc).__name__}: {exc})")
            failed += 1

    total = generic_ok + custom_ok
    print(
        f"\n{total} ready ({generic_ok} generic, {custom_ok} custom), "
        f"{missing} missing, {failed} failed"
    )
    if failed or missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
