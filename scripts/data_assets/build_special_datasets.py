#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Complete the source-download and model-generated L3 dataset preparation chains."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.assets.asset_utils import ROOT, check_file, install_asset

sys.path.insert(0, str(ROOT))
from kacobench import asset_paths, runtime_env  # noqa: E402


def run(script, *args, python=None, env=None):
    subprocess.run(
        [str(python or sys.executable), str(ROOT / script), *map(str, args)],
        cwd=ROOT,
        env=env,
        check=True,
    )


def hf_files(repo, revision, names, target, *, repo_type="model"):
    from huggingface_hub import hf_hub_download

    for name in names:
        path = target / name
        if path.exists() or path.is_symlink():
            check_file(path)
            continue
        hf_hub_download(
            repo_id=repo,
            revision=revision,
            repo_type=repo_type,
            filename=name,
            local_dir=str(target),
        )


def prithvi(raw, target, manifest, sources):
    from kacobench.data_assets import prithvi_wxc_rollout as spec

    raw = raw / f"prithvi_wxc_{spec.REVISION}"
    members = spec.required_source_paths()
    missing = [name for name in members if not (raw / name).is_file()]
    if missing:
        hf_files(spec.REPOSITORY, spec.REVISION, missing, raw)
    runtime_root = target.parent / "_sources" / raw.name
    if raw != runtime_root:
        for name in members:
            install_asset(raw, runtime_root, Path(name))
    run(
        "scripts/data_assets/build_prithvi_wxc_rollout.py",
        "--source-root",
        raw,
        "--output-root",
        target,
        "--manifest-output",
        manifest,
    )


def olmocr(raw, target, manifest, sources):
    from kacobench.data_assets import olmocr_bench as spec

    raw = raw / f"olmocr_bench_{spec.REVISION}"
    facts = [f"{spec.FILE_PREFIX}{category}.jsonl" for category in spec.CATEGORIES]
    hf_files(spec.REPOSITORY, spec.REVISION, facts, raw, repo_type="dataset")
    by_pdf, _ = spec._read_facts(raw)
    pdfs = [f"{spec.FILE_PREFIX}pdfs/{name}" for name in sorted(by_pdf)]
    hf_files(spec.REPOSITORY, spec.REVISION, pdfs, raw, repo_type="dataset")
    run(
        "scripts/data_assets/build_olmocr_bench.py",
        "--source-root",
        raw,
        "--output-root",
        target,
        "--manifest-output",
        manifest,
    )


def mattergen(raw, target, manifest, sources, device="cuda:0"):
    checkpoints = asset_paths.checkpoint_cache(repo_root=ROOT)
    checkpoint = checkpoints / "mattergen-base/checkpoints/mattergen_base"
    source = sources / "mattergen-v1.0.3"
    capture = raw / "mattergen/formal_capture.npz"
    run(
        "scripts/data_assets/capture_mattergen.py",
        "--checkpoint-dir",
        checkpoint,
        "--source-root",
        source,
        "--output",
        capture,
        "--device",
        device,
    )
    run(
        "scripts/data_assets/build_mattergen_panel.py",
        "--capture",
        capture,
        "--output-root",
        target,
        "--manifest-output",
        manifest,
    )
    run(
        "scripts/data_assets/build_mattergen_self_check.py",
        "--checkpoint-dir",
        checkpoint,
        "--source-root",
        source,
        "--output-root",
        target,
        "--manifest",
        manifest,
        "--evidence",
        target / "authoring.json",
        "--device",
        device,
    )
    panel_manifest = json.loads(manifest.read_text())
    panel_manifest["source"]["fresh_authoring_capture_path"] = os.path.relpath(
        capture, target
    )
    (target / "manifest.json").write_text(
        json.dumps(panel_manifest, indent=2, sort_keys=True) + "\n"
    )


def octo(raw, target, manifest, sources):
    python = Path(
        os.environ.get("KACO_OCTO_PYTHON", runtime_env.tool_path("octo_python", ROOT))
    )
    if not python.is_file():
        raise FileNotFoundError(
            f"Octo environment missing: {python}; run make setup-octo"
        )
    checkpoints = asset_paths.checkpoint_cache(repo_root=ROOT)
    checkpoint = (
        checkpoints
        / "models--rail-berkeley--octo-base/snapshots/39d6c88fdbbcf6f841481a7d732f68c612d04609"
    )
    source = sources / "octo-v0.1.0"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        map(str, [ROOT, source, sources / "dlimp-d08da385"])
    )
    env["HF_HOME"] = str(checkpoints / "hf")
    env["HF_HUB_CACHE"] = env["HUGGINGFACE_HUB_CACHE"] = str(checkpoints / "hf/hub")
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    run(
        "scripts/data_assets/build_octo_inputs.py",
        "--octo-source",
        source,
        "--octo-archive",
        sources / "archives/octo-37951e4.tar.gz",
        "--checkpoint-dir",
        checkpoint,
        "--tokenizer-dir",
        checkpoints
        / "hf/hub/models--t5-base/snapshots/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
        "--output-dir",
        target,
        python=python,
        env=env,
    )
    run(
        "scripts/data_assets/build_octo_references.py",
        "--checkpoint-dir",
        checkpoint,
        "--source-root",
        source,
        "--output-root",
        target,
        python=python,
        env=env,
    )
    shutil.copyfile(target / "references.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="device for model-generated datasets (MatterGen capture)",
    )
    args = parser.parse_args()
    sources = asset_paths.source_cache(repo_root=ROOT)
    if args.key.startswith("beir_"):
        python = Path(
            os.environ.get(
                "KACO_BM25_PYTHON", runtime_env.tool_path("bm25_python", ROOT)
            )
        )
        if not python.is_file():
            raise FileNotFoundError(
                f"BGE preparation environment missing: {python}; run make setup-bm25"
            )
        from build_trec_covid import build

        build(args.source_root / "trec_covid", args.output_root, python)
    elif args.key.startswith("ogb_"):
        from build_pcqm4mv2_panel import build

        build(args.source_root / "pcqm4mv2", args.output_root)
    else:
        builder = {
            "prithvi": prithvi,
            "olmocr": olmocr,
            "mattergen": mattergen,
            "octo": octo,
        }[args.key.split("_")[0]]
        if builder is mattergen:
            builder(
                args.source_root,
                args.output_root,
                args.manifest_output,
                sources,
                args.device,
            )
        else:
            builder(args.source_root, args.output_root, args.manifest_output, sources)
    print(f"READY {args.key}: {args.output_root}")


if __name__ == "__main__":
    main()
