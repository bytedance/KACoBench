#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare model assets declared by the active L3 cases.

This command is cache preparation, not checkpoint admission. It discovers the
current ``cases/l3/**/meta.json`` tree, downloads ordinary Hugging Face repos at
their declared revisions, prepares the pinned InternImage runtime source, and
leaves compatibility checking to the real case loader/forward. Special single-file checkpoints use the same pinned identities as the case loaders.
Existing fixed-version files are checked directly before reuse; local download receipts are optional.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CASES_ROOT = ROOT / "cases" / "l3"
HF_REPO_ID = re.compile(r"^[^/:\s]+/[^/:\s]+$")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench import asset_paths  # noqa: E402
from kacobench.evaluation.checkpoint import CHECKPOINT_CACHE_DIR  # noqa: E402
from scripts.assets.asset_utils import TOKENIZER_FILES, checkout, snapshot  # noqa: E402
from scripts.assets.build_source_cache import SOURCES  # noqa: E402
from scripts.assets.download_progress import (  # noqa: E402
    emit,
    enable as enable_progress_events,
    model_progress,
    progress_class,
)


OCTO_MODEL = "rail-berkeley/octo-base"
OCTO_TOKENIZER = "t5-base"
INTERNIMAGE_MODEL_PREFIX = "OpenGVLab/InternImage:"
INTERNIMAGE_SOURCE_NAME = "internimage-31c962d"
INTERNIMAGE_DCNV3_CUDA = Path("segmentation/ops_dcnv3/src/cuda/dcnv3_cuda.cu")
INTERNIMAGE_DCNV3_OPS = Path("segmentation/ops_dcnv3")
INTERNIMAGE_COMPAT_PATCH = (
    ROOT / "scripts" / "assets" / "patches" / "internimage_dcnv3_torch29.patch"
)


def _source_cache_dir() -> Path:
    return asset_paths.source_cache(repo_root=ROOT)


def _dcnv3_imports(ops_root: Path) -> bool:
    if not any(ops_root.glob("DCNv3*.so")):
        return False
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, torch; sys.path.insert(0, sys.argv[1]); import DCNv3",
            str(ops_root),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return probe.returncode == 0


def _prepare_internimage_source(*, verify_only: bool) -> Path:
    """Turn the pinned official source into the one canonical runtime tree."""

    root = _source_cache_dir() / INTERNIMAGE_SOURCE_NAME
    repo, revision = SOURCES[INTERNIMAGE_SOURCE_NAME]
    checkout(f"https://github.com/{repo}.git", revision, root, verify_only=verify_only)

    cuda_source = root / INTERNIMAGE_DCNV3_CUDA
    if not cuda_source.is_file():
        raise FileNotFoundError(f"InternImage DCNv3 source is missing: {cuda_source}")
    text = cuda_source.read_text(encoding="utf-8")
    old_count = text.count("input.type()")
    new_count = text.count("input.scalar_type()")
    if new_count >= 2:
        pass
    elif old_count >= 2:
        if verify_only:
            raise RuntimeError(
                "InternImage DCNv3 source still needs the bundled PyTorch compatibility patch"
            )
        subprocess.run(
            ["git", "apply", str(INTERNIMAGE_COMPAT_PATCH)],
            cwd=root,
            check=True,
        )
        print(f"  PATCH InternImage DCNv3 for current PyTorch  -> {cuda_source}")
    else:
        raise RuntimeError(
            "InternImage DCNv3 source does not match the supported official layout"
        )

    ops_root = root / INTERNIMAGE_DCNV3_OPS
    if not _dcnv3_imports(ops_root):
        if verify_only:
            raise RuntimeError(
                f"a loadable InternImage DCNv3 extension is missing below {ops_root}"
            )
        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace", "--force"],
            cwd=ops_root,
            env=env,
            check=True,
        )
        print(f"  BUILD InternImage DCNv3 extension  -> {ops_root}")
    else:
        print(f"  USE   InternImage runtime source  -> {root}")
    return root


def _split_hf_reference(value: str, fallback_revision: str = "main") -> tuple[str, str]:
    """Split the case-tree ``repo@revision`` spelling used by auxiliary models."""

    model, separator, revision = value.rpartition("@")
    if separator and model and revision:
        return model, revision
    return value, fallback_revision


def _prepare_octo_hf_cache(
    *,
    tokenizer_spec: str,
    verify_only: bool,
) -> Path:
    """Prepare Octo's declared T5 dependency in its normal HF_HOME layout."""

    model, revision = _split_hf_reference(tokenizer_spec)
    if model != OCTO_TOKENIZER:
        raise ValueError(
            f"Octo declares an unsupported tokenizer dependency: {tokenizer_spec}"
        )
    checkpoint_root = CHECKPOINT_CACHE_DIR.resolve()
    hf_home = checkpoint_root / "hf"
    hub = hf_home / "hub"
    repo_cache = hub / f"models--{model.replace('/', '--')}"
    from scripts.assets.asset_utils import snapshot as prepare_snapshot

    downloaded = prepare_snapshot(
        model, revision, hub, patterns=TOKENIZER_FILES, verify_only=verify_only
    )
    # Octo's upstream config asks Transformers for plain ``t5-base`` without a
    # revision. Bind that default lookup to the revision declared by the case.
    refs = repo_cache / "refs"
    main = refs / "main"
    if main.exists() and main.read_text().strip() != revision:
        raise ValueError(f"CONFLICT tokenizer ref points to another revision: {main}")
    if not main.exists():
        if verify_only:
            raise FileNotFoundError(f"tokenizer main ref missing: {main}")
        refs.mkdir(parents=True, exist_ok=True)
        main.write_text(revision + "\n", encoding="utf-8")
    return downloaded


# Repository files that no case loads: weights in other frameworks (Flax, TensorFlow, Rust),
# duplicate formats or precisions of the weights a case does load, and sample media. A full
# snapshot of these repositories is about three times the size of what the cases use.
SNAPSHOT_EXCLUDE: dict[str, tuple[str, ...]] = {
    "CompVis/stable-diffusion-v1-4": (
        "unet/*.bin",
        "vae/*.bin",
        "*non_ema*",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ),
    "EleutherAI/gpt-neo-2.7B": (
        "flax_model.msgpack",
        "pytorch_model.bin",
        "rust_model.ot",
    ),
    "LGAI-EXAONE/EXAONE-Path-2.0": ("samples/*",),
    "facebook/dinov2-giant": ("pytorch_model.bin",),
    "facebook/opt-125m": ("flax_model.msgpack", "tf_model.h5"),
    "facebook/seamless-m4t-v2-large": ("*.pt", "*.svg"),
    "microsoft/kosmos-2-patch14-224": (
        "pytorch_model.bin",
        "snowman.jpg",
        "snowman.png",
        "two_dogs.jpg",
    ),
    "mistralai/Mistral-7B-v0.1": ("pytorch_model*",),
    "mistralai/Voxtral-Mini-3B-2507": ("consolidated.safetensors",),
    "openai/clip-vit-large-patch14": ("pytorch_model.bin", "tf_model.h5"),
    "openai/whisper-large-v3": ("flax_model.msgpack", "*fp32*", "pytorch_model.bin"),
    "state-spaces/mamba-2.8b": ("pytorch_model.bin",),
}


def collect_checkpoints() -> dict[str, dict[str, Any]]:
    checkpoints: dict[str, dict[str, Any]] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            model = value.get("model")
            revision = value.get("revision")
            if (
                isinstance(model, str)
                and model
                and isinstance(revision, str)
                and revision
            ):
                key = f"{model}@{revision}"
                checkpoints.setdefault(
                    key,
                    {
                        "model": model,
                        "revision": revision,
                        "tokenizer": value.get("tokenizer"),
                        "tokenizer_revision": value.get("tokenizer_revision"),
                    },
                )
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for meta_path in sorted(CASES_ROOT.rglob("meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        visit(meta)
    return checkpoints


def _existing_checkpoint(target: Path, members: set[str]) -> bool:
    """Reuse required files at the standard runtime path without replacing them."""
    from scripts.assets.asset_utils import check_file

    if target.exists() or target.is_symlink():
        for name in members:
            check_file(target / name)
        print(f"  USE   {target}")
        return True
    return False


def _special_checkpoint(model: str, revision: str, *, verify_only: bool) -> Path:
    from scripts.assets.asset_utils import download, snapshot

    cache = CHECKPOINT_CACHE_DIR
    if model == "esm1v_t33_650M_UR90S_1":
        from kacobench.evaluation.l3.protein_dms_runtime import checkpoint as spec

        return download(
            spec.CHECKPOINT_SOURCE_URL,
            cache / spec.CHECKPOINT_RELATIVE_PATH,
            verify_only=verify_only,
        )
    if model.startswith("microsoft/Graphormer:"):
        from kacobench.evaluation.l3.graphormer_runtime import checkpoint as spec

        target = cache / spec.CHECKPOINT_RELATIVE_PATH
        try:
            return download(
                spec.OFFICIAL_URL,
                target,
                verify_only=verify_only,
            )
        except (OSError, ValueError):
            if verify_only:
                raise
            return download(
                spec.MIRROR_CONTENT_URL,
                target,
            )
    if model.startswith("Megvii-BaseDetection/YOLOX:"):
        return download(
            "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_x.pth",
            cache / "Megvii-BaseDetection--YOLOX" / revision / "yolox_x.pth",
            verify_only=verify_only,
        )
    if model.startswith(INTERNIMAGE_MODEL_PREFIX):
        weights_revision = "e605869a3b119d8a815830455c47b16f64387cd3"
        name = "upernet_internimage_t_512_160k_ade20k.pth"
        target = cache / "OpenGVLab--InternImage" / weights_revision
        if _existing_checkpoint(target, {name}):
            return target / name
        path = snapshot(
            "OpenGVLab/InternImage",
            weights_revision,
            cache,
            patterns=[name],
            verify_only=verify_only,
        )
        from scripts.assets.asset_utils import link_directory

        target = cache / "OpenGVLab--InternImage" / weights_revision
        if verify_only and target.resolve() != path.resolve():
            raise FileNotFoundError(f"LINK NEEDED {target} -> {path}")
        if not verify_only:
            link_directory(path, target)
        return path / name
    if model.startswith("microsoft/mattergen:"):
        target = cache / "mattergen-base"
        members = {
            "checkpoints/mattergen_base/config.yaml",
            "checkpoints/mattergen_base/checkpoints/last.ckpt",
        }
        if _existing_checkpoint(target, members):
            return target / "checkpoints/mattergen_base"
        path = snapshot(
            "microsoft/mattergen",
            revision,
            cache,
            patterns=[
                "checkpoints/mattergen_base/config.yaml",
                "checkpoints/mattergen_base/checkpoints/last.ckpt",
            ],
            verify_only=verify_only,
        )
        from scripts.assets.asset_utils import link_directory

        target = cache / "mattergen-base"
        if verify_only and target.resolve() != path.resolve():
            raise FileNotFoundError(f"LINK NEEDED {target} -> {path}")
        if not verify_only:
            link_directory(path, target)
        return path / "checkpoints/mattergen_base"
    raise ValueError(f"no checkpoint download recipe for {model}@{revision}")


def _prepare_checkpoint(recipe: dict[str, Any], *, verify_only: bool) -> Path:
    with model_progress(f"{recipe['model']}@{recipe['revision']}"):
        return _fetch_checkpoint(recipe, verify_only=verify_only)


def _fetch_checkpoint(recipe: dict[str, Any], *, verify_only: bool) -> Path:
    model, revision = str(recipe["model"]), str(recipe["revision"])
    if not HF_REPO_ID.fullmatch(model):
        return _special_checkpoint(model, revision, verify_only=verify_only)
    path = snapshot(
        model,
        revision,
        CHECKPOINT_CACHE_DIR,
        exclude=SNAPSHOT_EXCLUDE.get(model),
        verify_only=verify_only,
    )
    # Complete older EXAONE snapshots that omitted the separate chat template.
    if (
        model == "LGAI-EXAONE/EXAONE-4.0-1.2B"
        and not (path / "chat_template.jinja").is_file()
    ):
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=model,
            revision=revision,
            filename="chat_template.jinja",
            cache_dir=str(CHECKPOINT_CACHE_DIR),
            local_files_only=verify_only,
            tqdm_class=progress_class("chat_template.jinja"),
        )
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-jobs",
        type=int,
        choices=range(1, 6),
        default=3,
        help="maximum concurrent model downloads (default: 3)",
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="use the local cache only"
    )
    parser.add_argument(
        "--progress-events",
        action="store_true",
        help="emit progress events for the prepare_assets display",
    )
    args = parser.parse_args()
    if args.progress_events:
        enable_progress_events()

    checkpoints = collect_checkpoints()
    if not checkpoints:
        print("no L3 checkpoint recipe matched")
        return 1

    prepare_internimage = any(
        str(recipe["model"]).startswith(INTERNIMAGE_MODEL_PREFIX)
        for recipe in checkpoints.values()
    )

    try:
        import huggingface_hub  # noqa: F401
    except Exception as exc:
        print(f"huggingface_hub is unavailable: {exc}")
        return 1

    if not args.verify_only:
        CHECKPOINT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ok = failed = 0
    selected_octo_tokenizer: str | None = None
    ready = {}
    jobs = 1 if args.verify_only else args.download_jobs
    print(
        f"Preparing {len(checkpoints)} models with up to {jobs} concurrent tasks",
        flush=True,
    )
    emit("begin", total=len(checkpoints))
    # collect_checkpoints deduplicates model/revision pairs. Each worker owns its
    # model's cache; shared tokenizer dependencies are prepared after workers finish.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {
            pool.submit(_prepare_checkpoint, recipe, verify_only=args.verify_only): key
            for key, recipe in sorted(checkpoints.items())
        }
        for future in as_completed(pending):
            key = pending[future]
            try:
                path = future.result()
                ready[key] = checkpoints[key]
                print(f"  OK    {key}  -> {path}", flush=True)
                ok += 1
            except Exception as exc:
                print(f"  FAIL  {key}  ({type(exc).__name__}: {exc})", flush=True)
                failed += 1

    for key, recipe in sorted(ready.items()):
        model = str(recipe["model"])
        if not HF_REPO_ID.fullmatch(model):
            continue
        try:
            tokenizer = recipe.get("tokenizer")
            if isinstance(tokenizer, str) and HF_REPO_ID.fullmatch(tokenizer):
                tokenizer_revision = str(recipe.get("tokenizer_revision") or "main")
                tokenizer_path = snapshot(
                    tokenizer,
                    tokenizer_revision,
                    CHECKPOINT_CACHE_DIR,
                    patterns=(
                        [
                            "tokenizer.json",
                            "tokenizer_config.json",
                            "special_tokens_map.json",
                        ]
                        if tokenizer == "EleutherAI/gpt-neox-20b"
                        else TOKENIZER_FILES
                    ),
                    verify_only=args.verify_only,
                )
                print(
                    f"  USE   dependency {tokenizer}@{tokenizer_revision}"
                    f"  -> {tokenizer_path}"
                )
            if model == OCTO_MODEL and isinstance(recipe.get("tokenizer"), str):
                selected_octo_tokenizer = str(recipe["tokenizer"])
        except Exception as exc:
            print(f"  FAIL  {key} dependency ({type(exc).__name__}: {exc})")
            failed += 1

    if selected_octo_tokenizer is not None:
        try:
            path = _prepare_octo_hf_cache(
                tokenizer_spec=selected_octo_tokenizer,
                verify_only=args.verify_only,
            )
            print(f"  OK    Octo dependency {selected_octo_tokenizer}  -> {path}")
        except Exception as exc:
            print(
                f"  FAIL  Octo dependency {selected_octo_tokenizer}  "
                f"({type(exc).__name__}: {exc})"
            )
            failed += 1

    if prepare_internimage:
        try:
            _prepare_internimage_source(verify_only=args.verify_only)
            ok += 1
        except Exception as exc:
            print(f"  FAIL  InternImage runtime source  ({type(exc).__name__}: {exc})")
            failed += 1

    print(f"\n{ok} ready, {failed} failed")
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
