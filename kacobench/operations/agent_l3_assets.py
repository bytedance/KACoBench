# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Task-local L3 asset view for the solving agent (not official grading).

Only public model dependencies and declared proxy datasets enter this view; the label-bearing
dataset cache never does. ``prepare_l3_agent_assets`` builds the view's bindings; an agent
running as a separate OS user (official mode) gets the view as symlinks to the world-readable
public assets (``link_agent_view``). Shared weights are never copied or modified. The grader
keeps its original environment and asset paths.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
import tempfile
from typing import Any, Mapping

from kacobench import runtime_env


# Pinned source trees, by slot, below the source cache (the loaders' prepared layout).
_SOURCES = {
    "C2": "mattergen-v1.0.3",
    "E1": "prithvi-wxc-v1.0.0",
    "M1-1": "kaco-olmocr-f7cfe4c",
    "R1": "octo-v0.1.0",
    "V1": "DeepSeek-VL-681bffb4519856ad27cc17531aacde31ddf6f1a7",
    "V2": "yolox-0.1.1rc0",
    "V3": "internimage-31c962d",
    "VD1": "NVlabs-VILA-36f6adcd",
}


def prepare_l3_agent_assets(
    meta: Mapping[str, Any],
    *,
    repo: Path,
    workspace: Path,
    environ: Mapping[str, str] | None = None,
    install_root: Path | None = None,
) -> tuple[list[tuple[Path, Path]], dict[str, str]]:
    """Return read-only source/destination bindings and an agent-only env overlay.

    Run after handoff, before starting the agent. Missing dependencies stop here;
    never expose a whole dataset cache or repository as a fallback. ``install_root`` holds the
    auxiliary environments (kacobench.runtime_env); it defaults to ``repo``.
    """
    env = os.environ if environ is None else environ
    checkpoint = Path(env.get("KACO_CHECKPOINT_CACHE") or repo / "assets/checkpoints")
    sources = Path(env.get("KACO_SOURCE_CACHE") or repo / "assets/sources")
    datasets = Path(env.get("KACO_DATASET_CACHE") or repo / "assets/datasets")
    # Never reuse placeholders a previous agent could have replaced with links.
    root = Path(tempfile.mkdtemp(prefix="agent_assets_", dir=workspace.parent))
    cache, source_view, data_view = (
        root / name for name in ("checkpoints", "sources", "datasets")
    )
    for directory in (cache, source_view, data_view):
        directory.mkdir(parents=True, exist_ok=True)
    bindings: dict[Path, Path] = {}
    updates = {
        "KACO_CHECKPOINT_CACHE": str(cache),
        "KACO_SOURCE_CACHE": str(source_view),
        "KACO_DATASET_CACHE": str(data_view),
    }

    def first(paths: list[Path]) -> Path:
        for path in paths:
            if path.exists():
                return path
        raise FileNotFoundError(
            "L3 agent asset view needs a prepared asset: " + ", ".join(map(str, paths))
        )

    def files(source: Path, target: Path) -> None:
        # Bind regular files to a task-local skeleton. This flattens snapshot
        # symlinks (including old preflight locations) without mounting blob stores.
        source = source.resolve(strict=True)
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=True)
            bindings[target] = source
            return
        seen: set[Path] = set()
        for current, dirs, names in os.walk(source, followlinks=True):
            current = Path(current)
            real = current.resolve()
            if real in seen:
                raise ValueError(f"cyclic/aliased asset directory: {current}")
            seen.add(real)
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__"}]
            destination = target / current.relative_to(source)
            destination.mkdir(parents=True, exist_ok=True)
            for name in names:
                files(current / name, destination / name)

    def asset(relative: str, *fallbacks: Path) -> None:
        path = first([checkpoint / relative, *fallbacks])
        files(path, cache / relative)

    slot = str(meta.get("slot", ""))
    recipe = meta.get("model_recipe") or {}

    def snapshot(model: str, revision: str, *, octo_tokenizer=False) -> None:
        leaf = model.replace("/", "--")
        host_cache = checkpoint / "hf/hub" if octo_tokenizer else checkpoint
        target_cache = cache / "hf/hub" if octo_tokenizer else cache
        source = first(
            [
                host_cache / f"models--{leaf}" / "snapshots" / revision,
                host_cache / leaf / revision,
            ]
        )
        target = target_cache / f"models--{leaf}" / "snapshots" / revision
        files(source, target)
        if octo_tokenizer:
            # Upstream Octo asks for unversioned t5-base. The existing cache
            # preparation pins its main ref to this same declared revision.
            ref = target_cache / f"models--{leaf}" / "refs/main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(revision)

    recipes: dict[tuple[str, str], None] = {}

    def collect(value: Any) -> None:
        if isinstance(value, Mapping):
            model, revision = value.get("model"), value.get("revision")
            if (
                isinstance(model, str)
                and isinstance(revision, str)
                and ":" not in model
                and "/" in model
            ):
                recipes.setdefault((model, revision))
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(meta)
    for model, revision in recipes:
        snapshot(model, revision)
    if recipe.get("tokenizer"):
        tokenizer, sep, revision = recipe["tokenizer"].partition("@")
        revision = (
            revision if sep else recipe.get("tokenizer_revision", recipe["revision"])
        )
        snapshot(tokenizer, revision, octo_tokenizer=slot == "R1")

    # Non-Hub artifacts use the same cache-relative layouts as the loaders.
    if slot == "B2":
        from kacobench.evaluation.l3.protein_dms_runtime import checkpoint as esm

        asset(
            esm.CHECKPOINT_RELATIVE_PATH,
            checkpoint / esm.CHECKPOINT_MEMBER,
        )
    elif slot == "C1":
        from kacobench.evaluation.l3.graphormer_runtime import checkpoint as graph

        asset(graph.CHECKPOINT_RELATIVE_PATH)
    elif slot == "C2":
        asset("mattergen-base/checkpoints/mattergen_base")
    elif slot == "V2":
        asset(f"Megvii-BaseDetection--YOLOX/{recipe['revision']}/yolox_x.pth")
    elif slot == "V3":
        revision = recipe["revision"].split("weights=", 1)[1]
        asset(
            f"OpenGVLab--InternImage/{revision}/upernet_internimage_t_512_160k_ade20k.pth"
        )

    if slot in _SOURCES:
        name = _SOURCES[slot]
        source = first([sources / name])
        target = source_view / name
        target.mkdir(parents=True, exist_ok=True)
        bindings[target] = source.resolve()

    # Most public fixtures are already copied by handoff. The remaining
    # proxy_recipe path (e.g. ARC train) needs just its exact processed cache file.
    if (
        not (workspace / "public_quality/panel.json").is_file()
        and not (workspace / "frozen_text_selfcheck").is_dir()
    ):
        from kacobench.inputs.l3.datasets import DatasetRecipe, _cache_path

        for item in (meta.get("proxy_recipe") or {}).get("dataset_recipe", []):
            dr = DatasetRecipe.from_mapping(item)
            source = _cache_path(dr, datasets)
            # Only this declared public proxy enters the view. The shared
            # dataset cache may intentionally be inaccessible to agent UIDs.
            target = _cache_path(dr, data_view)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            bindings[target] = target

    # Preserve auxiliary venv
    # launchers (do not resolve bin/python into the system Python).
    if slot == "R1":
        key = "KACO_OCTO_PYTHON"
        python = Path(
            os.path.abspath(
                env.get(key)
                or runtime_env.tool_path("octo_python", install_root or repo)
            )
        )
        runtime = python.parent.parent
        if not (runtime / "pyvenv.cfg").is_file() or not python.is_file():
            raise FileNotFoundError(f"L3 auxiliary runtime is missing: {python}")
        bindings[runtime] = runtime.resolve()
        bindings[python.resolve()] = python.resolve()
        updates[key] = str(python)
    return [(source, target) for target, source in bindings.items()], updates


def link_agent_view(bindings: list[tuple[Path, Path]], view_root: Path) -> None:
    """Realise ``prepare_l3_agent_assets`` bindings below ``view_root`` as symlinks.

    Used when the agent runs as a separate OS user. Each placeholder
    file or directory in the view is replaced by a symlink to its public source. Bindings outside
    the view (auxiliary runtimes, already readable in place) and self-bindings (proxy dataset files
    copied into the view) are left untouched.
    """
    root = Path(view_root).absolute()
    for source, target in bindings:
        target = Path(target)
        if Path(source) == target or not target.absolute().is_relative_to(root):
            continue
        if target.is_dir() and not target.is_symlink():
            target.rmdir()
        elif target.exists() or target.is_symlink():
            target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source)
