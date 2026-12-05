# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""File operations shared by the public asset preparation commands."""

from __future__ import annotations

import filecmp
import shutil
import fnmatch
import json
import os
import re
from pathlib import Path
import subprocess
import urllib.request
from contextlib import nullcontext

from scripts.assets.download_progress import progress_class

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_FILES = [
    "config.json",
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.*",
    "merges.txt",
    "*.model",
    "chat_template*",
]


def check_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty file: {path}")


def install_asset(source_root: Path, destination_root: Path, relative: Path) -> None:
    """Copy a prepared file without overwriting an existing asset."""
    source = source_root / relative
    dest = destination_root / relative
    if dest.exists():
        if source.samefile(dest) or filecmp.cmp(source, dest, shallow=False):
            return
        raise FileExistsError(f"CONFLICT existing asset differs: {dest}; preserved")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    partial.replace(path)


def download(
    url: str,
    path: Path,
    *,
    verify_only: bool = False,
) -> Path:
    if path.exists() or path.is_symlink():
        check_file(path)
        return path
    if verify_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    # An interrupted transfer never becomes a usable checkpoint or source file.
    request = urllib.request.Request(url, headers={"User-Agent": "KACoBench-assets"})
    with urllib.request.urlopen(request, timeout=120) as src, partial.open("wb") as dst:
        if src.status != 200:
            raise ValueError(f"incomplete download response ({src.status}): {url}")
        declared = src.headers.get("Content-Length")
        observed = 0
        progress = progress_class(path.name)
        with (
            progress(total=int(declared) if declared else None)
            if progress
            else nullcontext()
        ) as bar:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(block)
                observed += len(block)
                if bar is not None:
                    bar.update(len(block))
        if declared is not None and observed != int(declared):
            raise ValueError(
                f"incomplete download: {path} ({observed}/{declared} bytes)"
            )
    check_file(partial)
    partial.replace(path)
    return path


def _snapshot_ready(path: Path, patterns=None) -> bool:
    """Recognize usable pinned files, including every shard named by an index."""
    if not path.is_dir():
        return False
    files = [
        p
        for p in path.rglob("*")
        if not any(part.startswith(".") for part in p.relative_to(path).parts)
        and (p.is_file() or p.is_symlink())
    ]
    selected = [
        p
        for p in files
        if not patterns
        or any(
            fnmatch.fnmatch(p.relative_to(path).as_posix(), pattern)
            for pattern in patterns
        )
    ]
    checked = set()
    for file in selected:
        if (
            patterns
            or file.suffix
            in {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack"}
            or file.name
            in {"config.json", "config.yaml", "model_index.json", "checkpoint"}
            or file.name.endswith(".index.json")
        ):
            check_file(file)
            checked.add(file)
    if patterns == TOKENIZER_FILES:
        return (path / "config.json").is_file() and any(
            (path / name).is_file()
            for name in (
                "tokenizer.json",
                "vocab.txt",
                "vocab.json",
                "spiece.model",
                "tokenizer.model",
            )
        )
    if patterns:
        return all(
            any(
                fnmatch.fnmatch(p.relative_to(path).as_posix(), pattern)
                for p in selected
            )
            for pattern in patterns
        )
    # An interrupted first run may have shards but not yet their index.
    groups = set()
    required = set()
    for file in selected:
        match = re.fullmatch(r"(.+)-(\d+)-of-(\d+)(\.(?:safetensors|bin))", file.name)
        if match:
            prefix, number, total, suffix = match.groups()
            group = (file.parent, prefix, len(number), total, suffix)
            if group in groups:
                continue
            groups.add(group)
            index = file.parent / f"{prefix}{suffix}.index.json"
            # Some HF shards already include the weight extension before their number.
            if not index.is_file() and not (
                prefix.endswith(suffix)
                and (file.parent / f"{prefix}.index.json").is_file()
            ):
                return False
            for shard_number in range(1, int(total) + 1):
                shard = (
                    file.parent
                    / f"{prefix}-{shard_number:0{len(number)}d}-of-{total}{suffix}"
                )
                required.add(shard)
    for index in (p for p in selected if p.name.endswith(".index.json")):
        record = json.loads(index.read_text())
        if "weight_map" in record:
            for name in set(record["weight_map"].values()):
                required.add(index.parent / name)
    for shard in required - checked:
        if not shard.exists() and not shard.is_symlink():
            return False
        check_file(shard)
    model_index = path / "model_index.json"
    if model_index.is_file():
        for name, value in json.loads(model_index.read_text()).items():
            if isinstance(value, list) and value and value[0] is not None:
                component = path / name
                if not component.is_dir() or not any(component.iterdir()):
                    return False
    config = any(
        (path / name).is_file()
        for name in ("config.json", "config.yaml", "model_index.json")
    )
    weights = any(
        p.suffix in {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack"}
        or p.name == "checkpoint"
        for p in selected
    )
    return config and weights


def snapshot(
    repo: str,
    revision: str,
    cache: Path,
    *,
    patterns=None,
    exclude=None,
    repo_type="model",
    verify_only=False,
) -> Path:
    """Reuse the requested local revision; fetch only missing files, never repair in place.

    ``patterns`` keeps only matching repository files; ``exclude`` then drops matching ones.
    """
    repo_cache = cache / f"{repo_type}s--{repo.replace('/', '--')}"
    resolved = revision
    ref = repo_cache / "refs" / revision
    if not re.fullmatch(r"[0-9a-f]{40}", revision) and ref.is_file():
        resolved = ref.read_text().strip()
    path = repo_cache / "snapshots" / resolved
    if _snapshot_ready(path, patterns):
        print(f"  USE   {repo}@{revision} -> {path}")
        return path
    if verify_only:
        raise FileNotFoundError(
            f"missing required snapshot files: {repo}@{revision} at {path}"
        )

    from huggingface_hub import HfApi, hf_hub_download

    names = HfApi().list_repo_files(repo, revision=revision, repo_type=repo_type)
    if patterns:
        names = [
            name for name in names if any(fnmatch.fnmatch(name, p) for p in patterns)
        ]
    if exclude:
        names = [
            name for name in names if not any(fnmatch.fnmatch(name, p) for p in exclude)
        ]
    # Precheck all present files before making any network download. A corrupt or
    # broken existing entry is a conflict, not permission to replace user data.
    for name in names:
        file = path / name
        if (file.exists() or file.is_symlink()) and not file.is_file():
            raise FileExistsError(f"CONFLICT invalid snapshot entry: {file}; preserved")
    for name in names:
        if (path / name).is_file():
            continue
        print(f"  DOWNLOAD {repo}@{revision}/{name}")
        downloaded = Path(
            hf_hub_download(
                repo_id=repo,
                filename=name,
                revision=revision,
                repo_type=repo_type,
                cache_dir=str(cache),
                tqdm_class=progress_class(name),
            )
        )
        # A named revision is resolved to its immutable snapshot by the Hub.
        path = downloaded
        for _ in Path(name).parts:
            path = path.parent
    if not _snapshot_ready(path, patterns):
        raise FileNotFoundError(
            f"snapshot still lacks required files: {repo}@{revision}"
        )
    return path


def link_directory(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve():
            raise FileExistsError(
                f"{target} already exists; expected {source}. Move it aside explicitly."
            )
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(os.path.relpath(source, target.parent), target_is_directory=True)


def checkout(url: str, revision: str, target: Path, *, verify_only=False) -> None:
    existing = target.exists() or target.is_symlink()
    if not target.exists():
        if verify_only:
            raise FileNotFoundError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(target)], check=True)
        subprocess.run(
            ["git", "-C", str(target), "remote", "add", "origin", url], check=True
        )
    head = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    if head.returncode:
        if verify_only or (
            existing and any(p.name != ".git" for p in target.iterdir())
        ):
            raise RuntimeError(
                f"CONFLICT incomplete source checkout: {target}; preserved"
            )
        subprocess.run(
            ["git", "-C", str(target), "fetch", "--depth=1", "origin", revision],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"], check=True
        )
        head = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    if head.stdout.strip() != revision:
        raise ValueError(f"source revision differs: {target}; expected {revision}")
