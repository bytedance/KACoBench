# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Per-process compiler caches for the two sides of an L3 measurement."""

from contextlib import contextmanager
import os
from pathlib import Path


def compilation_cache_env(root: str | Path, *, mode: int = 0o700) -> dict[str, str]:
    root = Path(root).absolute()
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(mode)
    paths = {
        "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
        "TRITON_CACHE_DIR": str(root / "triton"),
        "CUDA_CACHE_PATH": str(root / "cuda"),
        "TORCH_EXTENSIONS_DIR": str(root / "extensions"),
        "TILELANG_CACHE_DIR": str(root / "tilelang"),
        "TILELANG_TMP_DIR": str(root / "tilelang_tmp"),
        "JAX_COMPILATION_CACHE_DIR": str(root / "jax"),
    }
    # Create destinations before importing a CUDA/JAX runtime. Contained workers
    # use the same writable-cache permissions as their existing scratch dir.
    for path in paths.values():
        directory = Path(path)
        directory.mkdir(exist_ok=True)
        directory.chmod(mode)
    return {
        **paths,
        "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "0",
        "TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE": "0",
        "TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE": "0",
    }


@contextmanager
def compilation_cache(root: str | Path):
    updates = compilation_cache_env(root)
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
