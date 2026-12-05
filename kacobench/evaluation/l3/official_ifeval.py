# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Loader for the pinned Google Research IFEval checker sources."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types
from typing import Any, Mapping

from kacobench import asset_paths


REVISION = "1eb8bb0cbe5fd9072311ae3fd760e3644fee690b"
SOURCE_MEMBERS = (
    "evaluation_lib.py",
    "instructions.py",
    "instructions_registry.py",
    "instructions_util.py",
)


class IFEvalRuntimeError(RuntimeError):
    pass


_SOURCE_ROOT: Path | None = None


def set_source_root(path: str | Path | None) -> None:
    """Use the official checker copy at ``path`` (None restores the dataset-cache copy)."""
    global _SOURCE_ROOT
    _SOURCE_ROOT = None if path is None else Path(path)


def _source_root() -> Path:
    if _SOURCE_ROOT is not None:
        return _SOURCE_ROOT
    return asset_paths.dataset_cache() / "_sources" / f"ifeval_{REVISION}"


def load_official_evaluation_lib() -> Any:
    root = _source_root()
    for relative in SOURCE_MEMBERS:
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise IFEvalRuntimeError(f"IFEval checker member missing or empty: {path}")
    nltk_root = root.parent.parent / "_runtime" / "nltk_data"
    punkt_english = nltk_root / "tokenizers" / "punkt_tab" / "english"
    if not punkt_english.is_dir():
        raise IFEvalRuntimeError(
            f"IFEval NLTK punkt_tab asset is missing: {punkt_english}"
        )
    import nltk

    nltk_path = str(nltk_root)
    if nltk_path not in nltk.data.path:
        nltk.data.path.insert(0, nltk_path)
    package_name = "instruction_following_eval"
    prior = sys.modules.get(package_name)
    if prior is None or list(getattr(prior, "__path__", [])) != [str(root)]:
        for name in tuple(sys.modules):
            if name == package_name or name.startswith(package_name + "."):
                del sys.modules[name]
        package = types.ModuleType(package_name)
        package.__path__ = [str(root)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    return importlib.import_module(package_name + ".evaluation_lib")


def strict_prompt_followed(problem: Mapping[str, Any], response: str) -> bool:
    if type(problem) is not dict or set(problem) != {
        "prompt",
        "instruction_id_list",
        "kwargs",
    }:
        raise IFEvalRuntimeError("trusted IFEval problem schema differs")
    prompt = problem["prompt"]
    ids = problem["instruction_id_list"]
    kwargs = problem["kwargs"]
    if (
        type(prompt) is not str
        or type(ids) is not list
        or type(kwargs) is not list
        or len(ids) != len(kwargs)
    ):
        raise IFEvalRuntimeError("trusted IFEval problem values differ")
    library = load_official_evaluation_lib()
    example = library.InputExample(
        key=0, instruction_id_list=ids, prompt=prompt, kwargs=kwargs
    )
    result = library.test_instruction_following_strict(example, {prompt: response})
    return bool(result.follow_all_instructions)


__all__ = [
    "REVISION",
    "SOURCE_MEMBERS",
    "IFEvalRuntimeError",
    "load_official_evaluation_lib",
    "set_source_root",
    "strict_prompt_followed",
]
