# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Real-checkpoint loader for the L3 real-task path.

Same copyright posture as the tensor fixtures and the datasets: KACo **never vendors weights**.
This module ships a *recipe* (model id + pinned revision + dtype) and downloads the real
checkpoint into a gitignored cache; nothing copyrighted enters git.

WHAT IT DOES
------------
Loads each real checkpoint as a live Hugging Face ``nn.Module`` (eval mode); the loaded module
*is* the reference forward (``module(input_ids).logits``) for every L3 real-task family — dense
causal LM and state-space (Mamba) models. There is
NO state_dict remap onto a hand-rolled decoder: HF owns the correct RoPE / attention / norm math
per family, so baseline and candidate share the identical live forward.

Layering: this module needs torch (it builds/loads tensors), so it is not exercised by the
torch-free CI checks. The ``datasets`` / ``transformers``
import is lazy so a torch-free import of the package still succeeds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kacobench import asset_paths

# Gitignored local cache of downloaded checkpoints (copyrighted; never committed). Defaults to a
# repo-internal path for non-contained runs; ``KACO_CHECKPOINT_CACHE``
# relocates it OUTSIDE the repo so a contained grading subprocess can read the (public) weights from
# a maintainer-owned, world-readable shared cache while the repo itself stays 0700-unreadable. The
# env is read at import time, so a fresh subprocess with the var set picks it up.
CHECKPOINT_CACHE_DIR = asset_paths.checkpoint_cache()


class CheckpointMissing(RuntimeError):
    """Raised when a checkpoint is neither cached nor downloadable (offline)."""


# --------------------------------------------------------------------------- #
# Recipe                                                                       #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelRecipe:
    model: str  # HF repo id, e.g. "facebook/opt-125m"
    revision: str  # pinned git revision / tag / commit (reproducibility)
    dtype: str  # "fp32" | "fp16" | "bf16" — weight dtype for the eval
    trust_remote_code: bool = False
    tokenizer: str | None = None
    tokenizer_revision: str | None = None

    @classmethod
    def from_mapping(cls, d: dict[str, Any]) -> "ModelRecipe":
        model = str(d["model"])
        revision = str(d.get("revision") or "main")
        return cls(
            model=model,
            revision=revision,
            dtype=str(d.get("dtype", "fp32")),
            trust_remote_code=bool(d.get("trust_remote_code", False)),
            tokenizer=(str(d["tokenizer"]) if d.get("tokenizer") else None),
            tokenizer_revision=(
                str(d["tokenizer_revision"]) if d.get("tokenizer_revision") else None
            ),
        )


def _torch_dtype(name: str):
    import torch

    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[name]


# --------------------------------------------------------------------------- #
# Dense causal LM: full module (not a weights dict) — live HF forward           #
# --------------------------------------------------------------------------- #
def load_language_model(
    recipe: ModelRecipe,
    *,
    device: str = "cpu",
    cache_dir: Path = CHECKPOINT_CACHE_DIR,
    allow_download: bool = True,
):
    """Load a full real dense causal LM as a live ``nn.Module`` (eval mode).

    The loaded HF module
    *is* the reference forward (``module(input_ids).logits``) — no state_dict remap, no hand-rolled
    decoder. One loader serves every ``AutoModelForCausalLM`` dense arch (OPT, Qwen2, Mistral, ...);
    HF owns the (correct) RoPE / attention / norm math for each family. Raises
    :class:`CheckpointMissing` when offline+uncached or transformers is unavailable."""
    import torch  # noqa: F401  (ensures a clear error if torch is missing)

    try:
        from transformers import AutoModelForCausalLM
    except Exception as exc:  # pragma: no cover - only without the extra installed
        raise CheckpointMissing(
            f"'transformers' not installed; pip install '.[datasets]' to load {recipe.model}"
        ) from exc
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            recipe.model,
            revision=recipe.revision,
            cache_dir=str(cache_dir),
            torch_dtype=_torch_dtype(recipe.dtype),
            local_files_only=not allow_download,
            trust_remote_code=recipe.trust_remote_code,
        )
    except Exception as exc:  # network failure / not cached
        raise CheckpointMissing(
            f"{recipe.model}@{recipe.revision} not available "
            f"(cache={cache_dir}, allow_download={allow_download}): {exc}"
        ) from exc
    return model.to(device).eval()


def load_tokenizer(
    recipe: ModelRecipe,
    *,
    cache_dir: Path = CHECKPOINT_CACHE_DIR,
    allow_download: bool = True,
    trust_remote_code: bool | None = None,
):
    """Load the HF tokenizer for the recipe's model at the pinned revision (cached alongside the
    checkpoint). The eval scorers use it via the lm-eval ``_encode_pair`` path. Raises
    :class:`CheckpointMissing` when unavailable offline.

    When ``trust_remote_code`` is omitted, the pinned model recipe controls the setting and
    defaults to ``False``. A caller may still override it for a family-specific adapter."""
    try:
        from transformers import AutoTokenizer
    except Exception as exc:  # pragma: no cover - only without the extra installed
        raise CheckpointMissing(
            f"'transformers' not installed; pip install '.[datasets]' to tokenize {recipe.model}"
        ) from exc
    tokenizer_id = recipe.tokenizer or recipe.model
    tokenizer_revision = recipe.tokenizer_revision or recipe.revision
    tokenizer_snapshot = (
        cache_dir
        / f"models--{tokenizer_id.replace('/', '--')}"
        / "snapshots"
        / tokenizer_revision
    )
    tokenizer_source = (
        str(tokenizer_snapshot) if tokenizer_snapshot.is_dir() else tokenizer_id
    )
    try:
        return AutoTokenizer.from_pretrained(
            tokenizer_source,
            revision=tokenizer_revision,
            cache_dir=str(cache_dir),
            local_files_only=not allow_download,
            use_fast=True,
            trust_remote_code=(
                recipe.trust_remote_code
                if trust_remote_code is None
                else trust_remote_code
            ),
        )
    except Exception as exc:
        raise CheckpointMissing(
            f"tokenizer {tokenizer_id}@{tokenizer_revision} for "
            f"{recipe.model}@{recipe.revision} not available "
            f"(cache={cache_dir}, allow_download={allow_download}): {exc}"
        ) from exc


def ensure_generation_pad_token(tokenizer) -> int:
    """Return a deterministic padding id for frozen causal-generation tokenizers.

    Most Hugging Face causal tokenizers expose either ``pad_token_id`` or
    ``eos_token_id``.  The pinned Qwen-1.8B tokenizer instead exposes its official
    end-of-document token as ``eod_id``.  Padding is masked from attention, so binding
    the missing pad id to the first available frozen terminal id does not alter prompt
    tokens or scoring semantics.
    """
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if type(pad_id) is int and pad_id >= 0:
        return pad_id
    for attr in ("eos_token_id", "eod_id"):
        token_id = getattr(tokenizer, attr, None)
        if type(token_id) is int and token_id >= 0:
            tokenizer.pad_token_id = token_id
            return token_id
    raise ValueError(
        "generation tokenizer must expose pad_token_id, eos_token_id, or eod_id"
    )


# --------------------------------------------------------------------------- #
# State-space (Mamba) causal LM: full module (not a weights dict)              #
# --------------------------------------------------------------------------- #
_NATIVE_MAMBA_2_8B_ID = "state-spaces/mamba-2.8b"
_NATIVE_MAMBA_2_8B_REVISION = "e886be8192cbb383b01559a3877dfd5e6bfb3e55"


def _native_mamba_2_8b_snapshot(recipe: ModelRecipe, cache_dir: Path) -> Path:
    if recipe.revision != _NATIVE_MAMBA_2_8B_REVISION:
        raise CheckpointMissing(
            f"unsupported native Mamba-2.8B revision {recipe.revision!r}; "
            f"expected {_NATIVE_MAMBA_2_8B_REVISION}"
        )
    snapshot = (
        cache_dir / "models--state-spaces--mamba-2.8b" / "snapshots" / recipe.revision
    )
    if not snapshot.is_dir():
        raise CheckpointMissing(f"exact native Mamba snapshot is absent: {snapshot}")
    return snapshot


def _load_native_mamba_2_8b(recipe: ModelRecipe, *, device: str, cache_dir: Path):
    """Strictly load the roster's native 2.8B module, never an HF-sized surrogate.

    The pinned repository uses the original ``mamba_ssm`` schema. Passing it to
    ``AutoModelForCausalLM`` silently constructs a different ~159M-parameter model, so this exact
    roster member must use the upstream native loader that checkpoint preflight validated.
    """
    import gc
    import torch

    snapshot = _native_mamba_2_8b_snapshot(recipe, cache_dir)
    try:
        from mamba_ssm.models.config_mamba import MambaConfig
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        from safetensors import safe_open
        from safetensors.torch import load_file

        config = MambaConfig(
            **json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        )
        model = MambaLMHeadModel(
            config, device=torch.device(device), dtype=_torch_dtype(recipe.dtype)
        ).eval()
        weights_path = snapshot / "model.safetensors"
        state_dict = load_file(str(weights_path), device="cpu")
        with safe_open(weights_path, framework="pt", device="cpu") as handle:
            aliases = handle.metadata() or {}
        expected_keys = set(model.state_dict())
        for alias, target in aliases.items():
            if (
                alias in expected_keys
                and target in state_dict
                and alias not in state_dict
            ):
                state_dict[alias] = state_dict[target]
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        gc.collect()
    except Exception as exc:
        raise CheckpointMissing(
            f"native Mamba-2.8B strict load failed: {snapshot}"
        ) from exc
    return model


def load_ssm_model(
    recipe: ModelRecipe,
    *,
    device: str = "cpu",
    cache_dir: Path = CHECKPOINT_CACHE_DIR,
    allow_download: bool = True,
):
    """Load the current Mamba case through its native mamba_ssm implementation."""
    if recipe.model != _NATIVE_MAMBA_2_8B_ID:
        raise CheckpointMissing(f"unsupported state-space model: {recipe.model}")
    return _load_native_mamba_2_8b(recipe, device=device, cache_dir=cache_dir)
