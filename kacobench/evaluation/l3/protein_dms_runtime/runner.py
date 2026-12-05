# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Model loading and alphabet checks for the ESM-1v evaluator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Sequence

from . import checkpoint as _checkpoint
from . import data as _data

DEPENDENCY_BLOCKERS = ("gpu_fair_esm_dependency_missing",)
EXPECTED_ALPHABET_PREFIX = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
)
EXPECTED_ALPHABET_SIZE = 33


class DependencyHold(RuntimeError):
    def __init__(self, blockers: Sequence[str]) -> None:
        self.blockers = tuple(blockers)
        super().__init__("HOLD: " + ", ".join(self.blockers))


def dependency_blockers() -> tuple[str, ...]:
    return DEPENDENCY_BLOCKERS if importlib.util.find_spec("esm") is None else ()


def require_runtime_dependencies() -> None:
    blockers = dependency_blockers()
    if blockers:
        raise DependencyHold(blockers)


def _validate_alphabet(alphabet: Any) -> None:
    all_toks = tuple(alphabet.all_toks)
    if (
        len(all_toks) != EXPECTED_ALPHABET_SIZE
        or all_toks[:31] != EXPECTED_ALPHABET_PREFIX
    ):
        raise ValueError(
            "fair-esm alphabet token inventory differs from frozen ESM-1v ABI"
        )
    if all_toks[31] != "<null_1>" or all_toks[32] != "<mask>":
        raise ValueError(
            "fair-esm alphabet padding/mask inventory differs from frozen ABI"
        )
    if alphabet.prepend_bos is not True or alphabet.append_eos is not True:
        raise ValueError("ESM-1v alphabet must prepend BOS and append EOS")
    if alphabet.cls_idx != 0 or alphabet.padding_idx != 1 or alphabet.eos_idx != 2:
        raise ValueError("ESM-1v special-token indices differ from frozen ABI")
    if alphabet.mask_idx != 32:
        raise ValueError("ESM-1v mask-token index differs from frozen ABI")
    for residue in _data.CANONICAL_AMINO_ACIDS:
        if alphabet.get_idx(residue) == alphabet.unk_idx:
            raise ValueError(f"canonical residue {residue} maps to unknown token")


def _load_model(checkpoint_path: Path, device: Any) -> tuple[Any, Any]:
    import esm
    import torch

    # ESM-1v uses the version-pinned official legacy pickle checkpoint from the
    # trusted resource cache; weights_only=False is its required ABI.
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    args = payload.get("args") if type(payload) is dict else None
    if getattr(args, "arch", None) != "roberta_large":
        raise ValueError("checkpoint architecture is not official ESM-1v roberta_large")
    model, alphabet = esm.pretrained.load_model_and_alphabet_core(
        _checkpoint.MODEL_ID, payload, regression_data=None
    )
    _validate_alphabet(alphabet)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("ESM-1v checkpoint parameters must all be float32")
    return model.eval().to(device), alphabet
