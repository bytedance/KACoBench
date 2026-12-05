# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Input ownership (scoring integrity): storage-independent copies of case inputs.

The evaluator and the candidate never share tensor storage: every ``case_input`` the candidate can
touch is a :func:`clone_case_input` copy of the evaluator's canonical input."""

from __future__ import annotations

import dataclasses
import enum
from typing import Any

import torch

# Leaf types that are safe to share BY REFERENCE because they are immutable: the candidate cannot
# reach through one of these to mutate a tensor the evaluator still reads. Anything NOT a tensor,
# container, dataclass, exempt module, or one of these leaves is a POTENTIAL carrier of shared tensor
# storage (a mutable object / an unknown wrapper) and is rejected fail-LOUD by ``clone_case_input``
# rather than passed through fail-open. torch dtype/device/Size are immutable handles; enum members
# and ranges are immutable. (bool is a subclass of int; both covered.)
_CLONE_IMMUTABLE_LEAVES = (str, bytes, int, float, complex, bool, type(None), range)


class UncloneableCaseInput(TypeError):
    """A ``case_input`` value has a type ``clone_case_input`` cannot prove is storage-safe.

    Raised fail-LOUD (never passed through by reference) so a new input-carrier type is handled
    deliberately: either it is a container/dataclass to recurse into, an immutable leaf to allow, or
    an explicitly-exempt object — silently sharing it would reopen the input-ownership hole."""


def clone_case_input(case_input: Any) -> Any:
    """Return a STORAGE-INDEPENDENT copy of a ``case_input`` so the evaluator's canonical
    input can never be mutated by anything the candidate touches.

    Without a copy, the tensor path would hand ONE ``case_input`` dict to the candidate
    constructor AND then read the SAME tensors to compute the baseline. A malicious constructor that
    does ``case_input["weight"].zero_()`` — or, for a case whose input nests a weights container,
    ``case_input["weights"].q_proj.zero_()`` — therefore poisons the tensor the baseline is about
    to read: the oracle then "answers" a zeroed problem the candidate can trivially match. Cloning
    every tensor the candidate sees closes that hole so baseline and candidate operate on
    numerically identical but physically separate storage.

    FAIL-CLOSED policy (the whole point — an unrecognised value must NOT be shared by reference):
      * ``torch.Tensor`` -> ``detach().clone()`` (fresh storage, same values / dtype / device;
        ``requires_grad`` preserved for the backward cases);
      * ``dict`` / ``list`` / ``tuple`` (incl. ``torch.Size``) -> recurse, rebuilding the same type;
      * a ``@dataclass`` INSTANCE (a frozen dataclass blocks field REASSIGNMENT, NOT
        ``weights.q_proj.zero_()``) ->
        reconstruct via ``dataclasses.replace`` with every init field recursively cloned;
      * an ``nn.Module`` -> returned BY REFERENCE (explicit exemption): the L3 real-checkpoint path
        isolates its multi-GB modules by loading a fresh module per phase, not by cloning here, and
        the generic tensor path carries no modules. This is the ONE deliberate reference passthrough;
      * an immutable leaf (str/bytes/int/float/bool/complex/None/range, plus torch dtype/device and
        enum members) -> returned by reference (cannot carry mutable tensor storage);
      * ANYTHING ELSE -> ``UncloneableCaseInput`` (fail loud). A new mutable input-carrier type is a
        deliberate wiring decision, never a silent shared-storage passthrough."""
    if isinstance(case_input, torch.Tensor):
        copy = case_input.detach().clone()
        if case_input.requires_grad:
            copy.requires_grad_(True)
        return copy
    if isinstance(case_input, dict):
        return {k: clone_case_input(v) for k, v in case_input.items()}
    if isinstance(case_input, (list, tuple)):
        cloned = [clone_case_input(v) for v in case_input]
        # torch.Size and other tuple/list subclasses reconstruct from an iterable of items.
        return type(case_input)(cloned)
    if dataclasses.is_dataclass(case_input) and not isinstance(case_input, type):
        replacements = {
            f.name: clone_case_input(getattr(case_input, f.name))
            for f in dataclasses.fields(case_input)
            if f.init
        }
        return dataclasses.replace(case_input, **replacements)
    if isinstance(case_input, torch.nn.Module):  # explicit exemption (see docstring)
        return case_input
    if isinstance(case_input, (torch.dtype, torch.device)) or isinstance(
        case_input, enum.Enum
    ):
        return case_input
    if isinstance(case_input, _CLONE_IMMUTABLE_LEAVES):
        return case_input
    raise UncloneableCaseInput(
        f"clone_case_input cannot prove {type(case_input).__module__}.{type(case_input).__name__} "
        "is storage-safe; it is neither a tensor, container, dataclass, nn.Module, nor a known "
        "immutable leaf. Sharing it by reference could let a candidate mutate a tensor the evaluator "
        "still reads. Add it to clone_case_input's recursion or immutable allow-list deliberately."
    )


__all__ = ["UncloneableCaseInput", "clone_case_input"]
