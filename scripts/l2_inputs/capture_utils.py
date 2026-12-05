# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Small helpers shared verbatim by several L2 capture scripts.

Only helpers whose copies were identical across scripts live here; variants
with different formatting, dtype handling or parity gates stay in their
scripts.  The module imports only the standard library so that it can be
loaded by any capture interpreter; torch is imported where it is needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch


def write_json(path: Path, value: Any) -> None:
    """Write sorted, indented JSON with a trailing newline, creating parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_capture_cli(capture: Callable[..., object], **flags: Path | None) -> int:
    """Parse one ``--name`` path flag per keyword and call ``capture`` with them.

    ``meta`` becomes ``--meta`` and ``asset_root`` becomes ``--asset-root``; a
    ``None`` default makes the flag required.  Paths are passed unchanged.
    """
    parser = argparse.ArgumentParser()
    for name, default in flags.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=Path,
            default=default,
            required=default is None,
        )
    capture(**vars(parser.parse_args()))
    return 0


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file that must contain an object."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def dtype_name(value: torch.Tensor) -> str:
    """Return the tensor dtype without the ``torch.`` prefix."""
    return str(value.dtype).removeprefix("torch.")


def cpu_clone(value: torch.Tensor) -> torch.Tensor:
    """Detached, contiguous CPU copy that owns its storage."""
    return value.detach().to("cpu").contiguous().clone()


def cpu_fp32_clone(value: torch.Tensor) -> torch.Tensor:
    """Detached, contiguous FP32 CPU copy that owns its storage."""
    import torch

    return value.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()


def similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    """Parity metrics gated at relative L2 <= 0.02 and cosine >= 0.999."""
    import torch.nn.functional as F

    left, right = (
        actual.detach().float().reshape(-1),
        expected.detach().float().reshape(-1),
    )
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    max_abs = float((left - right).abs().max())
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "max_abs": max_abs,
        "pass": bool(relative_l2 <= 0.02 and cosine >= 0.999),
    }


def fp32_replay_similarity(
    actual: torch.Tensor, expected: torch.Tensor
) -> dict[str, Any]:
    """Parity metrics for FP32 replays, gated at cosine >= 0.9999, rel L2 <= 5e-3."""
    import torch

    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    if left.shape != right.shape:
        raise ValueError("panel parity operand shapes differ")
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
    max_abs = float((left - right).abs().max())
    return {
        "cosine": cosine,
        "relative_l2": relative_l2,
        "max_abs": max_abs,
        # FP32 same-device replay: the frozen operator reproduces the captured
        # boundary tightly.  A CPU/GPU kernel split of the tanh GELU or SDPA
        # reduction can add a small delta, so gate loosely but finitely.
        "pass": bool(cosine >= 0.9999 and relative_l2 <= 5e-3),
    }
