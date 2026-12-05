# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen text-to-image runner with hidden seed, PNG carrier, and trusted CLIPScore."""

from __future__ import annotations

from dataclasses import dataclass
import base64
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenT2IError(ValueError):
    pass


@dataclass(frozen=True)
class PublicT2IInput:
    sample_id: str
    prompt: str


@dataclass(frozen=True)
class TrustedT2IState:
    sample_ids: tuple[str, ...]
    prompts: tuple[str, ...]
    seeds: tuple[int, ...]


def _jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        binding["rows"],
        FrozenT2IError("frozen T2I leaf row/schema differs"),
    )


def prepare_t2i_panel(
    root: Path,
    *,
    input_binding: Mapping[str, Any],
    reference_binding: Mapping[str, Any],
    max_examples: int | None = None,
) -> tuple[tuple[PublicT2IInput, ...], TrustedT2IState]:
    root = Path(root)
    inputs = _jsonl(root / input_binding["path"], input_binding)
    refs = _jsonl(root / reference_binding["path"], reference_binding)
    cap = len(inputs) if max_examples is None else max_examples
    if type(cap) is not int or not 1 <= cap <= len(inputs):
        raise FrozenT2IError("max_examples is outside frozen T2I panel")
    public, ids, prompts, seeds = [], [], [], []
    for index, (item, ref) in enumerate(zip(inputs, refs, strict=True)):
        sample_id, prompt = item.get("sample_id"), item.get("prompt")
        if (
            sample_id != ref.get("sample_id")
            or type(sample_id) is not str
            or type(prompt) is not str
            or not prompt
        ):
            raise FrozenT2IError("T2I input/reference identity differs")
        if (
            hashlib.sha256(prompt.encode()).hexdigest() != ref.get("prompt_sha256")
            or type(ref.get("generation_seed")) is not int
            or ref["generation_seed"] < 0
        ):
            raise FrozenT2IError("T2I trusted seed/prompt commitment differs")
        if index < cap:
            public.append(PublicT2IInput(sample_id, prompt))
            ids.append(sample_id)
            prompts.append(prompt)
            seeds.append(ref["generation_seed"])
    return tuple(public), TrustedT2IState(tuple(ids), tuple(prompts), tuple(seeds))


def hidden_latent(
    seed: int, *, shape: tuple[int, int, int, int] = (1, 4, 64, 64)
) -> Any:
    import torch

    if type(seed) is not int or seed < 0 or shape != (1, 4, 64, 64):
        raise FrozenT2IError("T2I hidden latent contract differs")
    generator = torch.Generator(device="cpu").manual_seed(seed % (2**63 - 1))
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def run_t2i(
    public: Sequence[PublicT2IInput],
    state: TrustedT2IState,
    generate: Callable[[PublicT2IInput, Any], Any],
) -> bytes:
    from PIL import Image

    if tuple(item.sample_id for item in public) != state.sample_ids:
        raise FrozenT2IError("T2I trusted/public identity differs")
    rows = []
    for item, seed in zip(public, state.seeds, strict=True):
        image = generate(item, hidden_latent(seed))
        if not isinstance(image, Image.Image) or image.size != (512, 512):
            raise FrozenT2IError("T2I worker image geometry differs")
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG", optimize=False)
        payload = buffer.getvalue()
        if len(payload) > 4_000_000:
            raise FrozenT2IError("T2I PNG carrier exceeds bound")
        rows.append(
            {
                "sample_id": item.sample_id,
                "png_base64": base64.b64encode(payload).decode("ascii"),
            }
        )
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()


def trusted_clipscore(
    state: TrustedT2IState,
    payload: bytes,
    score_image_text: Callable[[Any, str], float],
) -> dict[str, Any]:
    from PIL import Image

    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenT2IError("T2I carrier cardinality differs")
    scores = []
    for sample_id, prompt, row in zip(
        state.sample_ids, state.prompts, rows, strict=True
    ):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "png_base64"}
            or row["sample_id"] != sample_id
            or type(row["png_base64"]) is not str
        ):
            raise FrozenT2IError("T2I carrier schema/identity differs")
        try:
            raw = base64.b64decode(row["png_base64"], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                decoded = image.convert("RGB")
                if image.format != "PNG" or decoded.size != (512, 512):
                    raise FrozenT2IError("T2I carrier image differs")
                value = float(score_image_text(decoded.copy(), prompt))
        except FrozenT2IError:
            raise
        except Exception as exc:
            raise FrozenT2IError("T2I carrier PNG decode failed") from exc
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise FrozenT2IError("trusted CLIPScore differs")
        scores.append(value)
    mean = math.fsum(scores) / len(scores)
    return {
        "metric": "CLIPScore",
        "score": mean / 100.0,
        "clipscore": mean,
        "count": len(scores),
    }


__all__ = [
    "FrozenT2IError",
    "PublicT2IInput",
    "TrustedT2IState",
    "prepare_t2i_panel",
    "hidden_latent",
    "run_t2i",
    "trusted_clipscore",
]
