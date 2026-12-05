# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified official-state prefill/decode protocol for split Transformer workloads.

This module deliberately owns no model-specific cache approximation.  Every prefill uses the
checkpoint's official ``forward(..., use_cache=True)`` and snapshots the state object it actually
returns through :mod:`cache_compat`.  Every decode rebuilds that official state kind, executes one
real token step, and snapshots the updated state returned by the same forward.

The hybrid generator is the quality contract used by the split leaves:

* prefill leaf: candidate prefill, then pristine-reference decode;
* decode leaf: pristine-reference prefill, then candidate decode.

It supports the already-frozen greedy, single-beam generation policy.  Sampling and beam-search
state are intentionally not reimplemented here; a case asking for either fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from kacobench.evaluation.cache_compat import (
    OfficialTransformerCacheSnapshot,
    rebuild_official_transformer_cache,
    snapshot_official_transformer_cache,
    validate_official_cache_decode_transition,
)


@dataclass(frozen=True)
class TransformerPhaseOutput:
    logits: Any
    state: OfficialTransformerCacheSnapshot


_PUBLIC_SELF_CHECK_CONTEXT_LENGTHS = (8, 12, 16, 24, 32, 48, 64, 96, 128)


def _position_ids_from_mask(attention_mask: Any | None, *, width: int) -> Any | None:
    """Match HF generation position semantics for a left-padded causal batch."""
    if attention_mask is None:
        return None
    import torch

    positions = attention_mask.to(dtype=torch.long).cumsum(dim=-1) - 1
    positions = positions.masked_fill(attention_mask == 0, 0)
    return positions[:, -width:].contiguous()


def public_phase_self_check_input(
    case_input: Mapping[str, Any],
    phase: str,
    index: int,
    *,
    target_module: Any | None = None,
    geometry_index: int | None = None,
    context_length: int | None = None,
) -> dict[str, Any]:
    """Build one answer-free, varying-geometry Transformer input.

    The formal grader naturally sees prompts with different lengths, whereas the
    solver workspace starts from a shape-only ``[1,1]`` prototype. Cycling this
    fixed public schedule makes self-check exercise that declared dynamic-shape
    contract without copying any scored prompt or reference into the workspace.

    Joint generation reuses only this input-geometry schedule; its generated-id
    output contract remains separate from the prefill/decode logits/cache protocol.

    For decode, ``case_input['module']`` is the pristine phase-complement module
    used to construct an official cache. ``target_module`` may replace it in the
    returned mapping so the candidate consumes the same cache snapshot through
    its own freshly loaded checkpoint instance.
    """

    import torch

    if phase not in {"prefill", "decode", "joint"}:
        raise ValueError(f"unsupported public phase self-check phase {phase!r}")
    module = case_input.get("module")
    if module is None:
        raise ValueError("public phase self-check requires a live module")
    config = getattr(module, "config", None)
    maximum = getattr(config, "max_position_embeddings", None)
    geometry = int(index) if geometry_index is None else int(geometry_index)
    if context_length is None:
        lengths = _PUBLIC_SELF_CHECK_CONTEXT_LENGTHS
        if isinstance(maximum, int) and maximum > 1:
            lengths = tuple(length for length in lengths if length < maximum)
        if not lengths:
            lengths = (1,)
        length = lengths[geometry % len(lengths)]
    else:
        length = int(context_length)
        if length < 1 or (isinstance(maximum, int) and length >= maximum):
            raise ValueError(
                f"public phase self-check context length {length} is outside model limits"
            )

    embeddings = module.get_input_embeddings()
    vocabulary = getattr(embeddings, "num_embeddings", None)
    if not isinstance(vocabulary, int) or vocabulary <= 1:
        vocabulary = getattr(config, "vocab_size", None)
    if not isinstance(vocabulary, int) or vocabulary <= 1:
        raise ValueError("public phase self-check could not determine vocabulary size")
    device = next(module.parameters()).device
    batch = 1 + (geometry % 2)
    positions = torch.arange(length, dtype=torch.long, device=device)
    rows = [
        (positions * 17 + int(index) * 13 + row * 29 + 1) % vocabulary
        for row in range(batch)
    ]
    input_ids = torch.stack(rows).contiguous()
    attention_mask = torch.ones_like(input_ids)
    if batch > 1 and length > 1:
        padding = max(1, length // 4)
        attention_mask[-1, :padding] = 0
        pad_token_id = getattr(config, "pad_token_id", None)
        input_ids[-1, :padding] = int(pad_token_id) if pad_token_id is not None else 0
    prototype = dict(case_input)
    prototype.update({"input_ids": input_ids, "attention_mask": attention_mask})

    if phase == "joint":
        prepared = prototype
        generation = dict(prepared.get("gen_kwargs") or {})
        generation["max_new_tokens"] = min(
            2, max(1, int(generation.get("max_new_tokens", 1)))
        )
        prepared["gen_kwargs"] = generation
    else:
        prepared = (
            as_prefill_case_input(prototype)
            if phase == "prefill"
            else as_decode_case_input(prototype)
        )
    if target_module is not None:
        prepared["module"] = target_module
    return prepared


def as_prefill_case_input(case_input: Mapping[str, Any]) -> dict[str, Any]:
    """Mark an existing generation input as a prefill call without changing its data."""

    prepared = dict(case_input)
    prepared["_timing_phase"] = "prefill"
    prepared["position_ids"] = _position_ids_from_mask(
        prepared.get("attention_mask"), width=int(prepared["input_ids"].shape[1])
    )
    return prepared


def as_decode_case_input(case_input: Mapping[str, Any]) -> dict[str, Any]:
    """Build one official-cache decode input from an existing generation input."""

    import torch

    input_ids = case_input["input_ids"]
    attention_mask = case_input.get("attention_mask")
    prefill = official_prefill(
        case_input["module"],
        input_ids,
        attention_mask=attention_mask,
    )
    step = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True).to(torch.int64)
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)

    prepared = dict(case_input)
    prepared.update(
        {
            "input_ids": step,
            "attention_mask": torch.cat(
                (attention_mask, torch.ones_like(step, dtype=attention_mask.dtype)),
                dim=1,
            ),
            "official_cache_snapshot": prefill.state,
            "_decode_context_ids": input_ids,
            "_timing_phase": "decode",
        }
    )
    prepared["position_ids"] = _position_ids_from_mask(
        prepared["attention_mask"], width=1
    )
    return prepared


def _validate_ids(input_ids: Any, *, one_token: bool) -> None:
    import torch

    if (
        type(input_ids) is not torch.Tensor
        or input_ids.dtype is not torch.int64
        or input_ids.layout is not torch.strided
        or input_ids.dim() != 2
        or input_ids.shape[0] < 1
        or input_ids.shape[1] < 1
        or (one_token and input_ids.shape[1] != 1)
        or not input_ids.is_contiguous()
        or bool((input_ids < 0).any())
    ):
        geometry = "[B,1]" if one_token else "[B,S]"
        raise ValueError(
            f"Transformer phase input_ids must be contiguous int64 {geometry}"
        )


def _validate_output(output: Any, *, batch: int) -> tuple[Any, Any]:
    import torch

    logits = getattr(output, "logits", None)
    cache = getattr(output, "past_key_values", None)
    if (
        type(logits) is not torch.Tensor
        or not logits.dtype.is_floating_point
        or logits.dim() != 3
        or logits.shape[0] != batch
        or logits.shape[1] < 1
        or logits.shape[2] < 2
        or not bool(torch.isfinite(logits).all())
    ):
        raise ValueError(
            "official Transformer forward returned invalid finite [B,S,V] logits"
        )
    if cache is None:
        raise ValueError("official Transformer forward did not return past_key_values")
    return logits, cache


def phase_output_logits(output: Any) -> Any:
    """Return canonical last-token logits from a baseline or public phase result.

    A legal prefill submission may return either full ``[B,S,V]`` logits or the
    standard ``logits_to_keep=1`` form.  Generation consumes only the final
    position, so timing verification must project both forms to ``[B,1,V]``
    before comparing them.  Decode already has ``S == 1`` and is unchanged.
    """
    import torch

    logits = (
        output
        if type(output) is torch.Tensor
        else output.get("logits")
        if type(output) is dict
        else getattr(output, "logits", None)
    )
    if type(logits) is not torch.Tensor:
        raise ValueError(
            "Transformer phase forward() must return an HF-style output or dict with logits "
            "and past_key_values"
        )
    if logits.dim() != 3 or logits.shape[1] < 1:
        raise ValueError("Transformer phase logits must be [B,S,V] with S >= 1")
    return logits[:, -1:, :]


def candidate_phase_output(
    output: Any,
    module: Any,
    *,
    batch: int,
    sequence: int | None = None,
) -> TransformerPhaseOutput:
    """Validate one candidate phase result and freeze its official cache type."""
    import torch

    logits = (
        output.get("logits")
        if type(output) is dict
        else getattr(output, "logits", None)
    )
    cache = (
        output.get("past_key_values")
        if type(output) is dict
        else getattr(output, "past_key_values", None)
    )
    if (
        type(logits) is not torch.Tensor
        or not logits.dtype.is_floating_point
        or logits.dim() != 3
        or logits.shape[0] != batch
        or logits.shape[1] < 1
        or logits.shape[2] < 2
        # Generation prefill consumes only the final-position logits while the
        # returned cache carries the complete prompt.  Accept either the full
        # [B,S,V] result or the standard logits_to_keep=1 form for every model.
        or (
            sequence is not None
            and logits.shape[1] not in ({1, sequence} if sequence > 1 else {1})
        )
        or not bool(torch.isfinite(logits).all())
    ):
        expected = (
            f"[{batch},{sequence},V] or [{batch},1,V]"
            if sequence is not None and sequence > 1
            else f"[{batch},{sequence},V]"
            if sequence is not None
            else f"[{batch},S,V]"
        )
        raise ValueError(
            f"Transformer phase candidate returned invalid finite logits {expected}"
        )
    if cache is None:
        raise ValueError("Transformer phase candidate did not return past_key_values")
    return TransformerPhaseOutput(
        logits=logits,
        state=snapshot_official_transformer_cache(cache, module),
    )


def official_prefill(
    module: Any, input_ids: Any, *, attention_mask: Any | None = None
) -> TransformerPhaseOutput:
    """Run the complete prompt and freeze its actual official cache/state type."""
    import torch

    _validate_ids(input_ids, one_token=False)
    kwargs: dict[str, Any] = {"use_cache": True}
    if attention_mask is not None:
        if (
            type(attention_mask) is not torch.Tensor
            or attention_mask.shape != input_ids.shape
            or attention_mask.dtype not in (torch.int32, torch.int64, torch.bool)
            or bool(((attention_mask != 0) & (attention_mask != 1)).any())
        ):
            raise ValueError(
                "prefill attention_mask must be binary and match input_ids"
            )
        kwargs["attention_mask"] = attention_mask
        kwargs["position_ids"] = _position_ids_from_mask(
            attention_mask, width=int(input_ids.shape[1])
        )
    with torch.no_grad():
        from kacobench.evaluation.l3.granite_phase_runtime import (
            granite_prefill_forward,
            is_granite_hybrid_module,
        )

        output = (
            granite_prefill_forward(module, input_ids, attention_mask=attention_mask)
            if is_granite_hybrid_module(module)
            else module(input_ids, **kwargs)
        )
    logits, cache = _validate_output(output, batch=int(input_ids.shape[0]))
    return TransformerPhaseOutput(
        logits=logits,
        state=snapshot_official_transformer_cache(cache, module),
    )


def official_decode_step(
    module: Any,
    input_ids: Any,
    state: OfficialTransformerCacheSnapshot,
    *,
    attention_mask: Any | None = None,
) -> TransformerPhaseOutput:
    """Run one real official decode step and freeze the updated official state."""
    import torch

    _validate_ids(input_ids, one_token=True)
    cache = rebuild_official_transformer_cache(state, module)
    kwargs: dict[str, Any] = {"past_key_values": cache, "use_cache": True}
    if attention_mask is not None:
        if (
            type(attention_mask) is not torch.Tensor
            or attention_mask.dim() != 2
            or attention_mask.shape[0] != input_ids.shape[0]
            or attention_mask.dtype not in (torch.int32, torch.int64, torch.bool)
            or bool(((attention_mask != 0) & (attention_mask != 1)).any())
        ):
            raise ValueError(
                "decode attention_mask must be a binary [B,total_length] tensor"
            )
        kwargs["attention_mask"] = attention_mask
        kwargs["position_ids"] = _position_ids_from_mask(
            attention_mask, width=int(input_ids.shape[1])
        )
    with torch.no_grad():
        from kacobench.evaluation.l3.granite_phase_runtime import (
            granite_decode_forward,
            is_granite_hybrid_module,
        )

        output = (
            granite_decode_forward(
                module,
                input_ids,
                cache,
                attention_mask=attention_mask,
            )
            if is_granite_hybrid_module(module)
            else module(input_ids, **kwargs)
        )
    logits, updated = _validate_output(output, batch=int(input_ids.shape[0]))
    return TransformerPhaseOutput(
        logits=logits,
        state=snapshot_official_transformer_cache(updated, module),
    )


def _hybrid_greedy_generate(
    *,
    input_ids: Any,
    attention_mask: Any | None,
    generation: Mapping[str, Any],
    eos_token_id: int | list[int] | tuple[int, ...] | None,
    prefill_fn: Any,
    decode_fn: Any,
) -> Any:
    """Shared greedy loop; callers supply the selected prefill/decode implementations."""
    import torch

    generation = dict(generation)
    if (
        generation.get("do_sample", False) is not False
        or int(generation.get("num_beams", 1)) != 1
    ):
        raise ValueError(
            "split Transformer protocol currently requires frozen greedy single-beam generation"
        )
    max_new_tokens = int(generation.get("max_new_tokens", 0))
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    _validate_ids(input_ids, one_token=False)

    phase = prefill_fn(input_ids, attention_mask)
    next_token = phase.logits[:, -1, :].argmax(dim=-1, keepdim=True).to(torch.int64)
    generated = [next_token]
    state = phase.state
    eos_ids = (
        {int(value) for value in eos_token_id}
        if isinstance(eos_token_id, (list, tuple))
        else ({int(eos_token_id)} if eos_token_id is not None else set())
    )
    eos_tensor = (
        torch.tensor(sorted(eos_ids), dtype=next_token.dtype, device=next_token.device)
        if eos_ids
        else None
    )
    pad_token_id = generation.get("pad_token_id")
    if pad_token_id is None and eos_ids:
        pad_token_id = min(eos_ids)
    pad_token = (
        torch.tensor(
            int(pad_token_id), dtype=next_token.dtype, device=next_token.device
        )
        if pad_token_id is not None
        else None
    )

    def _is_eos(tokens):
        if eos_tensor is None:
            return torch.zeros(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        return (tokens[:, 0, None] == eos_tensor[None, :]).any(dim=1)

    alive = torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    alive &= ~_is_eos(next_token)

    running_mask = attention_mask
    if running_mask is not None:
        running_mask = torch.cat(
            (running_mask, torch.ones_like(next_token, dtype=running_mask.dtype)), dim=1
        )
    for _ in range(1, max_new_tokens):
        if not bool(alive.any()):
            break
        phase = decode_fn(next_token, state, running_mask)
        next_token = phase.logits[:, -1, :].argmax(dim=-1, keepdim=True).to(torch.int64)
        state = phase.state
        if pad_token is not None:
            next_token = torch.where(alive[:, None], next_token, pad_token)
        generated.append(next_token)
        alive &= ~_is_eos(next_token)
        if running_mask is not None:
            running_mask = torch.cat(
                (running_mask, torch.ones_like(next_token, dtype=running_mask.dtype)),
                dim=1,
            )
    return torch.cat((input_ids, *generated), dim=1)


def hybrid_candidate_greedy_generate(
    *,
    candidate_fn: Any,
    candidate_case_input: Mapping[str, Any],
    reference_module: Any,
    input_ids: Any,
    attention_mask: Any | None,
    generation: Mapping[str, Any],
    candidate_phase: str,
    eos_token_id: int | list[int] | tuple[int, ...] | None,
) -> Any:
    """Run the formal hybrid quality path through ``solution.forward``.

    Prefill quality executes candidate prefill once and pristine decode for the
    continuation. Decode quality executes pristine prefill once and candidate
    decode for every subsequent token. Candidate and reference modules must be
    independent loads of the same frozen checkpoint.
    """
    if candidate_phase not in {"prefill", "decode"}:
        raise ValueError("candidate_phase must be prefill or decode")
    candidate_module = candidate_case_input["module"]

    def candidate_prefill(ids, mask):
        import torch

        ci = dict(candidate_case_input)
        ci.update(
            {
                "input_ids": ids,
                "attention_mask": mask,
                "position_ids": _position_ids_from_mask(mask, width=int(ids.shape[1])),
                "_timing_phase": "prefill",
            }
        )
        with torch.no_grad():
            output = candidate_fn(ci)
        return candidate_phase_output(
            output,
            candidate_module,
            batch=int(ids.shape[0]),
            sequence=int(ids.shape[1]),
        )

    def candidate_decode(ids, state, mask):
        import torch

        ci = dict(candidate_case_input)
        ci.update(
            {
                "input_ids": ids,
                "attention_mask": mask,
                "position_ids": _position_ids_from_mask(mask, width=int(ids.shape[1])),
                "official_cache_snapshot": state,
                "_prebuilt_candidate_cache": rebuild_official_transformer_cache(
                    state, candidate_module
                ),
                "_timing_phase": "decode",
            }
        )
        with torch.no_grad():
            output = candidate_fn(ci)
        result = candidate_phase_output(
            output, candidate_module, batch=int(ids.shape[0]), sequence=1
        )
        return TransformerPhaseOutput(
            logits=result.logits,
            state=validate_official_cache_decode_transition(state, result.state),
        )

    return _hybrid_greedy_generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        generation=generation,
        eos_token_id=eos_token_id,
        prefill_fn=(
            candidate_prefill
            if candidate_phase == "prefill"
            else lambda ids, mask: official_prefill(
                reference_module, ids, attention_mask=mask
            )
        ),
        decode_fn=(
            (
                lambda ids, state, mask: official_decode_step(
                    reference_module, ids, state, attention_mask=mask
                )
            )
            if candidate_phase == "prefill"
            else candidate_decode
        ),
    )


__all__ = [
    "as_decode_case_input",
    "as_prefill_case_input",
    "candidate_phase_output",
    "TransformerPhaseOutput",
    "hybrid_candidate_greedy_generate",
    "official_decode_step",
    "official_prefill",
    "phase_output_logits",
    "public_phase_self_check_input",
]
