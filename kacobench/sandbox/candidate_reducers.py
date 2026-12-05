# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.sandbox.candidate_reducers — per-L3-family output reduction for the candidate worker.

WHY THIS EXISTS
---------------
The candidate worker (a low-privilege sibling process) runs ``solution.forward`` and must return only a
TINY sufficient statistic to the trusted evaluator — never raw logits. Raw logits are infeasible over
IPC: the worst legitimate L3 case (Qwen, vocab 151936) yields ``[5, 256, 151936] * 4B ~= 778 MB`` PER
multiple-choice example, and there are thousands of examples per case. So the TRUSTED worker harness
(this module — not the candidate) reduces the candidate's forward output to the same label-free
statistic the evaluator's scorer would have computed, using only INPUT-side metadata
(``ctx_len``/``cont_len``, target position, num_classes); the gold/label comparison stays evaluator-side.

FAIL-CLOSED
-----------
Each family's reduction kind is its ``reducer_kind`` in ``kacobench.evaluation.l3.families``. ``reduce_output``
raises on an unknown family — it NEVER falls back to shipping raw logits or to an in-process path.

The reductions delegate to the SAME functions the in-process scorers use
(``kacobench.evaluation.l3.eval_tasks``), so the statistic the evaluator receives is identical to the
single-process path. Reductions are label-free; running them
worker-side leaks nothing.
"""

from __future__ import annotations

from typing import Any, Callable

from kacobench.evaluation.l3.families import L3_FAMILIES


# Reduction "kind" — how a forward output is turned into the wire statistic. One family maps to one kind
# (a family's scorer always reduces the same way). Kept explicit so the worker/evaluator agree on the
# frame contents per RUN.
#   "cont_logprob"  : token logit families scored by summed continuation log-prob (MC). The
#                     worker gathers log p(target | <p) over the continuation positions for each packed
#                     row using ctx_len/cont_len (input-side; NOT the gold index). Returns fp32 per-row
#                     scalars; the evaluator picks the argmax row and compares to gold.
#   "generated_ids" : current text/multimodal generation returns bounded token IDs.
_KIND_CONT_LOGPROB = "cont_logprob"
_KIND_GENERATED_IDS = "generated_ids"
_KIND_EMBEDDING_ROWS = "embedding_rows"
_KIND_PAIR_SCORES = "pair_scores"
_KIND_GRAPH_SCALARS = "graph_scalars"
_KIND_WHISPER_IDS = "whisper_ids"
_KIND_PROTEIN_SCORES = "protein_scores"
_KIND_FROZEN_WEATHER = "frozen_weather_rollout"
_KIND_LABEL_MAP = "label_map"
_KIND_YOLOX_WIRE = "yolox_wire"
_KIND_RGB_IMAGE = "rgb_image"
_KIND_WAVEFORM = "waveform"
_KIND_UTF8 = "bounded_utf8"
_KIND_MATTERGEN_HEADS = "mattergen_heads"


# family -> reduction kind, from each family's single declaration (``reducer_kind``). The token
# logit families (lm/ssm/frozen_likelihood) all use the continuation-log-prob reduction for their
# scored MC tasks; their generation is a separate family (frozen_text_generation/lambada_generation).
_FAMILY_KIND: dict[str, str] = {
    name: family.reducer_kind for name, family in L3_FAMILIES.items()
}


class UnknownL3Family(RuntimeError):
    """A RUN named an L3 family with no reducer. Raised fail-closed — the worker NEVER falls back to
    shipping raw logits or to an in-process path (that would reopen the label-exposure / IPC-size
    holes this module exists to close)."""


def _validate_finite_float(output: Any, what: str) -> None:
    """A candidate forward output that is not a finite float tensor is a CONTRACT failure (surfaced as
    a candidate RUN_ERR by the worker), not a silently-wrong statistic. Checks: is a torch.Tensor, is
    floating, and contains no NaN/Inf. Applied before every logit reduction."""
    import torch

    if not isinstance(output, torch.Tensor):
        raise ValueError(
            f"{what}: expected a torch.Tensor, got {type(output).__name__}"
        )
    if not torch.is_floating_point(output):
        raise ValueError(
            f"{what}: expected a floating tensor, got dtype {output.dtype}"
        )
    if not bool(torch.isfinite(output).all()):
        raise ValueError(f"{what}: contains NaN/Inf (not a valid forward output)")


def reduction_kind(family: str) -> str:
    """The reduction kind for an L3 family, or raise :class:`UnknownL3Family` (fail-closed)."""
    try:
        return _FAMILY_KIND[family]
    except KeyError as exc:
        raise UnknownL3Family(
            f"no output reducer for L3 family {family!r}; every declared L3 family must have one "
            "(fail-closed — refusing to ship raw logits / fall back to in-process)"
        ) from exc


# --------------------------------------------------------------------------- #
# The reductions (label-free; delegate to eval_tasks so the statistic matches   #
# the in-process scorer exactly).                                              #
# --------------------------------------------------------------------------- #
def _reduce_cont_logprob(output: Any, *, rows: list[dict[str, Any]]) -> Any:
    """MC: for each packed row ``i`` (metadata ``{whole_ids, ctx_len, cont_len}`` — all
    INPUT-side, no gold), the summed continuation log-prob under the candidate's logits[i]. Returns a
    1-D fp32 tensor of per-row scalars. Uses ``eval_tasks._summed_cont_logprob`` verbatim."""
    import torch

    _validate_finite_float(output, "token logits")
    if rows and all(
        type(row) is dict and set(row) == {"label_token_ids", "expected_vocab_size"}
        for row in rows
    ):
        if output.dim() != 3 or output.shape[0] != len(rows) or output.shape[1] != 1:
            raise ValueError(
                "label likelihood output must be last-position logits [B,1,V]"
            )
        scores = output[:, 0, :].to(torch.float32).log_softmax(dim=-1)
        reduced = []
        for index, row in enumerate(rows):
            if int(output.shape[-1]) != int(row["expected_vocab_size"]):
                raise ValueError("label likelihood output vocabulary differs")
            token_ids = row["label_token_ids"]
            if (
                type(token_ids) is not list
                or not token_ids
                or any(
                    type(token) is not int or isinstance(token, bool)
                    for token in token_ids
                )
                or any(
                    token < 0 or token >= int(scores.shape[-1]) for token in token_ids
                )
            ):
                raise ValueError("label likelihood token ids are invalid")
            reduced.append(scores[index, token_ids])
        return torch.stack(reduced).detach().to("cpu")

    from kacobench.evaluation.l3.eval_tasks import _summed_cont_logprob

    scores = [
        _summed_cont_logprob(
            output[i], r["whole_ids"], int(r["ctx_len"]), int(r["cont_len"])
        )
        for i, r in enumerate(rows)
    ]
    return torch.tensor(scores, dtype=torch.float32)


def _reduce_generated_ids(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """generation: forward() returns generated token ids ``[b, prompt+new]``. STRICTLY validate the
    candidate output is an ALREADY-INTEGER 2-D tensor with non-empty dims and non-negative ids — do NOT
    silently cast an arbitrary float tensor to long (that would let a candidate return float garbage that
    rounds to plausible ids, or hide a non-id output). A ``.sequences`` (HF GenerateOutput) is unwrapped.
    This reducer guarantees that the wire statistic contains well-formed integer ids on CPU."""
    import torch

    t = output.sequences if hasattr(output, "sequences") else output
    if not isinstance(t, torch.Tensor):
        raise ValueError(
            f"generation output must be a torch.Tensor (or have .sequences), got "
            f"{type(t).__name__}"
        )
    if t.dim() != 2:
        raise ValueError(
            f"generation output must be 2-D [b, prompt+new], got shape {tuple(t.shape)}"
        )
    if t.shape[0] == 0 or t.shape[1] == 0:
        raise ValueError(f"generation output has an empty dimension: {tuple(t.shape)}")
    if t.dtype not in (torch.int16, torch.int32, torch.int64, torch.long, torch.uint8):
        raise ValueError(
            f"generation output must be an INTEGER id tensor, got dtype {t.dtype} "
            "(refusing to cast a float tensor to token ids)"
        )
    t = t.detach().to(torch.long).to("cpu")
    if bool((t < 0).any()):
        raise ValueError("generation output contains negative token ids")
    return t


def _reduce_rgb_image(output: Any, *, rows: list[dict[str, Any]] | None = None) -> Any:
    """Bounded primitive V5 carrier: one exact RGB uint8 image."""
    del rows
    import torch

    if (
        type(output) is not torch.Tensor
        or output.dtype is not torch.uint8
        or output.layout is not torch.strided
        or tuple(output.shape) != (1, 512, 512, 3)
        or not output.is_contiguous()
    ):
        raise ValueError("diffusion output must be contiguous uint8 [1,512,512,3]")
    return output.detach().to("cpu")


def _reduce_waveform(output: Any, *, rows: list[dict[str, Any]] | None = None) -> Any:
    import torch

    expected = rows[0] if type(rows) is list and len(rows) == 1 else None
    if expected != {"expected_batch": 1, "max_samples": 4_800_000}:
        raise ValueError("speech waveform reducer requires exact public bounds")
    if (
        type(output) is not torch.Tensor
        or not output.dtype.is_floating_point
        or output.layout is not torch.strided
        or output.dim() != 2
        or output.shape[0] != 1
        or not 1 <= output.shape[1] <= 4_800_000
        or not output.is_contiguous()
        or not bool(torch.isfinite(output).all())
        or bool((output.abs() > 1).any())
    ):
        raise ValueError("speech carrier must be finite bounded floating [1,T]")
    return output.detach().to(device="cpu", dtype=torch.float32).contiguous()


def _reduce_bounded_utf8(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    import torch

    expected = rows[0] if type(rows) is list and len(rows) == 1 else None
    if expected != {"max_bytes": 2_000_000}:
        raise ValueError("document UTF-8 reducer requires exact public byte bound")
    if (
        type(output) is not torch.Tensor
        or output.dtype is not torch.uint8
        or output.layout is not torch.strided
        or output.dim() != 1
        or not 1 <= output.numel() <= 2_000_000
        or not output.is_contiguous()
    ):
        raise ValueError("document carrier must be bounded contiguous uint8")
    clean = output.detach().to("cpu").contiguous()
    try:
        bytes(clean.tolist()).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("document carrier must contain valid UTF-8") from exc
    return clean


def _single_exact_metadata_row(
    rows: list[dict[str, Any]] | None, expected_keys: set[str], *, kind: str
) -> dict[str, Any]:
    if (
        type(rows) is not list
        or len(rows) != 1
        or type(rows[0]) is not dict
        or set(rows[0]) != expected_keys
    ):
        raise ValueError(
            f"{kind} reducer requires one exact metadata row {sorted(expected_keys)}"
        )
    return rows[0]


def _reduce_embedding_rows(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """Return canonical finite CPU-float64 unit embeddings, never raw hidden states."""
    import torch

    meta = _single_exact_metadata_row(
        rows, {"expected_batch", "embedding_dim"}, kind="embedding"
    )
    expected_batch = meta["expected_batch"]
    embedding_dim = meta["embedding_dim"]
    if (
        type(expected_batch) is not int
        or isinstance(expected_batch, bool)
        or type(embedding_dim) is not int
        or isinstance(embedding_dim, bool)
        or expected_batch <= 0
        or embedding_dim <= 0
    ):
        raise ValueError("embedding reducer geometry must use positive exact ints")
    if type(output) is not torch.Tensor or object.__getattribute__(output, "__dict__"):
        raise ValueError("embedding output must be an attribute-free base torch.Tensor")
    if (
        output.layout is not torch.strided
        or not output.is_floating_point()
        or output.is_complex()
    ):
        raise ValueError("embedding output must be a real dense floating tensor")
    if tuple(output.shape) != (expected_batch, embedding_dim):
        raise ValueError(
            f"embedding output shape {tuple(output.shape)} != {(expected_batch, embedding_dim)}"
        )
    work = output.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(work).all()):
        raise ValueError("embedding output contains NaN/Inf")
    scale = work.abs().amax(dim=1, keepdim=True)
    if bool((scale == 0).any()):
        raise ValueError("embedding output contains a zero row")
    scaled = work / scale
    norms = torch.linalg.vector_norm(scaled, ord=2, dim=1, keepdim=True)
    if bool((norms <= 1e-12).any()) or not bool(torch.isfinite(norms).all()):
        raise ValueError("embedding output contains a degenerate row")
    return (scaled / norms).contiguous()


def _reduce_pair_scores(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """Return one finite CPU-float64 scalar per frozen query/document pair."""
    import torch

    meta = _single_exact_metadata_row(rows, {"expected_batch"}, kind="pair score")
    expected_batch = meta["expected_batch"]
    if (
        type(expected_batch) is not int
        or isinstance(expected_batch, bool)
        or expected_batch <= 0
    ):
        raise ValueError("pair-score expected_batch must be a positive exact int")
    if type(output) is not torch.Tensor or object.__getattribute__(output, "__dict__"):
        raise ValueError("pair scores must be an attribute-free base torch.Tensor")
    if (
        output.layout is not torch.strided
        or not output.is_floating_point()
        or output.is_complex()
    ):
        raise ValueError("pair scores must be a real dense floating tensor")
    if tuple(output.shape) not in {(expected_batch,), (expected_batch, 1)}:
        raise ValueError(
            f"pair score output must be [{expected_batch}] or [{expected_batch},1]"
        )
    scores = (
        output.detach().reshape(-1).to(device="cpu", dtype=torch.float64).contiguous()
    )
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("pair scores contain NaN/Inf")
    return scores


def _reduce_graph_scalars(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """One finite HOMO--LUMO prediction per graph; references remain evaluator-side."""
    import torch

    if (
        type(rows) is not list
        or len(rows) != 1
        or type(rows[0]) is not dict
        or set(rows[0]) != {"expected_batch"}
        or type(rows[0]["expected_batch"]) is not int
    ):
        raise ValueError("graph reducer requires one exact expected_batch metadata row")
    batch = rows[0]["expected_batch"]
    if not 1 <= batch <= 8:
        raise ValueError("graph reducer batch is outside [1,8]")
    if (
        type(output) is not torch.Tensor
        or output.layout is not torch.strided
        or not output.is_floating_point()
        or output.is_complex()
        or tuple(output.shape) != (batch,)
    ):
        raise ValueError(f"graph output must be a dense floating [{batch}] tensor")
    values = output.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("graph output contains NaN/Inf")
    return values


def _reduce_mattergen_heads(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """Return only the three public denoiser heads; reference tensors stay trusted."""
    import torch

    if type(rows) is not list or len(rows) != 1 or type(rows[0]) is not dict:
        raise ValueError("MatterGen reducer requires one public geometry row")
    meta = rows[0]
    if set(meta) != {"num_nodes", "batch_size", "atom_logits"}:
        raise ValueError("MatterGen reducer geometry fields differ")
    nodes, batch_size, atom_logits = (
        meta["num_nodes"],
        meta["batch_size"],
        meta["atom_logits"],
    )
    if (
        type(nodes) is not int
        or not 1 <= nodes <= 4096
        or batch_size != 8
        or atom_logits != 101
        or not isinstance(output, dict)
        or set(output) != {"pos", "cell", "atomic_numbers"}
    ):
        raise ValueError("MatterGen reducer output geometry differs")
    shapes = {
        "pos": (nodes, 3),
        "cell": (batch_size, 3, 3),
        "atomic_numbers": (nodes, atom_logits),
    }
    values = {}
    for name in ("pos", "cell", "atomic_numbers"):
        tensor = output[name]
        if (
            type(tensor) is not torch.Tensor
            or tensor.dtype is not torch.float32
            or tensor.layout is not torch.strided
            or tuple(tensor.shape) != shapes[name]
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError(f"MatterGen reducer rejected {name}")
        values[name] = tensor.detach().to(device="cpu").contiguous()
    return values


def _reduce_whisper_ids(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """Return only strict bounded generated ids; every bound is public model geometry."""
    meta = _single_exact_metadata_row(
        rows, {"expected_batch", "max_tokens", "vocab_size"}, kind="Whisper ids"
    )
    if any(type(meta[key]) is not int or isinstance(meta[key], bool) for key in meta):
        raise ValueError("Whisper id geometry must use exact integers")
    from kacobench.evaluation.l3.whisper_asr_formal import (
        validate_whisper_generated_ids,
    )

    return validate_whisper_generated_ids(
        output,
        expected_batch=meta["expected_batch"],
        max_tokens=meta["max_tokens"],
        vocab_size=meta["vocab_size"],
    )


def _reduce_protein_scores(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """Return only per-mutation model scores; ProteinGym fitness never crosses."""
    meta = _single_exact_metadata_row(
        rows, {"expected_variants"}, kind="protein DMS scores"
    )
    expected = meta["expected_variants"]
    if (
        type(expected) is not int
        or isinstance(expected, bool)
        or not 1 <= expected <= 10_000
    ):
        raise ValueError("protein DMS expected_variants is outside [1,10000]")
    from kacobench.evaluation.l3.protein_formal import _finite_scores

    return _finite_scores(output, expected)


def _reduce_frozen_weather(
    output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """Return only +6h/+24h predictions; targets and normalization stay trusted."""
    from kacobench.evaluation.l3.prithvi_wxc_formal import (
        HORIZON_HOURS,
        OUTPUT_SHAPE,
        validate_weather_forecast,
    )

    expected = [{"horizons": list(HORIZON_HOURS), "output_shape": list(OUTPUT_SHAPE)}]
    if rows != expected:
        raise ValueError(
            "Prithvi-WxC reducer requires the exact public output geometry"
        )
    return validate_weather_forecast(output)


def _reduce_label_map(output: Any, *, rows: list[dict[str, Any]] | None = None) -> Any:
    """Validate an already-postprocessed ADE20K label map.

    Postprocessing belongs to V3's measured phase, so unlike the generic
    segmentation reducer this function never accepts logits or performs argmax.
    """
    import torch

    expected = rows[0] if type(rows) is list and len(rows) == 1 else None
    if (
        type(expected) is not dict
        or set(expected) != {"expected_batch", "target_size", "num_classes"}
        or expected["expected_batch"] != 1
        or expected["num_classes"] != 150
        or type(expected["target_size"]) is not list
        or len(expected["target_size"]) != 2
    ):
        raise ValueError("frozen segmentation reducer requires exact public geometry")
    height, width = (int(value) for value in expected["target_size"])
    if (
        type(output) is not torch.Tensor
        or output.dtype not in {torch.int32, torch.int64, torch.uint8}
        or output.layout is not torch.strided
        or tuple(output.shape) != (1, height, width)
        or not output.is_contiguous()
        or bool((output < 0).any())
        or bool((output >= 150).any())
    ):
        raise ValueError(
            "frozen segmentation output must be integer [1,H,W] labels 0..149"
        )
    return output.detach().to(device="cpu", dtype=torch.int32)


def _reduce_yolox_wire(output: Any, *, rows: list[dict[str, Any]] | None = None) -> Any:
    import torch

    if rows != [{"expected_batch": 1}]:
        raise ValueError("YOLOX reducer requires exact expected_batch metadata")
    if (
        type(output) is not torch.Tensor
        or output.dtype is not torch.float32
        or output.layout is not torch.strided
        or output.dim() != 3
        or output.shape[0] != 1
        or output.shape[2] != 6
        or not 0 <= output.shape[1] <= 100
        or not output.is_contiguous()
    ):
        raise ValueError("YOLOX carrier must be contiguous float32 [1,Q<=100,6]")
    clean = output.detach().to("cpu").contiguous()
    if not bool(torch.isfinite(clean).all()):
        raise ValueError("YOLOX carrier contains NaN/Inf")
    boxes, scores, labels = clean[..., :4], clean[..., 4], clean[..., 5]
    if bool((boxes < 0).any()) or bool((boxes > 1).any()):
        raise ValueError("YOLOX normalized boxes lie outside [0,1]")
    if int(boxes.shape[1]) and bool(((boxes[..., 2:] - boxes[..., :2]) <= 0).any()):
        raise ValueError("YOLOX boxes require positive extent")
    if bool((scores < 0).any()) or bool((scores > 1).any()):
        raise ValueError("YOLOX scores lie outside [0,1]")
    if (
        not torch.equal(labels, labels.round())
        or bool((labels < 0).any())
        or bool((labels >= 80).any())
    ):
        raise ValueError("YOLOX class indices must be integers in [0,80)")
    return clean


_KIND_FN: dict[str, Callable[..., Any]] = {
    _KIND_CONT_LOGPROB: _reduce_cont_logprob,
    _KIND_GENERATED_IDS: _reduce_generated_ids,
    _KIND_EMBEDDING_ROWS: _reduce_embedding_rows,
    _KIND_PAIR_SCORES: _reduce_pair_scores,
    _KIND_GRAPH_SCALARS: _reduce_graph_scalars,
    _KIND_WHISPER_IDS: _reduce_whisper_ids,
    _KIND_PROTEIN_SCORES: _reduce_protein_scores,
    _KIND_MATTERGEN_HEADS: _reduce_mattergen_heads,
    _KIND_FROZEN_WEATHER: _reduce_frozen_weather,
    _KIND_LABEL_MAP: _reduce_label_map,
    _KIND_YOLOX_WIRE: _reduce_yolox_wire,
    _KIND_RGB_IMAGE: _reduce_rgb_image,
    _KIND_WAVEFORM: _reduce_waveform,
    _KIND_UTF8: _reduce_bounded_utf8,
}


def _fingerprint_indices(n: int, k: int) -> Any:
    import torch

    return torch.linspace(0, n - 1, k, dtype=torch.float64).round().to(torch.long)


def fingerprint_output(output: Any, *, k: int = 64) -> Any:
    """Compact, deterministic, LABEL-FREE fingerprint of a candidate forward output — the statistic a
    TIMED run returns (latency runs feed the model a random anti-memoization batch with NO continuation
    structure, so the accuracy reducers, which need per-row ctx_len/cont_len or gold-side metadata, do
    not apply). Family-agnostic so ONE timed path serves every family:

      * unwrap a generation ``.sequences`` if present, else use the tensor directly;
      * flatten to fp32 on CPU and return ``k`` evenly-strided samples (or the whole thing if smaller).

    Used for (a) the latency measurement itself (the value is discarded, only ``elapsed_ms`` matters)
    and (b) leg-2 timed-output verification: the evaluator computes the SAME fingerprint on its
    in-process baseline timed output at the same seed and compares — a candidate returning garbage or a
    cached value on the never-otherwise-checked timed calls diverges. It is the candidate's OWN output,
    so shipping it leaks nothing about the labels/reference."""
    import torch

    if hasattr(output, "start_logits") and hasattr(output, "end_logits"):
        t = torch.stack((output.start_logits, output.end_logits), dim=1)
    else:
        t = output.sequences if hasattr(output, "sequences") else output
    if not isinstance(t, torch.Tensor):
        raise ValueError(
            f"timed forward output must be a torch.Tensor (or have .sequences), got "
            f"{type(t).__name__}"
        )
    flat = t.detach().reshape(-1).to(torch.float32).to("cpu")
    n = int(flat.numel())
    if n == 0:
        raise ValueError("timed forward output is empty")
    if n <= k:
        return flat
    # float32 linspace can round the last coordinate up to ``n`` once a
    # legitimate dense output exceeds 2**24 elements (for example weather
    # grids).  Build coordinates in float64 so every sampled index stays in
    # the exact closed interval [0, n-1].
    idx = _fingerprint_indices(n, k)
    return flat[idx]


def reduce_output(
    family: str, output: Any, *, rows: list[dict[str, Any]] | None = None
) -> Any:
    """Reduce a candidate forward output to the wire statistic for ``family`` (fail-closed on unknown).
    ``rows`` carries the per-packed-row INPUT-side metadata the cont-logprob / greedy-match reductions
    need (``whole_ids``/``ctx_len``/``cont_len``); it is None for the argmax/logits/ids kinds."""
    kind = reduction_kind(family)
    fn = _KIND_FN[kind]
    if kind == _KIND_CONT_LOGPROB:
        if not rows:
            raise ValueError(
                f"reduction kind {kind!r} for family {family!r} requires per-row metadata"
            )
        return fn(output, rows=rows)
    return fn(output, rows=rows)


__all__ = ["reduce_output", "reduction_kind", "fingerprint_output", "UnknownL3Family"]
