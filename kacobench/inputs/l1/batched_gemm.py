# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Materialize the frozen KACo L1 ``batched_gemm`` attention inputs.

The public operation is a per-head batched matmul: query-key scores ``S = Q @ K^T``
and probability-value context ``O = P @ V``.  This module never imports a model
implementation or loads a checkpoint; pinned L3 artifacts supply shape/dtype
provenance and the code directly generates the public operands.

All ten inputs are ``READY``.  Each binds an audited nearest-rank
(``ceil(q*N)``, 1-based) sequence-length statistic under its pinned checkpoint
tokenizer and frozen dataset leaf:

* Mistral-7B grouped-query attention (``MM-B02``/``B04``/``B08``/``B10``) reuses
  the audited frozen GSM8K token-count p10/p90 ``1010/1068`` shared with
  ``dense_gemm``.
* GPT-Neo-2.7B multi-head attention (``MM-B01``/``B07``) uses all effective
  unpadded ARC-Challenge test context+choice loglikelihood invocations
  (4687 packed sequences, p10/p90 ``20/60``) and the formal FP32 recipe.
* Qwen-1.8B multi-head attention (``MM-B03``/``B09``) uses the 512-row
  stratified CNN/DailyMail prompt lengths (p10/p90 ``400/1454``).
* EXAONE-4.0-1.2B QK-norm grouped-query attention (``MM-B05``/``B06``) uses the
  164-row official HumanEval prompt lengths (p10/p90 ``81/250``).

Multi-head attention is the degenerate grouped-query case ``Hq == Hkv`` (group
size 1); the compact-Hkv storage and query-to-KV map apply uniformly.  The
public product is always ``Q @ K^T`` / ``P @ V`` at the tensor boundary; RoPE,
the ``1/sqrt(d)`` scale, causal mask, softmax, and the learned EXAONE QK-norm
gamma are outside this boundary and are not synthesized.

This module is limited to the question's manifest, direct input generator, and
generator contracts.  All random components use independently derived seeds so
generator output is insensitive to unrelated draw order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

import torch

from kacobench.inputs.l1 import _common
from kacobench.inputs.l1._common import rand as _rand, randn as _randn


# Instance counts are a batched_gemm materialization decision, not a global rule;
# the total is intentionally not fixed at eight.
# Every READY input carries a p10/p90 shape pair.
# Audited frozen sequence-length provenance per READY input.  Each row binds the
# checkpoint plus the ONE dataset-leaf statistic that pins its attention length;
# the leaf SHA fingerprint and ordered nearest-rank SHA are committed evidence,
# never recomputed here.  Multi-head scenes carry Hq == Hkv (group size 1).
_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
# Scoring-owned blocks that must NOT appear in this materialization-only artifact.


class BatchedGemmContractError(ValueError):
    """The batched_gemm manifest, materialized input, or coordinate violates contract."""


@dataclass(frozen=True)
class BatchedGemmInstance:
    """One evaluator-owned numerical reroll of a public batched attention product.

    ``left`` carries all ``Hq`` query heads; ``right_physical`` carries only the
    ``Hkv`` physical key/value heads.  Each group of ``Hq / Hkv`` query heads
    shares one physical right head (grouped-query attention); multi-head
    attention is the degenerate ``Hq == Hkv`` case.
    """

    input_id: str
    shape_id: str
    sample_index: int
    product: str
    hq: int
    hkv: int
    left: torch.Tensor
    right_physical: torch.Tensor

    @property
    def group_size(self) -> int:
        return self.hq // self.hkv

    def query_to_kv_head(self) -> torch.Tensor:
        """Return the explicit grouped-query address map without replicating K/V."""

        return (
            torch.arange(self.hq, device=self.right_physical.device) // self.group_size
        )

    def logical_right_view(self) -> torch.Tensor:
        """Index the compact Hkv storage by the public query-to-KV head map."""

        return self.right_physical.index_select(0, self.query_to_kv_head())


_require = partial(_common.require, error=BatchedGemmContractError)


_input_row = partial(
    _common.input_row, error=BatchedGemmContractError, label="batched_gemm input_id"
)


_shape_row = partial(_common.shape_row, error=BatchedGemmContractError)


# Public per-module name; raises this module's contract error.
derive_component_seed = partial(
    _common.derive_component_seed, error=BatchedGemmContractError
)


def _query_heavy_tail(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    """Signed, zero-centered query rows with a heavy magnitude tail (SparQ)."""

    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["operand_left"]
    dims = (int(shape["hq"]), int(shape["m"]), int(shape["d"]))
    core = _randn(
        dims,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "query/core"
        ),
    )
    tail = float(params["tail_scale"]) * _randn(
        dims,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "query/tail"
        ),
    )
    mask = _rand(
        dims,
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "query/mask"
        ),
    ) < float(params["tail_probability"])
    return torch.where(mask, tail, core)


def _key_outlier_channels(input_id: str, requested: int, d: int) -> int:
    """Dimension-reduced contract tests may shrink D below the scoring outlier count."""

    if requested >= d:
        return max(1, d // 16)
    return requested


def _key_persistent_channels(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    """Physical Hkv key heads with per-head persistent channel outliers (KIVI)."""

    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["operand_right"]
    hkv, seq_len, d = int(shape["hkv"]), int(shape["l"]), int(shape["d"])
    innovations = _randn(
        (hkv, seq_len, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "key/innovations"
        ),
    )
    outlier_count = _key_outlier_channels(input_id, int(params["outlier_channels"]), d)
    # Per physical head, pick a persistent channel set that is constant over the
    # whole key sequence, then amplify it.  Ranks give an order-independent draw.
    ranks = _rand(
        (hkv, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "key/outlier_channels"
        ),
    )
    indices = ranks.argsort(dim=-1)[:, :outlier_count]
    gain_min, gain_max = (
        float(params["outlier_gain_min"]),
        float(params["outlier_gain_max"]),
    )
    gains = gain_min + (gain_max - gain_min) * _rand(
        (hkv, outlier_count),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "key/outlier_gains"
        ),
    )
    channel_gain = torch.ones((hkv, d), dtype=torch.float32)
    channel_gain.scatter_(1, indices, gains)
    return innovations * channel_gain.unsqueeze(1)


def _causal_softmax_probabilities(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    """Generate P through scaled QK scores, causal masking, and softmax.

    Q owns Hq heads.  K remains physically compact at Hkv heads and is addressed
    by the same grouped-query head map as the public V operand.  Query row ``i``
    sits at absolute position ``L - M + i`` and may attend to keys
    ``0 .. L - M + i``.
    """

    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["operand_left"]["score_generator"]
    hq, hkv, m, seq_len, d = (
        int(shape["hq"]),
        int(shape["hkv"]),
        int(shape["m"]),
        int(shape["l"]),
        int(shape["d"]),
    )
    _require(
        seq_len >= m,
        f"{input_id}/{shape_id}: key/value length must be at least the query length",
    )

    q_core = _randn(
        (hq, m, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "prob/q/core"
        ),
    )
    q_tail = float(params["query_tail_scale"]) * _randn(
        (hq, m, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "prob/q/tail"
        ),
    )
    q_mask = _rand(
        (hq, m, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "prob/q/mask"
        ),
    ) < float(params["query_tail_probability"])
    q = torch.where(q_mask, q_tail, q_core)

    k = _randn(
        (hkv, seq_len, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "prob/k/innovations"
        ),
    )
    outlier_count = _key_outlier_channels(
        input_id, int(params["key_outlier_channels"]), d
    )
    channel_ranks = _rand(
        (hkv, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "prob/k/outlier_channels"
        ),
    )
    channel_indices = channel_ranks.argsort(dim=-1)[:, :outlier_count]
    gain_min = float(params["key_outlier_gain_min"])
    gain_max = float(params["key_outlier_gain_max"])
    gains = gain_min + (gain_max - gain_min) * _rand(
        (hkv, outlier_count),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "prob/k/outlier_gains"
        ),
    )
    channel_gain = torch.ones((hkv, d), dtype=torch.float32)
    channel_gain.scatter_(1, channel_indices, gains)
    k = k * channel_gain.unsqueeze(1)

    query_to_kv = torch.arange(hq) // (hq // hkv)
    logical_k = k.index_select(0, query_to_kv)
    logits = torch.bmm(q, logical_k.transpose(1, 2)) / math.sqrt(d)
    row = torch.arange(m).unsqueeze(1)
    col = torch.arange(seq_len).unsqueeze(0)
    valid = col <= (seq_len - m + row)
    logits = logits.masked_fill(~valid.unsqueeze(0), float("-inf"))
    return torch.softmax(logits, dim=-1)


def _value_signed_dense(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> torch.Tensor:
    """Physical Hkv value heads: signed, zero-centered, no persistent outlier (KIVI)."""

    input_id, shape_id = profile["input_id"], shape["shape_id"]
    params = profile["operand_right"]
    hkv, seq_len, d = int(shape["hkv"]), int(shape["l"]), int(shape["d"])
    return float(params["std"]) * _randn(
        (hkv, seq_len, d),
        derive_component_seed(
            master_seed, input_id, shape_id, sample_index, "value/innovations"
        ),
    )


def _unit_affine_rmsnorm(value: torch.Tensor, eps: float) -> torch.Tensor:
    """Materialize the declared QK-normalized boundary without checkpoint gamma.

    EXAONE supplies the per-head-row RMSNorm property. The exact learned affine
    is checkpoint-owned, so the benchmark explicitly chooses unit affine while
    preserving the public normalization invariant.
    """

    return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)


def _generate_operands(
    profile: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    master_seed: int,
    sample_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if profile["product"] == "qk_scores":
        left = _query_heavy_tail(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
        right = _key_persistent_channels(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
        normalization = profile.get("boundary_normalization")
        if normalization is not None:
            eps = float(normalization["eps"])
            left = _unit_affine_rmsnorm(left, eps)
            right = _unit_affine_rmsnorm(right, eps)
    else:
        left = _causal_softmax_probabilities(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
        right = _value_signed_dense(
            profile, shape, master_seed=master_seed, sample_index=sample_index
        )
    return left, right


def materialize_instance(
    manifest: Mapping[str, Any],
    input_id: str,
    shape_id: str,
    sample_index: int,
    *,
    master_seed: int,
    device: str | torch.device = "cpu",
    shape_override: Mapping[str, int] | None = None,
) -> BatchedGemmInstance:
    """Generate public left/right operands and place them on the target device.

    ``shape_override`` exists only for dimension-reduced contract/CPU tests and
    merges over the manifest shape.  BLOCKED inputs have no executable
    generator and raise.
    """

    profile = _input_row(manifest, input_id)
    _require(
        profile["materialization_status"] == "READY",
        f"{input_id}: BLOCKED input has no executable generator",
    )
    original = _shape_row(profile, shape_id)
    _require(
        0 <= sample_index < original["numeric_samples"],
        f"{input_id}/{shape_id}: sample index out of range",
    )
    if shape_override is None:
        shape: Mapping[str, Any] = original
    else:
        _require(
            type(shape_override) in (dict,), "shape_override must be a mapping of dims"
        )
        merged = dict(original)
        for key, value in shape_override.items():
            _require(
                key in ("hq", "hkv", "m", "l", "d"), f"unknown shape_override dim {key}"
            )
            _require(
                type(value) is int and value > 0,
                f"shape_override {key} must be a positive int",
            )
            merged[key] = value
        _require(
            merged["hq"] % merged["hkv"] == 0,
            "shape_override Hq must be a multiple of Hkv",
        )
        shape = merged

    left, right = _generate_operands(
        profile, shape, master_seed=master_seed, sample_index=sample_index
    )
    dtype = _DTYPES[profile["dtype"]]
    target = torch.device(device)
    left = left.to(dtype=dtype).contiguous().to(device=target)
    right = right.to(dtype=dtype).contiguous().to(device=target)
    instance = BatchedGemmInstance(
        input_id=input_id,
        shape_id=shape_id,
        sample_index=sample_index,
        product=profile["product"],
        hq=int(shape["hq"]),
        hkv=int(shape["hkv"]),
        left=left,
        right_physical=right,
    )
    _require(
        tuple(instance.left.shape[0:1]) == (int(shape["hq"]),),
        f"{input_id}/{shape_id}: left head count mismatch",
    )
    _require(
        tuple(instance.right_physical.shape)
        == (int(shape["hkv"]), int(shape["l"]), int(shape["d"])),
        f"{input_id}/{shape_id}: physical right shape mismatch",
    )
    _require(
        torch.isfinite(instance.left).all().item()
        and torch.isfinite(instance.right_physical).all().item(),
        f"{input_id}/{shape_id}: nonfinite generated operand",
    )
    return instance
