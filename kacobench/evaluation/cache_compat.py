# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""cache_compat — version-agnostic KV-cache snapshot/rebuild for L3 Transformer decode phases.

The benchmark runs on two ``transformers`` major versions (the main environment pins 5.12.1, the
Transformers 4.46 environment pins 4.46.3; pyproject allows ``>=4.40,<5.14``), and the legacy
KV-cache bridge changed across them:

  * transformers **4.x** exposed ``DynamicCache.to_legacy_cache()`` / ``DynamicCache.from_legacy_cache()``
    — a round-trip through a tuple-of-tuples of per-layer ``(key, value)`` tensors.
  * transformers **5.x** REMOVED both methods. A cache now stores its tensors on ``cache.layers[i].keys``
    / ``.values``, and a fresh cache is built from per-layer ``(k, v)`` tuples via the constructor's
    ``ddp_cache_data`` argument (``DynamicCache(ddp_cache_data=iter([(k, v), ...]))``).

Official decode snapshots are tagged :class:`OfficialTransformerCacheSnapshot` objects; each timed
decode step rebuilds a fresh cache from the immutable snapshot (:func:`rebuild_kv_cache` for dense
K/V), so the live module never grows its cache in place across repeated timed calls. The module is
importable without torch at module load (the heavy import is local to each call).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MAX_OFFICIAL_CACHE_LAYERS = 128
MAX_OFFICIAL_CACHE_BYTES = 256 << 20
# Qwen-1.8B's 24-layer BF16 cache at its configured 8192-token context is
# 1.5 GiB, before the 256-token CNN/DM continuation. Keep a bounded allowance
# for this adapter only; each tensor still crosses in a <=256 MiB IPC frame.
MAX_QWEN_LEGACY_CACHE_BYTES = 2 << 30


@dataclass(frozen=True)
class OfficialTransformerCacheSnapshot:
    """Frozen state plus the adapter required to reconstruct the official cache ABI.

    New Transformer phase cases use this tagged contract instead of assuming that every
    checkpoint accepts :class:`transformers.DynamicCache`.  ``legacy_tuple`` is rebuilt as
    the tuple returned by older official forwards; ``dynamic_cache`` is rebuilt through the
    installed Transformers cache API; and Granite's heterogeneous cache retains its existing
    dedicated adapter.  Unknown/custom layouts fail closed at snapshot time.
    """

    adapter: str
    payload: tuple


def snapshot_official_transformer_cache(
    cache: Any, module: Any
) -> OfficialTransformerCacheSnapshot:
    """Snapshot the exact state kind returned by an official causal-LM forward."""
    model_type = getattr(getattr(module, "config", None), "model_type", None)
    if model_type == "granitemoehybrid":
        return OfficialTransformerCacheSnapshot(
            "granite_hybrid", snapshot_granite_hybrid_cache(cache)
        )
    if model_type == "qwen3_5_text":
        return OfficialTransformerCacheSnapshot(
            "qwen3_5_hybrid", _snapshot_hybrid_attention_cache(cache, label="Qwen3.5")
        )
    if model_type == "qwen" and isinstance(cache, (tuple, list)):
        # Pinned Qwen-1.8B remote code stores dense K/V as
        # [batch, sequence, heads, head_dim], unlike the conventional
        # [batch, heads, sequence, head_dim] legacy tuple.
        layers = tuple((layer[0], layer[1]) for layer in cache)
        if not layers:
            raise TypeError("official Qwen legacy cache is empty")
        return OfficialTransformerCacheSnapshot("qwen_legacy_tuple", layers)
    if isinstance(cache, (tuple, list)):
        layers = tuple((layer[0], layer[1]) for layer in cache)
        if not layers:
            raise TypeError("official legacy cache is empty")
        return OfficialTransformerCacheSnapshot("legacy_tuple", layers)
    to_legacy = getattr(cache, "to_legacy_cache", None)
    if callable(to_legacy):
        layers = tuple((layer[0], layer[1]) for layer in to_legacy())
        if not layers:
            raise TypeError("official DynamicCache snapshot is empty")
        return OfficialTransformerCacheSnapshot("dynamic_cache", layers)
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (tuple, list)) and layers:
        pairs = []
        for index, layer in enumerate(layers):
            keys, values = getattr(layer, "keys", None), getattr(layer, "values", None)
            if keys is None or values is None:
                raise TypeError(
                    "unsupported official Transformer cache layer "
                    f"{index}: {type(layer).__name__}"
                )
            pairs.append((keys, values))
        return OfficialTransformerCacheSnapshot("dynamic_cache", tuple(pairs))
    raise TypeError(
        "unsupported official Transformer cache object: "
        f"{type(cache).__module__}.{type(cache).__name__}"
    )


def rebuild_official_transformer_cache(
    snapshot: OfficialTransformerCacheSnapshot, module: Any
) -> Any:
    """Rebuild the official state type selected by the snapshot adapter."""
    if type(snapshot) is not OfficialTransformerCacheSnapshot:
        raise TypeError("official Transformer cache snapshot has the wrong type")
    if snapshot.adapter in {"legacy_tuple", "qwen_legacy_tuple"}:
        return tuple((key.clone(), value.clone()) for key, value in snapshot.payload)
    if snapshot.adapter == "dynamic_cache":
        # Transformers 5 selects checkpoint-specific cache layer classes from the
        # config (for example Mistral's DynamicSlidingWindowLayer).  Rebuilding
        # without the config silently degrades those states to generic
        # DynamicLayer objects, which is not the checkpoint's official ABI.
        return rebuild_kv_cache(snapshot.payload, config=module.config)
    if snapshot.adapter == "granite_hybrid":
        return rebuild_granite_hybrid_cache(snapshot.payload, module.config)
    if snapshot.adapter == "qwen3_5_hybrid":
        return _rebuild_hybrid_attention_cache(
            snapshot.payload, module.config, label="Qwen3.5"
        )
    raise TypeError(f"unknown official Transformer cache adapter {snapshot.adapter!r}")


def official_cache_snapshot_to_tensors(
    snapshot: OfficialTransformerCacheSnapshot,
) -> dict[str, Any]:
    """Flatten a standard official cache snapshot for the no-pickle evaluator/worker wire."""
    if type(snapshot) is not OfficialTransformerCacheSnapshot:
        raise TypeError("official Transformer cache snapshot has the wrong type")
    if snapshot.adapter in {"qwen3_5_hybrid", "granite_hybrid"}:
        tensors: dict[str, Any] = {}
        for index, entry in enumerate(snapshot.payload):
            if (
                type(entry) is not tuple
                or len(entry) != 3
                or entry[0] not in {"kv", "linear"}
            ):
                raise TypeError(f"hybrid cache layer {index} is invalid")
            kind, first, second = entry
            tensors[f"cache_{index:03d}_{kind}_first"] = first
            tensors[f"cache_{index:03d}_{kind}_second"] = second
        if not tensors:
            raise TypeError("hybrid cache snapshot is empty")
        return tensors
    if snapshot.adapter not in {"legacy_tuple", "qwen_legacy_tuple", "dynamic_cache"}:
        raise TypeError(
            f"cache adapter {snapshot.adapter!r} has no generic tensor-only wire contract"
        )
    tensors: dict[str, Any] = {}
    for index, layer in enumerate(snapshot.payload):
        if type(layer) is not tuple or len(layer) != 2:
            raise TypeError(f"cache layer {index} is not an exact key/value pair")
        key, value = layer
        for kind, tensor in (("key", key), ("value", value)):
            if not hasattr(tensor, "detach") or getattr(tensor, "dtype", None) is None:
                raise TypeError(f"cache layer {index} {kind} is not a tensor")
            tensors[f"cache_{index:03d}_{kind}"] = tensor
    if not tensors:
        raise TypeError("official Transformer cache snapshot is empty")
    return tensors


def official_cache_snapshot_from_tensors(
    adapter: str, tensors: dict[str, Any], *, expected_batch: int = 1
) -> OfficialTransformerCacheSnapshot:
    """Validate and rebuild the tagged snapshot metadata from a safetensors dictionary."""
    import torch

    if adapter in {"qwen3_5_hybrid", "granite_hybrid"}:
        return _hybrid_cache_snapshot_from_tensors(
            adapter, tensors, expected_batch=expected_batch
        )
    if (
        adapter not in {"legacy_tuple", "qwen_legacy_tuple", "dynamic_cache"}
        or type(tensors) is not dict
    ):
        raise TypeError("invalid official Transformer cache wire metadata")
    if len(tensors) > 2 * MAX_OFFICIAL_CACHE_LAYERS:
        raise ValueError("official Transformer cache wire has too many tensors")
    parsed = []
    for name in tensors:
        parts = name.split("_")
        if (
            len(parts) != 3
            or parts[0] != "cache"
            or len(parts[1]) != 3
            or not parts[1].isdigit()
            or parts[2] not in {"key", "value"}
        ):
            raise ValueError(
                "official Transformer cache wire contains an invalid tensor key"
            )
        parsed.append(int(parts[1]))
    indices = sorted(set(parsed))
    if indices != list(range(len(indices))) or not indices:
        raise ValueError(
            "official Transformer cache wire layer indices are not contiguous"
        )
    if len(indices) > MAX_OFFICIAL_CACHE_LAYERS:
        raise ValueError("official Transformer cache wire exceeds the layer bound")
    layers = []
    expected = set()
    total_bytes = 0
    byte_limit = (
        MAX_QWEN_LEGACY_CACHE_BYTES
        if adapter == "qwen_legacy_tuple"
        else MAX_OFFICIAL_CACHE_BYTES
    )
    for index in indices:
        key_name = f"cache_{index:03d}_key"
        value_name = f"cache_{index:03d}_value"
        expected.update((key_name, value_name))
        key, value = tensors.get(key_name), tensors.get(value_name)
        if (
            type(key) is not torch.Tensor
            or type(value) is not torch.Tensor
            or not key.dtype.is_floating_point
            or value.dtype != key.dtype
            or key.layout is not torch.strided
            or value.layout is not torch.strided
            or key.shape != value.shape
            or key.dim() < 3
            or key.dim() > 5
            or key.shape[0] != expected_batch
            or key.numel() == 0
            or not key.is_contiguous()
            or not value.is_contiguous()
            or not bool(torch.isfinite(key).all())
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(
                f"official Transformer cache wire layer {index} is invalid"
            )
        total_bytes += int(key.numel() * key.element_size())
        total_bytes += int(value.numel() * value.element_size())
        if total_bytes > byte_limit * expected_batch:
            raise ValueError("official Transformer cache wire exceeds the byte bound")
        layers.append((key, value))
    if set(tensors) != expected:
        raise ValueError(
            "official Transformer cache wire contains unexpected tensor keys"
        )
    return OfficialTransformerCacheSnapshot(adapter, tuple(layers))


def _hybrid_cache_snapshot_from_tensors(
    adapter: str, tensors: dict[str, Any], *, expected_batch: int = 1
) -> OfficialTransformerCacheSnapshot:
    """Validate the dedicated tensor-only wire for a heterogeneous official cache."""
    import torch

    if (
        type(tensors) is not dict
        or not tensors
        or len(tensors) > 2 * MAX_OFFICIAL_CACHE_LAYERS
    ):
        raise ValueError("official hybrid cache wire tensor count is invalid")
    parsed: dict[int, str] = {}
    for name in tensors:
        parts = name.split("_")
        if (
            len(parts) != 4
            or parts[0] != "cache"
            or len(parts[1]) != 3
            or not parts[1].isdigit()
            or parts[2] not in {"kv", "linear"}
            or parts[3] not in {"first", "second"}
        ):
            raise ValueError(
                "official hybrid cache wire contains an invalid tensor key"
            )
        index = int(parts[1])
        if index in parsed and parsed[index] != parts[2]:
            raise ValueError("official hybrid cache layer kind is inconsistent")
        parsed[index] = parts[2]
    indices = sorted(parsed)
    if indices != list(range(len(indices))) or len(indices) > MAX_OFFICIAL_CACHE_LAYERS:
        raise ValueError("official hybrid cache layer indices are invalid")
    payload = []
    expected = set()
    total_bytes = 0
    for index in indices:
        kind = parsed[index]
        first_name = f"cache_{index:03d}_{kind}_first"
        second_name = f"cache_{index:03d}_{kind}_second"
        expected.update((first_name, second_name))
        first, second = tensors.get(first_name), tensors.get(second_name)
        for tensor in (first, second):
            if (
                type(tensor) is not torch.Tensor
                or not tensor.dtype.is_floating_point
                or tensor.layout is not torch.strided
                or tensor.dim() < 2
                or tensor.dim() > 5
                or tensor.shape[0] != expected_batch
                or tensor.numel() == 0
                or not tensor.is_contiguous()
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError(f"official hybrid cache layer {index} is invalid")
            total_bytes += int(tensor.numel() * tensor.element_size())
        if first.dtype != second.dtype:
            raise ValueError(f"official hybrid cache layer {index} dtype differs")
        if total_bytes > MAX_OFFICIAL_CACHE_BYTES * expected_batch:
            raise ValueError("official hybrid cache wire exceeds the byte bound")
        payload.append((kind, first, second))
    if set(tensors) != expected:
        raise ValueError("official hybrid cache wire contains unexpected tensor keys")
    return OfficialTransformerCacheSnapshot(adapter, tuple(payload))


def validate_official_cache_decode_transition(
    before: OfficialTransformerCacheSnapshot,
    after: OfficialTransformerCacheSnapshot,
) -> OfficialTransformerCacheSnapshot:
    """Validate one decode step and retain the input's reconstruction adapter.

    Standard dense K/V can arrive as either a legacy tuple or DynamicCache;
    the container may change without changing the state layout. Custom state
    layouts still require their dedicated adapter. Callers use the returned
    snapshot so the next step rebuilds the model's original cache type.
    """
    if before.adapter != after.adapter and {before.adapter, after.adapter} == {
        "legacy_tuple",
        "dynamic_cache",
    }:
        after = OfficialTransformerCacheSnapshot(before.adapter, after.payload)
    if before.adapter != after.adapter or len(before.payload) != len(after.payload):
        raise ValueError(
            "official Transformer decode changed cache adapter/layer count"
        )
    if before.adapter in {"qwen3_5_hybrid", "granite_hybrid"}:
        for index, (old_entry, new_entry) in enumerate(
            zip(before.payload, after.payload, strict=True)
        ):
            old_kind, old_first, old_second = old_entry
            new_kind, new_first, new_second = new_entry
            if old_kind != new_kind:
                raise ValueError(f"hybrid cache layer {index} changed kind")
            for old, new in ((old_first, new_first), (old_second, new_second)):
                if old.dtype != new.dtype:
                    raise ValueError(f"hybrid cache layer {index} changed dtype")
                if old_kind == "kv":
                    old_shape, new_shape = list(old.shape), list(new.shape)
                    if (
                        old.dim() != new.dim()
                        or old_shape[:-2] != new_shape[:-2]
                        or old_shape[-1] != new_shape[-1]
                        or new_shape[-2] != old_shape[-2] + 1
                    ):
                        raise ValueError(
                            f"hybrid KV layer {index} did not append one token"
                        )
                elif old.shape != new.shape:
                    raise ValueError(f"hybrid recurrent layer {index} changed geometry")
        return after
    sequence_axis = 1 if before.adapter == "qwen_legacy_tuple" else -2
    for index, (old_layer, new_layer) in enumerate(
        zip(before.payload, after.payload, strict=True)
    ):
        for kind, old, new in (
            ("key", old_layer[0], new_layer[0]),
            ("value", old_layer[1], new_layer[1]),
        ):
            if old.dtype != new.dtype or old.dim() != new.dim():
                raise ValueError(
                    f"decode cache layer {index} {kind} changed dtype/rank"
                )
            old_shape, new_shape = list(old.shape), list(new.shape)
            non_sequence_old = (
                old_shape[:sequence_axis] + old_shape[sequence_axis + 1 :]
            )
            non_sequence_new = (
                new_shape[:sequence_axis] + new_shape[sequence_axis + 1 :]
            )
            if non_sequence_old != non_sequence_new:
                raise ValueError(
                    f"decode cache layer {index} {kind} changed non-sequence geometry"
                )
            if new_shape[sequence_axis] != old_shape[sequence_axis] + 1:
                raise ValueError(
                    f"decode cache layer {index} {kind} did not append exactly one token"
                )
    return after


def rebuild_kv_cache(snapshot: tuple, *, config: Any | None = None):
    """Build a FRESH ``DynamicCache`` from a per-layer ``(key, value)`` snapshot tuple.

    Version-detecting: prefers the 4.x ``from_legacy_cache`` classmethod, falls back to the 5.x
    ``ddp_cache_data`` constructor. The snapshot tuple is consumed read-only, so the SAME snapshot can
    be rebuilt any number of times — each rebuild yields a cache holding exactly the snapshot's
    ``kv_len`` context (no growth carried across calls).
    """
    from transformers.cache_utils import DynamicCache

    # 4.x: from_legacy_cache, when present.
    from_legacy = getattr(DynamicCache, "from_legacy_cache", None)
    if callable(from_legacy):
        return from_legacy(tuple(snapshot))

    # 5.x: pass the checkpoint config as well as the tensors. This preserves
    # model-specific cache layer classes (sliding/full attention) instead of
    # approximating every state with a generic DynamicLayer.
    return DynamicCache(ddp_cache_data=iter(snapshot), config=config)


# --- GraniteMoeHybrid heterogeneous attention/recurrent cache -------------------------------


def _snapshot_hybrid_attention_cache(cache: Any, *, label: str) -> tuple:
    """Freeze GraniteMoeHybrid's mixed DynamicLayer/LinearAttentionLayer cache.

    Granite 4 H interleaves ordinary KV attention layers with recurrent linear-attention
    layers.  The generic KV bridge must not silently discard the latter.  The returned tagged
    tuple contains tensors only and is treated as immutable; rebuild clones every state that the
    next decode step mutates in place.
    """
    layers = getattr(cache, "layers", None)
    if not isinstance(layers, (list, tuple)) or not layers:
        raise TypeError(f"{label} hybrid cache has no layers")
    snapshot = []
    for index, layer in enumerate(layers):
        keys, values = getattr(layer, "keys", None), getattr(layer, "values", None)
        conv = getattr(layer, "conv_states", None)
        recurrent = getattr(layer, "recurrent_states", None)
        if (
            keys is not None
            and values is not None
            and conv is None
            and recurrent is None
        ):
            snapshot.append(("kv", keys, values))
        elif (
            conv is not None
            and recurrent is not None
            and keys is None
            and values is None
        ):
            snapshot.append(("linear", conv, recurrent))
        else:
            raise TypeError(
                f"unsupported {label} hybrid cache layer {index}: {type(layer).__name__}"
            )
    return tuple(snapshot)


def _rebuild_hybrid_attention_cache(snapshot: tuple, config: Any, *, label: str):
    """Build a fresh official heterogeneous DynamicCache from a tagged snapshot."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=config)
    layers = getattr(cache, "layers", None)
    if not isinstance(snapshot, tuple) or not isinstance(layers, (list, tuple)):
        raise TypeError(f"invalid {label} hybrid cache snapshot")
    if len(snapshot) != len(layers):
        raise ValueError(f"{label} hybrid cache layer count differs from model config")
    for index, (entry, layer) in enumerate(zip(snapshot, layers, strict=True)):
        if not isinstance(entry, tuple) or len(entry) != 3:
            raise TypeError(f"invalid Granite hybrid snapshot entry {index}")
        kind, first, second = entry
        if kind == "kv" and hasattr(layer, "update"):
            layer.update(first.clone(), second.clone())
        elif (
            kind == "linear"
            and hasattr(layer, "update_conv_state")
            and hasattr(layer, "update_recurrent_state")
        ):
            layer.update_conv_state(first.clone())
            layer.update_recurrent_state(second.clone())
        else:
            raise TypeError(
                f"{label} hybrid snapshot/config layer mismatch at {index}: "
                f"{kind!r} vs {type(layer).__name__}"
            )
    return cache


def snapshot_granite_hybrid_cache(cache: Any) -> tuple:
    """Freeze the exact GraniteMoeHybrid heterogeneous official cache."""
    if getattr(cache, "layers", None) is None:
        block_types = getattr(cache, "layers_block_type", None)
        key_cache = getattr(cache, "key_cache", None)
        value_cache = getattr(cache, "value_cache", None)
        conv_states = getattr(cache, "conv_states", None)
        ssm_states = getattr(cache, "ssm_states", None)
        if not all(
            isinstance(value, (list, tuple))
            for value in (block_types, key_cache, value_cache, conv_states, ssm_states)
        ):
            raise TypeError("unsupported Granite 4.x hybrid cache layout")
        if (
            len(
                {
                    len(value)
                    for value in (
                        block_types,
                        key_cache,
                        value_cache,
                        conv_states,
                        ssm_states,
                    )
                }
            )
            != 1
        ):
            raise ValueError("Granite 4.x hybrid cache layer counts differ")
        snapshot = []
        for index, kind in enumerate(block_types):
            if kind == "mamba":
                snapshot.append(("linear", conv_states[index], ssm_states[index]))
            else:
                snapshot.append(("kv", key_cache[index], value_cache[index]))
        return tuple(snapshot)
    return _snapshot_hybrid_attention_cache(cache, label="Granite")


def rebuild_granite_hybrid_cache(snapshot: tuple, config: Any):
    """Build a fresh exact GraniteMoeHybrid DynamicCache from a tagged snapshot."""
    try:
        from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
            HybridMambaAttentionDynamicCache,
        )
    except ImportError:
        HybridMambaAttentionDynamicCache = None
    if HybridMambaAttentionDynamicCache is not None:
        if not isinstance(snapshot, tuple) or not snapshot:
            raise TypeError("invalid Granite hybrid cache snapshot")
        first = snapshot[0][1]
        cache = HybridMambaAttentionDynamicCache(
            config,
            batch_size=int(first.shape[0]),
            dtype=first.dtype,
            device=first.device,
        )
        if len(snapshot) != len(cache.layers_block_type):
            raise ValueError("Granite hybrid snapshot layer count differs from config")
        for index, (kind, first, second) in enumerate(snapshot):
            expected = "linear" if cache.layers_block_type[index] == "mamba" else "kv"
            if kind != expected:
                raise TypeError(
                    f"Granite hybrid snapshot/config layer mismatch at {index}: {kind!r} vs {expected!r}"
                )
            if kind == "linear":
                cache.conv_states[index] = first.clone()
                cache.ssm_states[index] = second.clone()
            else:
                cache.key_cache[index] = first.clone()
                cache.value_cache[index] = second.clone()
        cache.has_previous_state = True
        return cache
    return _rebuild_hybrid_attention_cache(snapshot, config, label="Granite")


def granite_hybrid_cache_layer_state(cache: Any, index: int) -> dict[str, Any]:
    """Return one live Granite cache layer in a version-neutral structure."""
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)):
        layer = layers[index]
        keys, values = getattr(layer, "keys", None), getattr(layer, "values", None)
        conv = getattr(layer, "conv_states", None)
        recurrent = getattr(layer, "recurrent_states", None)
        is_kv = (
            callable(getattr(layer, "update", None))
            and not callable(getattr(layer, "update_conv_state", None))
            and not callable(getattr(layer, "update_recurrent_state", None))
        )
        if is_kv:
            if (keys is None) != (values is None):
                raise RuntimeError(
                    f"Granite cache layer {index} has a partial KV state"
                )
            return {"kind": "kv", "keys": keys, "values": values}
        is_linear = (
            keys is None
            and values is None
            and callable(getattr(layer, "update_conv_state", None))
            and callable(getattr(layer, "update_recurrent_state", None))
        )
        if is_linear:
            previous = (
                bool(cache.has_previous_state(index))
                if callable(getattr(cache, "has_previous_state", None))
                else bool(getattr(layer, "has_previous_state", False))
            )
            if previous and (conv is None or recurrent is None):
                raise RuntimeError(
                    f"Granite cache layer {index} reports state without initialized tensors"
                )
            return {
                "kind": "linear",
                "conv": conv,
                "recurrent": recurrent,
                "has_previous_state": previous,
            }
        raise TypeError(
            f"unsupported Granite cache layer {index}: {type(layer).__name__}"
        )

    block_types = getattr(cache, "layers_block_type", None)
    if not isinstance(block_types, (list, tuple)):
        raise TypeError("unsupported Granite hybrid cache object")
    if block_types[index] == "mamba":
        return {
            "kind": "linear",
            "conv": cache.conv_states[index],
            "recurrent": cache.ssm_states[index],
            "has_previous_state": bool(getattr(cache, "has_previous_state", False)),
        }
    return {
        "kind": "kv",
        "keys": cache.key_cache[index],
        "values": cache.value_cache[index],
    }
