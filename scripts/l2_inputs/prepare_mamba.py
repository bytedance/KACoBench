#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare two Mamba-2.8B L2 source packages.

The trusted capture executes the final L3 HellaSwag validation path exactly once:
``build_ssm_task_input`` -> exact tokenizer/MC packing -> ``model(input_ids)``.
It never supplies ``inference_params`` and never manufactures a decode phase.
The native checkpoint uses the fused ``mamba_inner_fn`` fast path, so selected
fused-call arguments are observed without changing the call or its return value.
Those exact arguments are then replayed only to expose the prepared selective-
scan operands and final recurrent state required by the frozen L2 boundaries.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.dispatch import build_ssm_task_input  # noqa: E402
from kacobench.inputs.l3.datasets import DatasetRecipe, load_examples  # noqa: E402
from kacobench.evaluation.checkpoint import ModelRecipe, load_tokenizer  # noqa: E402
from kacobench.evaluation.l3.eval_tasks import _encode_pair, _pad_batch  # noqa: E402
from kacobench.inputs.l2.formal_input_panel import DEPTH_ROLES  # noqa: E402
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_state import persistent_state_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_eligible_ranks,
)


FINAL_META = (
    "cases/l3/text/mamba_2_8b_hellaswag_choice_loglikelihood_forward/"
    "hellaswag_validation_panel/meta.json"
)
SLOT = "T1-2"
CHECKPOINT_ID = "state-spaces/mamba-2.8b"
REVISION = "e886be8192cbb383b01559a3877dfd5e6bfb3e55"
FINAL_PHASE = "choice_loglikelihood_forward"
FINAL_WORKLOAD = "HellaSwag validation zero-shot choice-loglikelihood forward"

TASK = "hellaswag"
ELIGIBLE_LAYERS = 64
LAYERS = tuple(selected_eligible_ranks(ELIGIBLE_LAYERS))
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    read_json as _read,
    run_capture_cli,
)

SCAN_CASE = "channelwise_state_scan"
SCAN_INPUT = "input_dependent_channel_scan"
SCAN_OPERATION = "channelwise_state_scan"
SCAN_SOURCE = f"{SLOT}:{CHECKPOINT_ID}:{SCAN_CASE}"
SCAN_PACKAGE = (
    "mamba1_t1_2_channelwise_state_scan_input_dependent_channel_scan_fp16_panel_v1"
)

PREFILL_CASE = "channelwise_state_mixer_prefill"
PREFILL_INPUT = "sequence_prefill"
PREFILL_OPERATION = "mamba1_mixer_prefill"
PREFILL_SOURCE = f"{SLOT}:{CHECKPOINT_ID}:{PREFILL_CASE}"
PREFILL_PACKAGE = (
    "mamba1_t1_2_channelwise_state_mixer_prefill_sequence_prefill_fp16_panel_v1"
)

FAMILY = "persistent_state_update"


def _cpu(value: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    result = value.detach().to(device="cpu", dtype=dtype or value.dtype)
    return result.contiguous()


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    if left.shape != right.shape:
        raise ValueError(
            f"parity shape differs: {tuple(left.shape)} != {tuple(right.shape)}"
        )
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    maximum = float((left - right).abs().max())
    return {
        "cosine": cosine,
        "relative_l2": relative_l2,
        "max_abs": maximum,
        "pass": bool(cosine >= 0.995 and relative_l2 <= 0.08),
    }


def _first_row(
    meta: dict[str, Any],
    tokenizer: Any,
    *,
    data_root: Path,
):
    recipes = (meta.get("eval") or {}).get("dataset_recipe") or []
    if len(recipes) != 1:
        raise RuntimeError("final Mamba workload must contain one dataset recipe")
    recipe = DatasetRecipe.from_mapping(recipes[0])
    if recipe.task != TASK:
        raise RuntimeError("final Mamba dataset recipe task drifted")
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    examples = load_examples(
        recipe,
        max_examples=2,
        cache_dir=data_root,
        allow_download=False,
    )
    if not examples:
        raise RuntimeError("final HellaSwag validation cache is unavailable")
    _, row = select_materialization_item(examples)
    if row.get("task") != TASK or len(row.get("choices") or []) != 4:
        raise RuntimeError("processed HellaSwag row schema drifted")
    encoded = [
        _encode_pair(tokenizer, str(row["context"]), " " + str(choice))
        for choice in row["choices"]
    ]
    wholes = [context + continuation for context, continuation in encoded]
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise RuntimeError("exact Mamba tokenizer has no pad/eos token")
    return _pad_batch(wholes, int(pad_id))


def _replay_fused_call(positional: tuple[Any, ...], keyword: dict[str, Any]):
    """Expose exact prepared scan operands without altering the original call."""
    from einops import rearrange
    from mamba_ssm.modules import mamba_simple

    if len(positional) < 11:
        raise RuntimeError("native mamba_inner_fn positional ABI changed")
    xz, conv_weight, conv_bias, x_proj_weight, dt_proj_weight = positional[:5]
    out_weight, out_bias, a, input_b, input_c, d_skip = positional[5:11]
    if input_b is not None or input_c is not None:
        raise RuntimeError("frozen Mamba unexpectedly uses fixed B/C")
    dt_bias = keyword.get("delta_bias")
    if not all(
        isinstance(value, torch.Tensor)
        for value in (
            xz,
            conv_weight,
            conv_bias,
            x_proj_weight,
            dt_proj_weight,
            out_weight,
            a,
            d_skip,
            dt_bias,
        )
    ):
        raise RuntimeError("native fused Mamba tensor ABI changed")
    raw_x, z = xz.chunk(2, dim=1)
    kernel = int(conv_weight.shape[-1])
    conv_state = F.pad(raw_x, (kernel - raw_x.shape[-1], 0))[:, :, -kernel:]
    x = mamba_simple.causal_conv1d_fn(
        x=raw_x,
        weight=rearrange(conv_weight, "d 1 w -> d w"),
        bias=conv_bias,
        activation="silu",
    )
    projected = F.linear(rearrange(x, "b d l -> (b l) d"), x_proj_weight)
    dt_rank = int(dt_proj_weight.shape[1])
    state_size = int(a.shape[1])
    dt, input_b, input_c = torch.split(
        projected,
        (dt_rank, state_size, state_size),
        dim=-1,
    )
    length = int(x.shape[-1])
    dt = dt_proj_weight @ dt.t()
    dt = rearrange(dt, "d (b l) -> b d l", l=length)
    input_b = rearrange(input_b, "(b l) n -> b n l", l=length).contiguous()
    input_c = rearrange(input_c, "(b l) n -> b n l", l=length).contiguous()
    y, final_state = mamba_simple.selective_scan_fn(
        x,
        dt,
        a,
        input_b,
        input_c,
        d_skip,
        z=z,
        delta_bias=dt_bias,
        delta_softplus=bool(keyword.get("delta_softplus", False)),
        return_last_state=True,
    )
    replay_branch = F.linear(rearrange(y, "b d l -> b l d"), out_weight, out_bias)
    return {
        "x": x,
        "dt": dt,
        "a": a,
        "b": input_b,
        "c": input_c,
        "d_skip": d_skip,
        "z": z,
        "dt_bias": dt_bias,
        "scan_output": y,
        "final_state": final_state,
        "conv_state": conv_state,
        "replay_branch": replay_branch,
    }


def _capture(model: Any, batch: torch.Tensor):
    from mamba_ssm.modules import mamba_simple

    selected = set(LAYERS)
    execution: list[int] = []
    residuals: dict[int, torch.Tensor] = {}
    branches: dict[int, torch.Tensor] = {}
    scans: dict[int, dict[str, torch.Tensor]] = {}
    handles = []
    for layer, block in enumerate(model.backbone.layers):

        def block_pre(_module, args, kwargs, *, index=layer):
            hidden = args[0] if args else kwargs.get("hidden_states")
            residual = args[1] if len(args) > 1 else kwargs.get("residual")
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"Mamba layer {index} block input was not captured")
            if index in selected:
                stream = hidden if residual is None else hidden + residual
                # The official fused RMSNorm promotes its normalization accumulator
                # to FP32.  Layer 0 is widened losslessly; later residuals already
                # arrive FP32 because residual_in_fp32=True.
                residuals[index] = stream.detach().float().clone()

        def mixer_pre(_module, _args, _kwargs, *, index=layer):
            execution.append(index)

        handles.append(block.register_forward_pre_hook(block_pre, with_kwargs=True))
        handles.append(
            block.mixer.register_forward_pre_hook(mixer_pre, with_kwargs=True)
        )
        if layer in selected:

            def mixer_out(_module, _args, _kwargs, output, *, index=layer):
                branches[index] = output.detach().clone()

            handles.append(
                block.mixer.register_forward_hook(mixer_out, with_kwargs=True)
            )

    original_inner = mamba_simple.mamba_inner_fn
    call_index = {"value": 0}

    def observed_inner(*positional, **keyword):
        index = call_index["value"]
        call_index["value"] += 1
        result = original_inner(*positional, **keyword)
        if index in selected:
            replay = _replay_fused_call(positional, keyword)
            if not torch.equal(replay["replay_branch"], result):
                parity = _similarity(replay["replay_branch"], result)
                if not parity["pass"]:
                    raise RuntimeError(
                        f"Mamba fused replay differs at layer {index}: {parity}"
                    )
            scans[index] = {
                name: value.detach().clone() for name, value in replay.items()
            }
        return result

    mamba_simple.mamba_inner_fn = observed_inner
    try:
        with torch.inference_mode():
            logits = model(batch.to(device="cuda", dtype=torch.long)).logits
    finally:
        mamba_simple.mamba_inner_fn = original_inner
        for handle in handles:
            handle.remove()
    if (
        execution != list(range(ELIGIBLE_LAYERS))
        or call_index["value"] != ELIGIBLE_LAYERS
    ):
        raise RuntimeError(
            "final Mamba forward did not execute 64 fused mixers in order"
        )
    if (
        set(residuals) != selected
        or set(branches) != selected
        or set(scans) != selected
    ):
        raise RuntimeError("Mamba selected-depth capture is incomplete")
    if not torch.isfinite(logits).all():
        raise RuntimeError("final Mamba L3 logits are non-finite")
    return residuals, branches, scans


def _weights(model: Any, layer: int, *, scan_only: bool) -> dict[str, torch.Tensor]:
    block = model.backbone.layers[layer]
    mixer = block.mixer
    common = {
        "a": _cpu(-torch.exp(mixer.A_log.float()), torch.float32),
        "d_skip": _cpu(mixer.D.float(), torch.float32),
        "dt_bias": _cpu(mixer.dt_proj.bias.float(), torch.float32),
    }
    if scan_only:
        return common
    return {
        "norm_weight": _cpu(block.norm.weight, torch.float16),
        "in_weight": _cpu(mixer.in_proj.weight, torch.float16),
        "x_proj_weight": _cpu(mixer.x_proj.weight, torch.float16),
        "dt_proj_weight": _cpu(mixer.dt_proj.weight, torch.float16),
        "dt_bias": common["dt_bias"],
        "conv_weight": _cpu(mixer.conv1d.weight.squeeze(1), torch.float16),
        "conv_bias": _cpu(mixer.conv1d.bias, torch.float16),
        "out_weight": _cpu(mixer.out_proj.weight, torch.float16),
        "a": common["a"],
        "d_skip": common["d_skip"],
    }


def _precision(
    *,
    weights: Mapping[str, torch.Tensor],
    activations: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None,
) -> dict[str, Any]:
    roles: list[dict[str, Mapping[str, torch.Tensor]]] = [
        {"weights": dict(weights)},
        {"activations": dict(activations)},
    ]
    if states is not None:
        roles.append({"states": dict(states)})
    context = build_phase_precision_context(
        *roles,
        slot=SLOT,
        checkpoint=CHECKPOINT_ID,
        revision=REVISION,
        workload=FINAL_WORKLOAD,
        phase=FINAL_PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
    )
    context["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: str(value.dtype).removeprefix("torch.")
                for name, value in sorted(activations.items())
            },
        },
    }
    return context


def _build_package(
    *,
    model: Any,
    residuals: Mapping[int, torch.Tensor],
    branches: Mapping[int, torch.Tensor],
    scans: Mapping[int, Mapping[str, torch.Tensor]],
    asset_root: Path,
    scan_case: bool,
) -> None:
    case_id = SCAN_CASE if scan_case else PREFILL_CASE
    input_id = SCAN_INPUT if scan_case else PREFILL_INPUT
    operation = SCAN_OPERATION if scan_case else PREFILL_OPERATION
    source_id = SCAN_SOURCE if scan_case else PREFILL_SOURCE
    package_id = SCAN_PACKAGE if scan_case else PREFILL_PACKAGE
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    states_by_depth: dict[str, dict[str, torch.Tensor]] | None = (
        {} if scan_case else None
    )
    precision_contexts: dict[str, dict[str, Any]] = {}
    for role, layer in zip(DEPTH_ROLES, LAYERS, strict=True):
        scan = scans[layer]
        weights = _weights(model, layer, scan_only=scan_case)
        if scan_case:
            activations = {
                "x": _cpu(scan["x"].transpose(1, 2), torch.float16),
                "dt": _cpu(scan["dt"].transpose(1, 2), torch.float16),
                "b": _cpu(scan["b"].transpose(1, 2), torch.float16),
                "c": _cpu(scan["c"].transpose(1, 2), torch.float16),
                "z": _cpu(scan["z"].transpose(1, 2), torch.float16),
            }
            states = {
                "initial_state": torch.zeros_like(
                    _cpu(scan["final_state"], torch.float32)
                )
            }
            expected = torch.cat(
                [
                    _cpu(scan["scan_output"].transpose(1, 2), torch.float16)
                    .reshape(-1)
                    .float(),
                    _cpu(scan["final_state"], torch.float32).reshape(-1),
                ]
            )
            binding = {
                name: f"activations.{name}" for name in ("x", "dt", "b", "c", "z")
            }
            binding.update(
                {name: f"weights.{name}" for name in ("a", "d_skip", "dt_bias")}
            )
            binding.update(
                {
                    "initial_state": "states.initial_state",
                    "operation": "semantic_scalars.operation",
                }
            )
            scalars = {"operation": operation}
        else:
            activations = {"hidden": _cpu(residuals[layer], torch.float32)}
            states = None
            expected = torch.cat(
                [
                    _cpu(branches[layer], torch.float16).reshape(-1).float(),
                    _cpu(scan["conv_state"], torch.float16).reshape(-1).float(),
                    _cpu(scan["final_state"], torch.float32).reshape(-1),
                ]
            )
            binding = {
                name: f"weights.{name}"
                for name in (
                    "norm_weight",
                    "in_weight",
                    "x_proj_weight",
                    "dt_proj_weight",
                    "dt_bias",
                    "conv_weight",
                    "conv_bias",
                    "out_weight",
                    "a",
                    "d_skip",
                )
            }
            binding.update(
                {
                    "hidden": "activations.hidden",
                    "norm_eps": "semantic_scalars.norm_eps",
                    "operation": "semantic_scalars.operation",
                }
            )
            scalars = {
                "norm_eps": float(model.backbone.layers[layer].norm.eps),
                "operation": operation,
            }
        ci = {**weights, **activations, **(states or {}), **scalars}
        with torch.no_grad():
            predicted = persistent_state_output(
                {"operation": operation}, ci, torch.float32
            )
        parity = _similarity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(f"Mamba {case_id} {role} parity failed: {parity}")
        weights_by_depth[role] = weights
        activations_by_depth[role] = activations
        if states_by_depth is not None:
            assert states is not None
            states_by_depth[role] = states
        precision_contexts[role] = _precision(
            weights=weights, activations=activations, states=states
        )

    # The manifest records the last depth's scalars and binding, as before.
    write_package(
        asset_root / package_id,
        package_id=package_id,
        source_id=source_id,
        family=FAMILY,
        case_id=case_id,
        input_id=input_id,
        operation=operation,
        semantic_scalars=scalars,
        weights=weights_by_depth,
        activations=activations_by_depth,
        states=states_by_depth,
        precision_contexts=precision_contexts,
        input_binding=binding,
    )


def materialize(
    *,
    repo_root: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("T1-2 Mamba panel materialization requires CUDA")
    meta = _read(repo_root / FINAL_META)
    recipe = ModelRecipe.from_mapping(meta["model_recipe"])
    tokenizer = load_tokenizer(recipe, allow_download=False)
    batch = _first_row(
        meta,
        tokenizer,
        data_root=data_root,
    )
    case_input = build_ssm_task_input(
        meta,
        repo_root,
        device="cuda",
        allow_download=False,
    )
    model = case_input["module"]
    if model.training or type(model).__name__ != "MambaLMHeadModel":
        raise RuntimeError("final native Mamba module identity/eval mode drifted")
    if len(model.backbone.layers) != ELIGIBLE_LAYERS:
        raise RuntimeError("final native Mamba layer count drifted")
    residuals, branches, scans = _capture(model, batch)
    for scan_case in (True, False):
        _build_package(
            model=model,
            residuals=residuals,
            branches=branches,
            scans=scans,
            asset_root=asset_root,
            scan_case=scan_case,
        )


def main() -> int:
    return run_capture_cli(materialize, repo_root=ROOT, data_root=None, asset_root=None)


if __name__ == "__main__":
    raise SystemExit(main())
