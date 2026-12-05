#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare six Prithvi-WxC L2 packages from a four-step rollout.

The attention core, feed-forward branch, local/global projected attention and
local/global encoder-layer panels share one MERRA-2 initialization. Eligible
modules follow encoder-then-decoder execution order; axis-specific groups filter
that list before depth selection. Hooks capture all selected boundaries from
the same rollout trajectory, and each package is checked against its operator.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_eligible_ranks,
)
from kacobench.evaluation.l2.frozen_l2_pairwise import pairwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import structural_output  # noqa: E402
from scripts.l2_inputs.prithvi_wxc_capture_helpers import (  # noqa: E402
    CHECKPOINT_ID,
    DECODER_BLOCKS,
    ENCODER_BLOCKS,
    HEADS,
    NORM_EPS,
    REVISION,
    STEPS,
    WORKLOAD,
    block_parts,
    build_rollout_model,
    load_formal_runtime,
    read_rollout_rows,
    reshape_attention_window,
    transformer_stacks,
)
from scripts.l2_inputs.capture_utils import (  # noqa: E402
    cpu_fp32_clone as _fp32,
    read_json as _read_json,
    run_capture_cli,
)

CORE_OPERATION = "bidirectional_self_attention"
FFN_OPERATION = "gelu_feed_forward"
FFN_ACTIVATION_VARIANT = "exact"
MHA_OPERATION = "prenorm_bidirectional_mha_fused_qkv_bias_free"
LAYER_OPERATION = "prenorm_gelu_encoder_layer_fused_qkv_bias_free"


# --------------------------------------------------------------------------- #
# Group definitions                                                            #
# --------------------------------------------------------------------------- #
class _GroupSpec:
    """Static description of one of the six frozen E1 panel groups."""

    def __init__(
        self,
        *,
        kind: str,
        case_id: str,
        family: str,
        input_id: str,
        axis: str | None,
        operation: str,
        operator: Callable[[dict[str, Any], dict[str, Any], torch.dtype], torch.Tensor]
        | None,
    ) -> None:
        self.kind = kind
        self.case_id = case_id
        self.family = family
        self.input_id = input_id
        self.axis = axis
        self.operation = operation
        self.operator = operator

    @property
    def source_id(self) -> str:
        return f"E1:Prithvi-WxC:{self.case_id}:{self.input_id}"

    @property
    def package_id(self) -> str:
        return f"prithvi_wxc_e1_{self.case_id}_{self.input_id}_panel_v1"

    def semantic_scalars(self) -> dict[str, Any]:
        if self.kind == "core":
            return {"heads": HEADS, "operation": self.operation}
        if self.kind == "ffn":
            return {
                "activation_variant": FFN_ACTIVATION_VARIANT,
                "operation": self.operation,
            }
        return {"heads": HEADS, "norm_eps": NORM_EPS, "operation": self.operation}

    def input_binding(self) -> dict[str, str]:
        if self.kind == "core":
            binding = {
                "q": "activations.q",
                "k": "activations.k",
                "v": "activations.v",
                "additive_bias": "activations.additive_bias",
                "heads": "semantic_scalars.heads",
                "operation": "semantic_scalars.operation",
            }
        elif self.kind == "mha":
            binding = {
                "hidden": "activations.hidden",
                "additive_bias": "activations.additive_bias",
                "norm_weight": "weights.norm_weight",
                "norm_bias": "weights.norm_bias",
                "qkv_weight": "weights.qkv_weight",
                "out_weight": "weights.out_weight",
                "heads": "semantic_scalars.heads",
                "norm_eps": "semantic_scalars.norm_eps",
                "operation": "semantic_scalars.operation",
            }
        elif self.kind == "layer":
            binding = {
                "x": "activations.x",
                "additive_bias": "activations.additive_bias",
                "norm_weights": "weights.norm_weights",
                "norm_biases": "weights.norm_biases",
                "qkv_weight": "weights.qkv_weight",
                "attn_out": "weights.attn_out",
                "ff_in": "weights.ff_in",
                "ff_in_bias": "weights.ff_in_bias",
                "ff_out": "weights.ff_out",
                "ff_out_bias": "weights.ff_out_bias",
                "heads": "semantic_scalars.heads",
                "norm_eps": "semantic_scalars.norm_eps",
                "operation": "semantic_scalars.operation",
            }
        elif self.kind == "ffn":
            binding = {
                "x": "activations.x",
                "in_weight": "weights.in_weight",
                "in_bias": "weights.in_bias",
                "out_weight": "weights.out_weight",
                "out_bias": "weights.out_bias",
                "activation_variant": "semantic_scalars.activation_variant",
                "operation": "semantic_scalars.operation",
            }
        else:  # pragma: no cover - guarded by construction
            raise ValueError(self.kind)
        return binding


GROUPS: tuple[_GroupSpec, ...] = (
    _GroupSpec(
        kind="core",
        case_id="bidirectional_self_attention",
        family="pairwise_interaction",
        input_id="plain_encode",
        axis=None,
        operation=CORE_OPERATION,
        operator=pairwise_output,
    ),
    _GroupSpec(
        kind="ffn",
        case_id="gelu_feed_forward",
        family="positionwise_channel_transform",
        input_id="exact_gelu",
        axis=None,
        operation=FFN_OPERATION,
        operator=positionwise_output,
    ),
    _GroupSpec(
        kind="mha",
        case_id="prenorm_bidirectional_mha",
        family="pairwise_interaction",
        input_id="fused_qkv_bias_free_local_axis",
        axis="local",
        operation=MHA_OPERATION,
        operator=pairwise_output,
    ),
    _GroupSpec(
        kind="mha",
        case_id="prenorm_bidirectional_mha",
        family="pairwise_interaction",
        input_id="fused_qkv_bias_free_global_axis",
        axis="global",
        operation=MHA_OPERATION,
        operator=pairwise_output,
    ),
    _GroupSpec(
        kind="layer",
        case_id="prenorm_gelu_encoder_layer",
        family="composite_blocks",
        input_id="fused_qkv_bias_free_local_axis",
        axis="local",
        operation=LAYER_OPERATION,
        operator=structural_output,
    ),
    _GroupSpec(
        kind="layer",
        case_id="prenorm_gelu_encoder_layer",
        family="composite_blocks",
        input_id="fused_qkv_bias_free_global_axis",
        axis="global",
        operation=LAYER_OPERATION,
        operator=structural_output,
    ),
)


# --------------------------------------------------------------------------- #
# Pure eligible-list recomputation (the anti-quota invariant)                  #
# --------------------------------------------------------------------------- #
def group_eligible_modules(spec: _GroupSpec) -> list[dict[str, Any]]:
    """One forward-execution-ordered eligible list for the variant/source.

    Encoder blocks first (native order), then decoder blocks.  The axis, when the
    variant declares one, only *filters* this single list; it never opens a
    second per-stack or per-axis quota, and no module is duplicated.
    """
    modules: list[dict[str, Any]] = []
    for stack, count in (("encoder", ENCODER_BLOCKS), ("decoder", DECODER_BLOCKS)):
        for model_index in range(count):
            axis = "local" if model_index % 2 == 0 else "global"
            if spec.axis is not None and axis != spec.axis:
                continue
            modules.append({"model_layer_index": model_index, "stack": stack})
    return modules


def selected_group_depths(spec: _GroupSpec) -> list[dict[str, Any]]:
    eligible = group_eligible_modules(spec)
    ranks = selected_eligible_ranks(len(eligible))
    from kacobench.inputs.l2.materialized_l2 import selected_depth_roles

    return [
        {"depth_role": role, **eligible[rank]}
        for role, rank in zip(selected_depth_roles(len(eligible)), ranks, strict=True)
    ]


# --------------------------------------------------------------------------- #
# Joint capture (one real four-step rollout)                                   #
# --------------------------------------------------------------------------- #
def _hooked_blocks() -> dict[str, set[int]]:
    """Every (stack -> model index) selected by any of the six groups."""
    hooked: dict[str, set[int]] = {"encoder": set(), "decoder": set()}
    for spec in GROUPS:
        for depth in selected_group_depths(spec):
            hooked[depth["stack"]].add(depth["model_layer_index"])
    return hooked


def _capture_joint(
    formal: Any,
    case_input: Mapping[str, Any],
    tensors: Mapping[str, Any],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Run one four-step rollout; capture the final step at every hooked block.

    Records exactly the boundaries the frozen operator parity gate needs.  A
    separate lightweight pre-hook is registered on all 30 blocks to prove the
    final L3 rollout's complete eligible execution order without retaining all
    intermediate tensors.
    """
    model = case_input["module"]
    encoder, decoder = transformer_stacks(model)
    stacks = {"encoder": encoder, "decoder": decoder}
    hooked = _hooked_blocks()
    names = (
        "block_input",
        "attention_mask",
        "block_output",
        "qkv_projected",
        "attention_context",
        "mha_branch",
        "ffn_input",
        "ffn_output",
    )
    raw: dict[tuple[str, int], dict[str, Any]] = {}
    counts: dict[tuple[str, int], dict[str, int]] = {}
    handles = []
    for stack, indices in hooked.items():
        for index in sorted(indices):
            block = stacks[stack][index]
            parts = block_parts(block)
            key = (stack, index)
            raw[key] = {}
            counts[key] = {name: 0 for name in names}

            def record(k: tuple[str, int], name: str, value: torch.Tensor) -> None:
                counts[k][name] += 1
                if counts[k][name] == STEPS:
                    raw[k][name] = (
                        value.detach()
                        .to(device="cpu", dtype=torch.float32)
                        .contiguous()
                    )

            def record_mask(k: tuple[str, int], value: torch.Tensor | None) -> None:
                counts[k]["attention_mask"] += 1
                if counts[k]["attention_mask"] == STEPS:
                    raw[k]["attention_mask"] = (
                        None
                        if value is None
                        else value.detach().to(device="cpu").contiguous()
                    )

            def block_pre(_module, args, *, k=key):
                if (
                    len(args) != 1
                    or not isinstance(args[0], tuple)
                    or len(args[0]) != 2
                ):
                    raise RuntimeError(
                        "E1 Transformer input is not the official (x, mask) tuple"
                    )
                hidden, attention_mask = args[0]
                record(k, "block_input", hidden)
                record_mask(k, attention_mask)

            def block_out(_module, _args, output, *, k=key):
                record(k, "block_output", output)

            def mha_out(_module, _args, output, *, k=key):
                record(k, "mha_branch", output)

            def qkv_out(_module, _args, output, *, k=key):
                record(k, "qkv_projected", output)

            def attention_out_pre(_module, args, *, k=key):
                if len(args) != 1:
                    raise RuntimeError(
                        "E1 attention output projection input boundary differs"
                    )
                record(k, "attention_context", args[0])

            def ffn_pre(_module, args, *, k=key):
                if len(args) != 1 or not isinstance(args[0], torch.Tensor):
                    raise RuntimeError("E1 FFN input hook boundary differs")
                record(k, "ffn_input", args[0])

            def ffn_out(_module, _args, output, *, k=key):
                if not isinstance(output, torch.Tensor):
                    raise RuntimeError("E1 FFN output hook boundary differs")
                record(k, "ffn_output", output)

            handles.append(block.register_forward_pre_hook(block_pre))
            handles.append(block.register_forward_hook(block_out))
            handles.append(parts["attention"].register_forward_hook(mha_out))
            handles.append(parts["attention"].qkv_layer.register_forward_hook(qkv_out))
            handles.append(
                parts["attention"].w_layer.register_forward_pre_hook(attention_out_pre)
            )
            handles.append(parts["mlp"].register_forward_pre_hook(ffn_pre))
            handles.append(parts["mlp"].register_forward_hook(ffn_out))

    execution_order: list[tuple[str, int]] = []
    for stack, blocks in (("encoder", encoder), ("decoder", decoder)):
        for index, block in enumerate(blocks):

            def census_pre(_module, _args, *, k=(stack, index)):
                execution_order.append(k)

            handles.append(block.register_forward_pre_hook(census_pre))
    current = dict(case_input)
    current.update(tensors)
    try:
        with torch.inference_mode():
            output = formal.frozen_weather_rollout_baseline(current)
    finally:
        for handle in handles:
            handle.remove()
    if tuple(output.shape) != formal.OUTPUT_SHAPE or not torch.isfinite(output).all():
        raise RuntimeError("E1 real rollout output differs")
    for key, per_name in counts.items():
        for name, count in per_name.items():
            if count != STEPS:
                raise RuntimeError(
                    f"E1 block {key} boundary {name} fired {count} times, expected {STEPS}"
                )
        if set(raw[key]) != set(names):
            raise RuntimeError(f"E1 block {key} final-step capture is incomplete")
    expected_step_order = [
        (stack, index)
        for stack, count in (("encoder", ENCODER_BLOCKS), ("decoder", DECODER_BLOCKS))
        for index in range(count)
    ]
    if len(execution_order) != STEPS * len(expected_step_order):
        raise RuntimeError(
            "E1 direct census did not observe all blocks on every rollout step"
        )
    observed_steps = [
        execution_order[offset : offset + len(expected_step_order)]
        for offset in range(0, len(execution_order), len(expected_step_order))
    ]
    if any(step != expected_step_order for step in observed_steps):
        raise RuntimeError(
            "E1 direct census execution order differs across rollout steps"
        )
    return raw


# --------------------------------------------------------------------------- #
# Per-depth role / weight extraction                                           #
# --------------------------------------------------------------------------- #
def _qkv_contiguous_weight(weight: torch.Tensor) -> torch.Tensor:
    """Convert Prithvi's head-interleaved fused QKV rows to the L2 ABI."""
    hidden_size = int(weight.shape[1])
    if hidden_size % HEADS or tuple(weight.shape) != (3 * hidden_size, hidden_size):
        raise RuntimeError("E1 fused QKV checkpoint weight geometry differs")
    head_dim = hidden_size // HEADS
    return _fp32(
        weight.detach()
        .reshape(HEADS, 3, head_dim, hidden_size)
        .permute(1, 0, 2, 3)
        .reshape(3 * hidden_size, hidden_size)
    )


def _attention_weight_roles(block: Any) -> dict[str, dict[str, torch.Tensor]]:
    parts = block_parts(block)
    return {
        "weights": {
            "norm_weight": _fp32(parts["attention_norm"].weight),
            "norm_bias": _fp32(parts["attention_norm"].bias),
            "qkv_weight": _qkv_contiguous_weight(parts["attention"].qkv_layer.weight),
            "out_weight": _fp32(parts["attention"].w_layer.weight),
        }
    }


def _layer_weight_roles(block: Any) -> dict[str, dict[str, torch.Tensor]]:
    parts = block_parts(block)
    return {
        "weights": {
            "norm_weights": torch.stack(
                [
                    _fp32(parts["attention_norm"].weight),
                    _fp32(parts["ffn_norm"].weight),
                ]
            ),
            "norm_biases": torch.stack(
                [
                    _fp32(parts["attention_norm"].bias),
                    _fp32(parts["ffn_norm"].bias),
                ]
            ),
            "qkv_weight": _qkv_contiguous_weight(parts["attention"].qkv_layer.weight),
            "attn_out": _fp32(parts["attention"].w_layer.weight),
            "ff_in": _fp32(parts["mlp"].net[0].weight),
            "ff_in_bias": _fp32(parts["mlp"].net[0].bias),
            "ff_out": _fp32(parts["mlp"].net[3].weight),
            "ff_out_bias": _fp32(parts["mlp"].net[3].bias),
        }
    }


def _ffn_weight_roles(block: Any) -> dict[str, dict[str, torch.Tensor]]:
    parts = block_parts(block)
    return {
        "weights": {
            "in_weight": _fp32(parts["mlp"].net[0].weight),
            "in_bias": _fp32(parts["mlp"].net[0].bias),
            "out_weight": _fp32(parts["mlp"].net[3].weight),
            "out_bias": _fp32(parts["mlp"].net[3].bias),
        }
    }


def _weight_roles(spec: _GroupSpec, block: Any) -> dict[str, torch.Tensor]:
    if spec.kind == "core":
        return {}
    if spec.kind == "mha":
        return _attention_weight_roles(block)["weights"]
    if spec.kind == "layer":
        return _layer_weight_roles(block)["weights"]
    if spec.kind == "ffn":
        return _ffn_weight_roles(block)["weights"]
    raise ValueError(spec.kind)  # pragma: no cover


def _first_real_window(tensor: torch.Tensor) -> torch.Tensor:
    windows = reshape_attention_window(tensor)
    if windows.shape[0] < 1:
        raise RuntimeError("E1 capture contains no real attention window")
    return windows[:1].contiguous()


def _first_real_additive_bias(
    attention_mask: torch.Tensor | None,
    *,
    seq_len: int,
) -> torch.Tensor:
    if attention_mask is None:
        return torch.zeros(1, 1, seq_len, seq_len, dtype=torch.float32)
    mask = attention_mask.detach().cpu()
    if mask.shape[-2:] != (seq_len, seq_len):
        raise RuntimeError("E1 attention mask geometry differs from the captured axis")
    mask = mask.reshape(-1, *mask.shape[-3:])[:1].contiguous()
    if mask.dtype == torch.bool:
        return torch.zeros(mask.shape, dtype=torch.float32).masked_fill(
            ~mask, float("-inf")
        )
    if not mask.is_floating_point():
        raise RuntimeError(
            "E1 attention mask must be boolean or additive floating point"
        )
    return mask.to(dtype=torch.float32).contiguous().clone()


def _similarity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    relative_l2 = float((left - right).norm() / right.norm().clamp_min(1e-30))
    cosine = float(F.cosine_similarity(left, right, dim=0))
    max_abs = float((left - right).abs().max())
    return {
        "cosine": cosine,
        "relative_l2": relative_l2,
        "max_abs": max_abs,
        "pass": bool(cosine >= 0.999 and relative_l2 <= 0.02),
    }


def _observation_roles_and_parity(
    kind: str,
    captured: Mapping[str, Any],
    weight_roles: Mapping[str, Mapping[str, torch.Tensor]],
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    if kind == "core":
        projected = captured["qkv_projected"]
        if projected.dim() != 3:
            raise RuntimeError(
                "E1 official qkv_layer output is not [windows, seq, 3*hidden]"
            )
        projected = projected[:1].contiguous()
        if projected.shape[-1] % (3 * HEADS):
            raise RuntimeError(
                "E1 projected QKV geometry is not divisible by three heads"
            )
        batch, seq_len, projected_width = projected.shape
        head_dim = projected_width // (3 * HEADS)
        q, k, v = (
            projected.view(batch, seq_len, HEADS, 3 * head_dim)
            .transpose(1, 2)
            .chunk(chunks=3, dim=3)
        )
        expected = (
            _first_real_window(captured["attention_context"])
            .view(batch, seq_len, HEADS, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        additive_bias = _first_real_additive_bias(
            captured["attention_mask"],
            seq_len=seq_len,
        )
        roles = {
            "activations": {
                "q": _fp32(q),
                "k": _fp32(k),
                "v": _fp32(v),
                "additive_bias": additive_bias,
            }
        }
        actual = pairwise_output(
            {"operation": CORE_OPERATION},
            {
                "q": q.cuda().float(),
                "k": k.cuda().float(),
                "v": v.cuda().float(),
                "additive_bias": additive_bias.cuda().float(),
                "heads": HEADS,
                "operation": CORE_OPERATION,
            },
            torch.float32,
        )
        return roles, _similarity(actual, expected.cuda().float())

    weights = weight_roles["weights"]
    if kind == "ffn":
        x = _first_real_window(captured["ffn_input"])
        expected = _first_real_window(captured["ffn_output"])
        roles = {"activations": {"x": _fp32(x)}}
        actual = positionwise_output(
            {"operation": FFN_OPERATION},
            {
                "x": x.cuda().float(),
                "in_weight": weights["in_weight"].cuda().float(),
                "in_bias": weights["in_bias"].cuda().float(),
                "out_weight": weights["out_weight"].cuda().float(),
                "out_bias": weights["out_bias"].cuda().float(),
                "activation_variant": FFN_ACTIVATION_VARIANT,
                "operation": FFN_OPERATION,
            },
            torch.float32,
        )
        return roles, _similarity(actual, expected.cuda().float())

    hidden = _first_real_window(captured["block_input"])
    seq_len = hidden.shape[1]
    additive_bias = _first_real_additive_bias(
        captured["attention_mask"],
        seq_len=seq_len,
    )
    if kind == "mha":
        expected = _first_real_window(captured["mha_branch"])
        roles = {
            "activations": {"hidden": _fp32(hidden)},
            "masks": {"additive_bias": additive_bias},
        }
        actual = pairwise_output(
            {"operation": MHA_OPERATION},
            {
                "hidden": hidden.cuda().float(),
                "norm_weight": weights["norm_weight"].cuda().float(),
                "norm_bias": weights["norm_bias"].cuda().float(),
                "qkv_weight": weights["qkv_weight"].cuda().float(),
                "out_weight": weights["out_weight"].cuda().float(),
                "additive_bias": additive_bias.cuda().float(),
                "heads": HEADS,
                "norm_eps": NORM_EPS,
                "operation": MHA_OPERATION,
            },
            torch.float32,
        )
        return roles, _similarity(actual, expected.cuda().float())

    if kind == "layer":
        expected = _first_real_window(captured["block_output"])
        roles = {
            "activations": {"x": _fp32(hidden)},
            "masks": {"additive_bias": additive_bias},
        }
        actual = structural_output(
            {"operation": LAYER_OPERATION},
            {
                "x": hidden.cuda().float(),
                "norm_weights": weights["norm_weights"].cuda().float(),
                "norm_biases": weights["norm_biases"].cuda().float(),
                "qkv_weight": weights["qkv_weight"].cuda().float(),
                "attn_out": weights["attn_out"].cuda().float(),
                "ff_in": weights["ff_in"].cuda().float(),
                "ff_in_bias": weights["ff_in_bias"].cuda().float(),
                "ff_out": weights["ff_out"].cuda().float(),
                "ff_out_bias": weights["ff_out_bias"].cuda().float(),
                "additive_bias": additive_bias.cuda().float(),
                "heads": HEADS,
                "norm_eps": NORM_EPS,
                "operation": LAYER_OPERATION,
            },
            torch.float32,
        )
        return roles, _similarity(actual, expected.cuda().float())
    raise ValueError(kind)


def _panel_activations(
    spec: _GroupSpec, roles: Mapping[str, Any]
) -> dict[str, torch.Tensor]:
    """Fold the additive-bias mask into activations (panels have no mask payload)."""
    activations = dict(roles["activations"])
    masks = roles.get("masks")
    if masks is not None:
        if "additive_bias" in activations:
            raise RuntimeError("E1 activations already carry an additive_bias")
        activations["additive_bias"] = masks["additive_bias"]
    return activations


def _activation_directions(
    activations: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Record the boundary input dtypes serialized in ``activations.pt``.

    The final frozen Prithvi rollout uses FP32 parameters and boundary
    activations with CUDA autocast disabled.
    """
    return {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: str(tensor.dtype).removeprefix("torch.")
                for name, tensor in sorted(activations.items())
            },
        },
    }


def build_group_package(
    spec: _GroupSpec,
    *,
    stacks: Mapping[str, Any],
    capture: Mapping[tuple[str, int], dict[str, Any]],
    asset_root: Path,
) -> None:
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    precision_contexts: dict[str, Any] = {}
    for selected in selected_group_depths(spec):
        role = selected["depth_role"]
        block = stacks[selected["stack"]][selected["model_layer_index"]]
        weight_roles = (
            {"weights": _weight_roles(spec, block)} if spec.kind != "core" else {}
        )
        captured = capture[(selected["stack"], selected["model_layer_index"])]
        roles, parity = _observation_roles_and_parity(
            spec.kind,
            captured,
            weight_roles,
        )
        if parity.get("pass") is not True:
            raise RuntimeError(
                f"E1 {spec.case_id} {spec.input_id} depth {role} "
                f"({selected['stack']} block {selected['model_layer_index']}) parity failed: {parity}"
            )
        activations = _panel_activations(spec, roles)
        activations_by_depth[role] = activations
        role_maps: list[Mapping[str, Mapping[str, torch.Tensor]]] = [
            {"activations": activations}
        ]
        if spec.kind != "core":
            weights_by_depth[role] = weight_roles["weights"]
            role_maps.insert(0, {"weights": weights_by_depth[role]})
        precision = build_phase_precision_context(
            *role_maps,
            slot="E1",
            checkpoint=CHECKPOINT_ID,
            revision=REVISION,
            workload=WORKLOAD,
        )
        precision["activation_directions"] = _activation_directions(activations)
        precision_contexts[role] = precision

    write_package(
        asset_root / spec.package_id,
        package_id=spec.package_id,
        source_id=spec.source_id,
        family=spec.family,
        case_id=spec.case_id,
        input_id=spec.input_id,
        operation=spec.operation,
        semantic_scalars=spec.semantic_scalars(),
        weights=weights_by_depth if spec.kind != "core" else None,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
        input_binding=spec.input_binding(),
    )


# --------------------------------------------------------------------------- #
# Execution driver                                                             #
# --------------------------------------------------------------------------- #
def recapture(
    *,
    checkpoint: Path,
    config: Path,
    data_root: Path,
    inputs: Path,
    meta: Path,
    source_root: Path,
    formal_runtime_file: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            "E1 Prithvi-WxC panel capture requires CUDA and the pinned 2.3B "
            "checkpoint; fail closed rather than proxy or fabricate a capture"
        )

    if not (source_root / "PrithviWxC").is_dir():
        raise FileNotFoundError(
            f"Prithvi-WxC source package is absent below {source_root}"
        )
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

    formal = load_formal_runtime(formal_runtime_file)
    rows = read_rollout_rows(inputs)
    frozen_meta = _read_json(meta)
    case_input = build_rollout_model(
        formal,
        checkpoint=checkpoint,
        config=config,
        data_root=data_root,
        meta=frozen_meta,
        meta_dir=meta.parent,
        device="cuda",
    )
    encoder, decoder = transformer_stacks(case_input["module"])
    stacks = {"encoder": encoder, "decoder": decoder}

    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    _row_index, row = select_materialization_item(rows)

    source_revision = getattr(formal, "DATA_SOURCE_REVISION", None) or getattr(
        formal, "MODEL_REVISION"
    )
    tensors = formal.weather_input_tensors(
        {
            "sample_id": row["sample_id"],
            "initialization_time": row["initialization_time"],
            "history_times": tuple(row["history_times"]),
            "source_root": str(
                data_root / "_sources" / f"prithvi_wxc_{source_revision}"
            ),
        },
        device="cuda",
    )

    # One official rollout jointly captures every selected boundary for all groups.
    # Upstream shuffles tokens even with zero masking; keep captured windows repeatable.
    torch.manual_seed(1729)
    capture = _capture_joint(formal, case_input, tensors)

    for spec in GROUPS:
        build_group_package(
            spec,
            stacks=stacks,
            capture=capture,
            asset_root=asset_root,
        )


def main() -> int:
    return run_capture_cli(
        recapture,
        checkpoint=None,
        config=None,
        data_root=None,
        inputs=None,
        source_root=None,
        meta=None,
        formal_runtime_file=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
