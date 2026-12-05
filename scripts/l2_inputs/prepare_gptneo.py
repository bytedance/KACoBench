#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare GPT-Neo's FP32 gelu_new feed-forward L2 input.

Use the existing purpose-specific row and layer selection on ARC-Challenge.
Capture MLP inputs and outputs in one official forward, with no attention mask,
matching the L3 multiple-choice path. Native nn.Linear weights stay [out, in].
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kacobench.dispatch import build_task_input  # noqa: E402
from kacobench.inputs.l3.datasets import DatasetRecipe, load_examples  # noqa: E402
from kacobench.evaluation.checkpoint import ModelRecipe, load_tokenizer  # noqa: E402
from kacobench.evaluation.l3.eval_tasks import _encode_pair, _pad_batch  # noqa: E402
from kacobench.inputs.l2.formal_input_panel import DEPTH_ROLES  # noqa: E402
from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_positionwise import positionwise_output  # noqa: E402
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    selected_eligible_ranks,
)


# --------------------------------------------------------------------------- #
# Frozen final-L3 identity (read straight from the committed L3 evidence)      #
# --------------------------------------------------------------------------- #
FINAL_CASE = (
    "cases/l3/text/gpt_neo_2_7b_arc_challenge/arc_challenge_official_test/meta.json"
)
SLOT = "T2-2"
CHECKPOINT_ID = "EleutherAI/gpt-neo-2.7B"
REVISION = "e24fa291132763e59f4a5422741b424fb5d59056"
CAPTURE_DTYPE = torch.float32
FINAL_PHASE = "prefill_loglikelihood"
FINAL_WORKLOAD = (
    "ARC-Challenge zero-shot multiple-choice prefill log-likelihood forward"
)

TASK = "arc_challenge"
DELIMITER = " "

EXPECTED_LAYERS = 32
HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE = 10240
LAYERS = tuple(selected_eligible_ranks(EXPECTED_LAYERS))

CASE_ID = "gelu_feed_forward"
INPUT_ID = "gelu_new"
FAMILY = "positionwise_channel_transform"
OPERATION = "gelu_feed_forward"
ACTIVATION_VARIANT = "gelu_new"
SOURCE_ID = "T2-2:EleutherAI-gpt-neo-2.7B:gelu_feed_forward:gelu_new"
PACKAGE_ID = "gptneo_t2_2_gelu_feed_forward_gelu_new_fp32_panel_v1"

from scripts.l2_inputs.capture_utils import (  # noqa: E402
    fp32_replay_similarity as _similarity,
    read_json as _read_json,
    run_capture_cli,
)

SEMANTIC_SCALARS = {"activation_variant": ACTIVATION_VARIANT, "operation": OPERATION}
INPUT_BINDING = {
    "x": "activations.x",
    "in_weight": "weights.in_weight",
    "in_bias": "weights.in_bias",
    "out_weight": "weights.out_weight",
    "out_bias": "weights.out_bias",
    "activation_variant": "semantic_scalars.activation_variant",
    "operation": "semantic_scalars.operation",
}


def _fp32(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=CAPTURE_DTYPE).contiguous()


def _native_linear_weight(
    weight: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
) -> torch.Tensor:
    """Return a native nn.Linear ``[out, in]`` weight verbatim (no transpose).

    GPT-Neo stores ``F.linear``-native ``[out, in]`` weights, so the ProtGPT2
    ``Conv1D`` transpose must NOT be applied here.  A wrong (transposed) layout is
    rejected rather than silently corrected.
    """
    if tuple(weight.shape) != (out_features, in_features):
        raise ValueError(
            f"native nn.Linear weight layout changed: expected [{out_features},{in_features}], "
            f"got {tuple(weight.shape)}; GPT-Neo weights are stored [out,in] and must not be transposed"
        )
    return weight.detach().contiguous()


def _mlp_weights(model: Any, layer_index: int) -> dict[str, torch.Tensor]:
    mlp = model.transformer.h[layer_index].mlp
    in_weight = _native_linear_weight(
        mlp.c_fc.weight, in_features=HIDDEN_SIZE, out_features=INTERMEDIATE_SIZE
    )
    out_weight = _native_linear_weight(
        mlp.c_proj.weight, in_features=INTERMEDIATE_SIZE, out_features=HIDDEN_SIZE
    )
    return {
        "in_weight": _fp32(in_weight),
        "in_bias": _fp32(mlp.c_fc.bias),
        "out_weight": _fp32(out_weight),
        "out_bias": _fp32(mlp.c_proj.bias),
    }


# --------------------------------------------------------------------------- #
# First ARC-Challenge official test row -> packed four-choice L3 batch          #
# --------------------------------------------------------------------------- #
def select_first_arc_challenge_row(
    meta: dict[str, Any],
    *,
    data_root: Path,
) -> dict[str, Any]:
    """Select the purpose-specific test row for the label-free choice batch."""
    recipes = (meta.get("eval") or {}).get("dataset_recipe") or []
    if len(recipes) != 1:
        raise RuntimeError("final GPT-Neo workload must contain one dataset recipe")
    recipe = DatasetRecipe.from_mapping(recipes[0])
    if recipe.task != TASK:
        raise RuntimeError(f"unexpected T2-2 task: {recipe.task}")
    from kacobench.inputs.l2.materialized_l2 import select_materialization_item

    examples = load_examples(
        recipe,
        max_examples=2,
        cache_dir=data_root,
        allow_download=False,
    )
    if not examples:
        raise RuntimeError("ARC-Challenge official test split returned no rows")
    _, row = select_materialization_item(examples)
    if row.get("task") != TASK or not isinstance(row.get("choices"), list):
        raise RuntimeError("unexpected ARC-Challenge processed row schema")
    return row


def build_choice_batch(tokenizer: Any, row: dict[str, Any]) -> torch.Tensor:
    """Pack the four-choice batch exactly like the shared MC reduce path."""
    context = str(row["context"])
    choices = [str(choice) for choice in row["choices"]]
    encoded = [
        _encode_pair(tokenizer, context, DELIMITER + choice) for choice in choices
    ]
    wholes = [ctx + cont for ctx, cont in encoded]
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    batch = _pad_batch(wholes, int(pad_id))
    if batch.shape[0] != len(choices) or batch.shape[1] < 2:
        raise RuntimeError("GPT-Neo T2-2 multiple-choice batch geometry differs")
    return batch


# --------------------------------------------------------------------------- #
# Single-forward capture over all 32 mlp modules                              #
# --------------------------------------------------------------------------- #
def _capture(
    model: Any,
    batch: torch.Tensor,
    *,
    device: str,
) -> tuple[dict[int, dict[str, torch.Tensor]], list[int]]:
    """One FP32 forward; record mlp execution order and the selected depths.

    Every ``transformer.h[i].mlp`` gets a pre-hook that records its execution
    rank; the three selected layers additionally capture the post-ln_2 input and
    the pre-residual GPTNeoMLP output from the same trajectory.
    """
    captures: dict[int, dict[str, torch.Tensor]] = {layer: {} for layer in LAYERS}
    execution_order: list[int] = []
    handles = []
    for layer_index, block in enumerate(model.transformer.h):

        def order_pre(_module, _args, _kwargs, *, index=layer_index):
            execution_order.append(index)

        handles.append(block.mlp.register_forward_pre_hook(order_pre, with_kwargs=True))
    for layer_index in LAYERS:
        mlp = model.transformer.h[layer_index].mlp

        def mlp_pre(_module, args, kwargs, *, index=layer_index):
            hidden = args[0] if args else kwargs.get("hidden_states")
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"layer {index}: GPTNeoMLP input was not captured")
            captures[index]["x"] = hidden.detach().clone()

        def mlp_out(_module, _args, _kwargs, output, *, index=layer_index):
            branch = output[0] if isinstance(output, tuple) else output
            captures[index]["ffn_output"] = branch.detach().clone()

        handles.append(mlp.register_forward_pre_hook(mlp_pre, with_kwargs=True))
        handles.append(mlp.register_forward_hook(mlp_out, with_kwargs=True))

    input_ids = batch.to(device=device, dtype=torch.long)
    try:
        with torch.inference_mode():
            # Exact final L3 forward: bare positional input_ids, no attention_mask
            # (the shared reduce_multiple_choice path does not provide one).
            logits = model(input_ids).logits
    finally:
        for handle in handles:
            handle.remove()
    if not torch.isfinite(logits).all():
        raise RuntimeError("GPT-Neo T2-2 workload forward produced non-finite logits")
    for layer, values in captures.items():
        if set(values) != {"x", "ffn_output"}:
            raise RuntimeError(f"layer {layer}: incomplete GPTNeoMLP capture")
    return captures, execution_order


def _predict(weights: Mapping[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    ci: dict[str, Any] = {name: value for name, value in weights.items()}
    ci["x"] = x
    ci.update(SEMANTIC_SCALARS)
    with torch.no_grad():
        return positionwise_output({"operation": OPERATION}, ci, CAPTURE_DTYPE)


def _precision_context(
    *,
    weights: Mapping[str, torch.Tensor],
    activation: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    context = build_phase_precision_context(
        {"weights": dict(weights)},
        {"activations": dict(activation)},
        slot=SLOT,
        checkpoint=CHECKPOINT_ID,
        revision=REVISION,
        workload=FINAL_WORKLOAD,
        phase=FINAL_PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
        autocast_dtype=None,
        explicit_casts=(),
    )
    context["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: str(value.dtype).removeprefix("torch.")
                for name, value in sorted(activation.items())
            },
        },
    }
    return context


def build_panel_package(
    *,
    model: Any,
    capture: Mapping[int, Mapping[str, torch.Tensor]],
    asset_root: Path,
) -> None:
    weights_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    activations_by_depth: dict[str, dict[str, torch.Tensor]] = {}
    precision_contexts: dict[str, dict[str, Any]] = {}
    for role, layer_index in zip(DEPTH_ROLES, LAYERS, strict=True):
        captured = capture[layer_index]
        activation = {"x": _fp32(captured["x"])}
        expected = _fp32(captured["ffn_output"])
        weights = _mlp_weights(model, layer_index)
        predicted = _predict(weights, activation["x"])
        parity = _similarity(predicted, expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"T2-2 {CASE_ID}/{INPUT_ID} depth {role} (layer {layer_index}) "
                f"official parity failed: {parity}"
            )
        weights_by_depth[role] = weights
        activations_by_depth[role] = activation
        precision_contexts[role] = _precision_context(
            weights=weights, activation=activation
        )

    write_package(
        asset_root / PACKAGE_ID,
        package_id=PACKAGE_ID,
        source_id=SOURCE_ID,
        family=FAMILY,
        case_id=CASE_ID,
        input_id=INPUT_ID,
        operation=OPERATION,
        semantic_scalars=SEMANTIC_SCALARS,
        weights=weights_by_depth,
        activations=activations_by_depth,
        precision_contexts=precision_contexts,
        input_binding=INPUT_BINDING,
    )


def recapture(*, repo_root: Path, data_root: Path, asset_root: Path) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("GPT-Neo T2-2 panel capture requires CUDA; refusing to proxy")

    meta = _read_json(ROOT / FINAL_CASE)
    recipe = ModelRecipe.from_mapping(meta.get("model_recipe") or {})
    tokenizer = load_tokenizer(recipe, allow_download=False)
    row = select_first_arc_challenge_row(meta, data_root=data_root)
    batch = build_choice_batch(tokenizer, row)

    case_input = build_task_input(meta, repo_root, device="cuda", allow_download=False)
    model = case_input["module"]
    if model.training:
        raise RuntimeError("frozen GPT-Neo must be materialized in eval mode")
    if len(model.transformer.h) != EXPECTED_LAYERS:
        raise RuntimeError("GPT-Neo decoder-layer count differs")
    if model.config.activation_function != ACTIVATION_VARIANT:
        raise RuntimeError("GPT-Neo activation_function is not gelu_new")
    if any(parameter.dtype != CAPTURE_DTYPE for parameter in model.parameters()):
        raise RuntimeError("frozen GPT-Neo T2-2 panel capture requires FP32 parameters")

    capture, observed_order = _capture(model, batch, device="cuda")
    if observed_order != list(range(EXPECTED_LAYERS)):
        raise RuntimeError(f"GPT-Neo mlp execution order drifted: {observed_order}")

    build_panel_package(model=model, capture=capture, asset_root=asset_root)


def main() -> int:
    return run_capture_cli(recapture, repo_root=ROOT, data_root=None, asset_root=None)


if __name__ == "__main__":
    raise SystemExit(main())
