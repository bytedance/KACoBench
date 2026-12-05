#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare three MatterGen L2 packages from joint activation capture.

The trusted path loads the final official MatterGen checkpoint and the frozen
iteration-900 formal input (iteration 300 for public self-check), then runs one
``GemNetTDenoiser.forward``.  Hooks from that same forward capture the dynamic
periodic topology boundary and all four checkpoint interaction blocks.  This
script writes the three panel packages.
"""

from __future__ import annotations

import functools
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.l2_inputs.capture_manifest import write_package  # noqa: E402
from kacobench.evaluation.l2.frozen_l2_structures import (  # noqa: E402
    mattergen_periodic_neighbor_triplet_topology,
    mattergen_radial_edge_modulated_neighbor_sum,
    mattergen_triplet_basis_conditioned_edge_interaction,
)
from kacobench.inputs.l2.materialized_l2 import (  # noqa: E402
    build_phase_precision_context,
    materialization_panel_purpose,
    SELF_CHECK_PANEL_PURPOSE,
    selected_depth_roles,
    selected_eligible_ranks,
)
from kacobench.evaluation.l3.mattergen_denoiser import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    load_mattergen_denoiser_examples,
    load_official_denoiser,
    rebuild_official_batch,
)
from scripts.l2_inputs.capture_utils import run_capture_cli  # noqa: E402


SLOT = "C2"
INPUT_ID = "periodic_crystal_graph"
PHASE = "GemNetTDenoiser.forward"
SELF_CHECK = materialization_panel_purpose() == SELF_CHECK_PANEL_PURPOSE
ITERATION = 300 if SELF_CHECK else 900
WORKLOAD = (
    f"MatterGen {'self-check' if SELF_CHECK else 'formal'} iteration-{ITERATION} "
    "first-corrector-entry denoiser state"
)


def _cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu").contiguous()


def _native(value: torch.Tensor) -> torch.Tensor:
    return value.detach().contiguous()


def _cpu_mapping(value: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: _cpu(tensor) for name, tensor in value.items()}


def _clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    raise TypeError(f"unsupported captured MatterGen value: {type(value)!r}")


def _flatten_topology(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.cat([value.reshape(-1).to(torch.float32) for value in values])


def _eligible_count(module_kind: str) -> int:
    """One topology call per forward; four checkpoint interaction blocks."""
    return 1 if module_kind == "topology" else 4


def _parity(
    actual: torch.Tensor, expected: torch.Tensor, *, exact: bool = False
) -> dict[str, Any]:
    left = actual.detach().float().reshape(-1)
    right = expected.detach().float().reshape(-1)
    if left.shape != right.shape:
        raise ValueError(
            f"MatterGen parity shape differs: {left.shape} != {right.shape}"
        )
    delta = left - right
    relative = float(delta.norm() / right.norm().clamp_min(1e-30))
    maximum = float(delta.abs().max()) if delta.numel() else 0.0
    passed = (
        bool(torch.equal(left, right))
        if exact
        else bool(torch.allclose(left, right, atol=1e-4, rtol=1e-4))
    )
    return {
        "pass": passed,
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": maximum,
        "relative_l2": relative,
    }


@dataclass(frozen=True)
class Binding:
    case_id: str
    package_id: str
    source_id: str
    input_binding: Mapping[str, str]
    semantic_scalars: Mapping[str, Any]
    module_kind: str


BINDINGS = (
    Binding(
        case_id="periodic_neighbor_triplet_topology_construction",
        package_id="mattergen_c2_periodic_neighbor_triplet_topology_fp32_panel_v1",
        source_id="C2:microsoft-mattergen-base:periodic_neighbor_triplet_topology_construction",
        module_kind="topology",
        semantic_scalars={
            "operation": "periodic_neighbor_triplet_topology_construction"
        },
        input_binding={
            "cart_coords": "activations.cart_coords",
            "lattice": "activations.lattice",
            "num_atoms": "activations.num_atoms",
            "cutoff": "semantic_scalars.cutoff",
            "max_neighbors": "semantic_scalars.max_neighbors",
            "max_cell_images_per_dim": "semantic_scalars.max_cell_images_per_dim",
            "operation": "semantic_scalars.operation",
        },
    ),
    Binding(
        case_id="radial_edge_modulated_neighbor_sum",
        package_id="mattergen_c2_radial_edge_modulated_neighbor_sum_fp32_panel_v1",
        source_id="C2:microsoft-mattergen-base:radial_edge_modulated_neighbor_sum",
        module_kind="radial",
        semantic_scalars={"operation": "radial_edge_modulated_neighbor_sum"},
        input_binding={
            "edge_messages": "activations.edge_messages",
            "radial_features": "activations.radial_features",
            "target_index": "activations.target_index",
            "num_nodes": "activations.num_nodes",
            "radial_projection_weight": "weights.radial_projection_weight",
            "sum_scale_factor": "weights.sum_scale_factor",
            "operation": "semantic_scalars.operation",
        },
    ),
    Binding(
        case_id="triplet_basis_conditioned_edge_interaction",
        package_id="mattergen_c2_triplet_basis_conditioned_edge_interaction_fp32_panel_v1",
        source_id="C2:microsoft-mattergen-base:triplet_basis_conditioned_edge_interaction",
        module_kind="triplet",
        semantic_scalars={
            "operation": "triplet_basis_conditioned_edge_interaction",
            "scaled_silu_factor": 1.0 / 0.6,
            "merge_scale_factor": 1.0 / math.sqrt(2.0),
        },
        input_binding={
            **{
                name: f"activations.{name}"
                for name in (
                    "edge_messages",
                    "radial_basis",
                    "circular_rbf",
                    "circular_sph",
                    "triplet_ragged_index",
                    "symmetric_swap_index",
                    "triplet_input_edge",
                    "triplet_output_edge",
                )
            },
            **{
                name: f"weights.{name}"
                for name in (
                    "dense_ba_weight",
                    "radial_projection_weight",
                    "down_projection_weight",
                    "bilinear_weight",
                    "up_ca_weight",
                    "up_ac_weight",
                    "radial_scale_factor",
                    "circular_scale_factor",
                )
            },
            "scaled_silu_factor": "semantic_scalars.scaled_silu_factor",
            "merge_scale_factor": "semantic_scalars.merge_scale_factor",
            "operation": "semantic_scalars.operation",
        },
    ),
)


def _capture_one_forward(
    denoiser: Any, state: Mapping[str, torch.Tensor], timestep: torch.Tensor
) -> dict[str, Any]:
    gemnet = denoiser.gemnet
    captures: dict[str, Any] = {
        "radial": {},
        "triplet": {},
        "orders": {"radial": [], "triplet": []},
    }
    handles = []
    original_graph = gemnet.generate_interaction_graph

    def graph_wrapper(*args: Any, **kwargs: Any) -> Any:
        if "topology" in captures:
            raise RuntimeError(
                "MatterGen generate_interaction_graph executed more than once"
            )
        output = original_graph(*args, **kwargs)
        captures["topology"] = {
            "inputs": tuple(_clone(value) for value in args[:3]),
            "output": tuple(_clone(value) for value in output),
        }
        return output

    gemnet.generate_interaction_graph = graph_wrapper
    for index, block in enumerate(gemnet.int_blocks):

        def atom_pre(
            _module: Any, args: tuple[Any, ...], *, layer: int = index
        ) -> None:
            captures["orders"]["radial"].append(layer)
            captures["radial"].setdefault(layer, {})["inputs"] = tuple(
                _clone(x) for x in args
            )

        def scale_out(
            _module: Any, _args: tuple[Any, ...], output: Any, *, layer: int = index
        ) -> None:
            captures["radial"].setdefault(layer, {})["output"] = _clone(output)

        def triplet_pre(
            _module: Any, args: tuple[Any, ...], *, layer: int = index
        ) -> None:
            captures["orders"]["triplet"].append(layer)
            captures["triplet"].setdefault(layer, {})["inputs"] = tuple(
                _clone(x) for x in args
            )

        def triplet_out(
            _module: Any, _args: tuple[Any, ...], output: Any, *, layer: int = index
        ) -> None:
            captures["triplet"].setdefault(layer, {})["output"] = _clone(output)

        handles.extend(
            (
                block.atom_update.register_forward_pre_hook(atom_pre),
                block.atom_update.scale_sum.register_forward_hook(scale_out),
                block.trip_interaction.register_forward_pre_hook(triplet_pre),
                block.trip_interaction.register_forward_hook(triplet_out),
            )
        )
    batch = rebuild_official_batch(state, timestep).to("cuda")
    try:
        with torch.inference_mode():
            output = denoiser(batch, timestep)
    finally:
        gemnet.generate_interaction_graph = original_graph
        for handle in handles:
            handle.remove()
    if captures["orders"] != {"radial": [0, 1, 2, 3], "triplet": [0, 1, 2, 3]}:
        raise RuntimeError(
            f"MatterGen direct-hook census drifted: {captures['orders']}"
        )
    if (
        "topology" not in captures
        or set(captures["radial"]) != set(range(4))
        or set(captures["triplet"]) != set(range(4))
    ):
        raise RuntimeError("MatterGen joint capture is incomplete")
    captures["denoiser_output_finite"] = all(
        bool(value.isfinite().all())
        for value in output.to_dict().values()
        if isinstance(value, torch.Tensor) and value.is_floating_point()
    )
    return captures


def _precision(
    *,
    weights: Mapping[str, torch.Tensor] | None,
    activations: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    roles: list[Mapping[str, Mapping[str, torch.Tensor]]] = [
        {"activations": activations}
    ]
    if weights is not None:
        roles.insert(0, {"weights": weights})
    value = build_phase_precision_context(
        *roles,
        slot=SLOT,
        checkpoint=MODEL_ID,
        revision=MODEL_REVISION,
        workload=WORKLOAD,
        phase=PHASE,
        autocast_enabled=False,
        autocast_device_type="cuda",
    )
    value["activation_directions"] = {
        "boundary_inputs": {
            "tensor_dtypes": {
                name: str(t.dtype).removeprefix("torch.")
                for name, t in sorted(activations.items())
            },
        },
    }
    return value


def _binding_values(
    binding: Binding, gemnet: Any, captures: Mapping[str, Any]
) -> list[dict[str, Any]]:
    values = []
    for rank in selected_eligible_ranks(_eligible_count(binding.module_kind)):
        if binding.module_kind == "topology":
            cart, lattice, num_atoms = captures["topology"]["inputs"]
            native_activations = {
                "cart_coords": _native(cart),
                "lattice": _native(lattice),
                "num_atoms": _native(num_atoms),
            }
            native_weights = None
            scalars = {
                "cutoff": float(gemnet.cutoff),
                "max_neighbors": int(gemnet.max_neighbors),
                "max_cell_images_per_dim": int(gemnet.max_cell_images_per_dim),
            }
            native_expected = _native(_flatten_topology(captures["topology"]["output"]))
            with torch.inference_mode():
                predicted = mattergen_periodic_neighbor_triplet_topology(
                    {**native_activations, **scalars},
                    torch.float32,
                )
            parity = _parity(predicted, native_expected)
        elif binding.module_kind == "radial":
            module = gemnet.int_blocks[rank].atom_update
            h, messages, radial, target = captures["radial"][rank]["inputs"]
            native_activations = {
                "edge_messages": _native(messages),
                "radial_features": _native(radial),
                "target_index": _native(target),
                "num_nodes": torch.tensor(
                    [h.shape[0]],
                    dtype=torch.int64,
                    device=h.device,
                ),
            }
            native_weights = {
                "radial_projection_weight": _native(module.dense_rbf.linear.weight),
                "sum_scale_factor": _native(module.scale_sum.scale_factor).reshape(1),
            }
            scalars = {}
            native_expected = _native(captures["radial"][rank]["output"])
            predicted = mattergen_radial_edge_modulated_neighbor_sum(
                {**native_activations, **native_weights},
                torch.float32,
            )
            parity = _parity(predicted, native_expected)
        else:
            module = gemnet.int_blocks[rank].trip_interaction
            messages, radial, circular, ragged, swap, input_edge, output_edge = (
                captures["triplet"][rank]["inputs"]
            )
            native_activations = {
                "edge_messages": _native(messages),
                "radial_basis": _native(radial),
                "circular_rbf": _native(circular[0]),
                "circular_sph": _native(circular[1]),
                "triplet_ragged_index": _native(ragged),
                "symmetric_swap_index": _native(swap),
                "triplet_input_edge": _native(input_edge),
                "triplet_output_edge": _native(output_edge),
            }
            native_weights = {
                "dense_ba_weight": _native(module.dense_ba.linear.weight),
                "radial_projection_weight": _native(module.mlp_rbf.linear.weight),
                "down_projection_weight": _native(module.down_projection.linear.weight),
                "bilinear_weight": _native(module.mlp_cbf.weight),
                "up_ca_weight": _native(module.up_projection_ca.linear.weight),
                "up_ac_weight": _native(module.up_projection_ac.linear.weight),
                "radial_scale_factor": _native(module.scale_rbf.scale_factor).reshape(
                    1
                ),
                "circular_scale_factor": _native(
                    module.scale_cbf_sum.scale_factor
                ).reshape(1),
            }
            scalars = {}
            native_expected = _native(captures["triplet"][rank]["output"])
            predicted = mattergen_triplet_basis_conditioned_edge_interaction(
                {**native_activations, **native_weights, **binding.semantic_scalars},
                torch.float32,
            )
            parity = _parity(predicted, native_expected)
        if not parity["pass"]:
            raise RuntimeError(
                f"MatterGen {binding.case_id} rank {rank} official parity failed: {parity}"
            )
        values.append(
            {
                "activations": _cpu_mapping(native_activations),
                "weights": None
                if native_weights is None
                else _cpu_mapping(native_weights),
                "depth_scalars": scalars,
            }
        )
    return values


def _build_package(
    binding: Binding,
    *,
    gemnet: Any,
    captures: Mapping[str, Any],
    asset_root: Path,
) -> None:
    rows = _binding_values(binding, gemnet, captures)
    roles = selected_depth_roles(_eligible_count(binding.module_kind))
    if len(roles) != len(rows):
        raise RuntimeError("MatterGen depth-role selection differs")
    activations_by_depth = {
        role: row["activations"] for role, row in zip(roles, rows, strict=True)
    }
    weights_by_depth = (
        None
        if rows[0]["weights"] is None
        else {role: row["weights"] for role, row in zip(roles, rows, strict=True)}
    )
    depth_scalars = {
        role: row["depth_scalars"]
        for role, row in zip(roles, rows, strict=True)
        if row["depth_scalars"]
    }
    write_package(
        asset_root / binding.package_id,
        package_id=binding.package_id,
        source_id=binding.source_id,
        family="irregular_neighborhood_aggregation",
        case_id=binding.case_id,
        input_id=INPUT_ID,
        operation=binding.case_id,
        semantic_scalars=binding.semantic_scalars,
        activations=activations_by_depth,
        weights=weights_by_depth,
        precision_contexts={
            role: _precision(weights=row["weights"], activations=row["activations"])
            for role, row in zip(roles, rows, strict=True)
        },
        depth_semantic_scalars=depth_scalars or None,
        input_binding=binding.input_binding,
    )


def materialize(
    *,
    meta: Path,
    checkpoint_dir: Path,
    source_root: Path,
    data_root: Path,
    asset_root: Path,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("MatterGen C2 materialization requires CUDA")
    meta_value = json.loads(meta.read_text(encoding="utf-8"))
    os.environ["KACO_DATASET_CACHE"] = str(data_root.resolve())
    examples = load_mattergen_denoiser_examples(meta_value, self_check=SELF_CHECK)
    matches = [
        row
        for row in examples["mattergen_denoiser_forward_parity"]
        if row["iteration_one_based"] == ITERATION
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"MatterGen selected panel does not bind iteration {ITERATION} exactly once"
        )
    example = matches[0]
    wrapper = load_official_denoiser(
        meta_value,
        checkpoint_dir=checkpoint_dir,
        source_root=source_root,
        device="cuda",
    )
    state = {name: value.to("cuda") for name, value in example["state"].items()}
    timestep = example["timestep"].to("cuda")
    captures = _capture_one_forward(wrapper.denoiser, state, timestep)
    if not captures["denoiser_output_finite"]:
        raise RuntimeError("MatterGen final L3 forward produced a non-finite output")
    for binding in BINDINGS:
        _build_package(
            binding,
            gemnet=wrapper.denoiser.gemnet,
            captures=captures,
            asset_root=asset_root,
        )


def main() -> int:
    return run_capture_cli(
        functools.partial(
            materialize,
            meta=ROOT
            / "cases/l3/chemistry_materials/mattergen_base_denoiser/interface/meta.json",
        ),
        checkpoint_dir=None,
        source_root=None,
        data_root=None,
        asset_root=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
