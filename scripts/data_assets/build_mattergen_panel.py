#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Split a fresh official MatterGen trajectory capture into the C2 formal panel.

The source capture must have been written by the pinned v1.0.3 sampler hook after
the C2 protocol was frozen.  This authoring step reads numeric arrays with
``allow_pickle=False`` and separates candidate-visible inputs from evaluator-only
reference heads.  It never accepts or emits Python/PyG/object serialization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


SEED = 20260821
ITERATIONS = (100, 500, 900)
BATCH_SIZE = 8
SAMPLING_STEPS = 1000
CALLS_PER_ITERATION = 2
STATE_FIELDS = (
    "pos",
    "cell",
    "atomic_numbers",
    "num_atoms",
    "num_nodes",
    "batch",
    "ptr",
)
REFERENCE_FIELDS = ("pos", "cell", "atomic_numbers")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_npz(path: Path, arrays: dict[str, Any], np: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _binding(path: Path, *, root: Path, arrays: dict[str, Any]) -> dict[str, Any]:
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "allow_pickle": False,
        "array_count": len(arrays),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--manifest-output", required=True, type=Path)
    args = parser.parse_args()

    import numpy as np

    capture = args.capture.resolve()
    arrays: dict[str, Any] = {}
    with np.load(capture, allow_pickle=False) as archive:
        for key in archive.files:
            value = archive[key]
            if not bool(np.isfinite(value).all()):
                raise ValueError(f"C2 capture contains non-finite values: {key}")
            arrays[key] = value.copy()

    expected_meta = {
        "meta_seed": [SEED],
        "meta_batch_size": [BATCH_SIZE],
        "meta_sampling_steps": [SAMPLING_STEPS],
        "meta_target_iterations": list(ITERATIONS),
    }
    for key, expected in expected_meta.items():
        if (
            key not in arrays
            or arrays[key].dtype != np.int64
            or arrays[key].tolist() != expected
        ):
            raise ValueError(f"C2 capture metadata differs: {key}")

    input_arrays = {
        key: value for key, value in arrays.items() if key.startswith("meta_")
    }
    reference_arrays: dict[str, Any] = {}
    inventories: list[dict[str, Any]] = []
    frozen_num_atoms: list[int] | None = None
    for iteration in ITERATIONS:
        source_prefix = f"iteration_{iteration}"
        formal_prefix = f"state_{iteration}"
        state: dict[str, Any] = {}
        output: dict[str, Any] = {}
        for name in STATE_FIELDS:
            state[name] = arrays[f"{source_prefix}__state__{name}"]
        for name in REFERENCE_FIELDS:
            output[name] = arrays[f"{source_prefix}__official_output__{name}"]
        timestep = arrays[f"{source_prefix}__t"]
        call_index = arrays[f"{source_prefix}__model_call_index"]

        num_nodes = int(state["num_nodes"].item())
        num_atoms = [int(value) for value in state["num_atoms"].reshape(-1).tolist()]
        if frozen_num_atoms is None:
            frozen_num_atoms = num_atoms
        elif num_atoms != frozen_num_atoms:
            raise ValueError(
                "C2 trajectory changed crystal sizes across selected states"
            )
        for name in STATE_FIELDS:
            input_arrays[f"{formal_prefix}__{name}"] = state[name]
        for name in REFERENCE_FIELDS:
            reference_arrays[f"{formal_prefix}__{name}"] = output[name]
        if not np.all(timestep == timestep[0]):
            raise ValueError(f"C2 timestep differs within the batch: {iteration}")
        if int(call_index[0]) != (iteration - 1) * CALLS_PER_ITERATION:
            raise ValueError(
                f"C2 first corrector-entry call index differs: {iteration}"
            )
        input_arrays[f"{formal_prefix}__timestep"] = timestep
        input_arrays[f"{formal_prefix}__model_call_index"] = call_index
        inventories.append(
            {
                "iteration_one_based": iteration,
                "model_call_index_zero_based": int(call_index[0]),
                "call_role": "corrector-entry first denoiser call",
                "timestep": float(timestep[0]),
                "batch_size": BATCH_SIZE,
                "num_atoms_per_crystal": num_atoms,
                "total_atoms": num_nodes,
                "input_shapes": {
                    name: list(value.shape) for name, value in state.items()
                },
                "reference_shapes": {
                    name: list(value.shape) for name, value in output.items()
                },
            }
        )

    output_root = args.output_root.resolve()
    input_path = output_root / "formal_inputs.npz"
    reference_path = output_root / "evaluator_only" / "formal_references.npz"
    _atomic_npz(input_path, input_arrays, np)
    _atomic_npz(reference_path, reference_arrays, np)

    manifest = {
        "artifact_kind": "mattergen_denoiser_formal_panel",
        "schema_version": 1,
        "dataset_key": output_root.name,
        "slot_id": "C2",
        "source": {
            "model": "microsoft/mattergen:checkpoints/mattergen_base",
            "checkpoint_revision": "ea430eab64b80855029c2941b9fda15f245a771a",
            "source_revision": "842ffe735f7d06cec89d56aa23d9f001e1124b30",
            "fresh_authoring_capture_path": os.path.relpath(
                capture, args.manifest_output.parent
            ),
            "fresh_authoring_capture_bytes": capture.stat().st_size,
            "fresh_authoring_capture_sha256": _sha256(capture),
            "seed": SEED,
            "sampling_steps": SAMPLING_STEPS,
        },
        "formal_protocol": {
            "phase": "GemNetTDenoiser.forward",
            "iterations_one_based": list(ITERATIONS),
            "call_role": "first corrector-entry denoiser call",
            "batch_size": BATCH_SIZE,
            "output_heads": list(REFERENCE_FIELDS),
            "dtype": "float32",
            "metric": "three_head_tensor_parity_all_pass",
            "atol": 1e-4,
            "rtol": 1e-4,
        },
        "processed": {
            "input": _binding(input_path, root=output_root, arrays=input_arrays),
            "reference": {
                **_binding(reference_path, root=output_root, arrays=reference_arrays),
                "evaluator_only": True,
            },
            "states": inventories,
        },
        "serialization": {
            "format": "NumPy NPZ numeric arrays only",
            "allow_pickle": False,
            "candidate_input_and_trusted_reference_separate": True,
            "contains_python_pyg_chemgraph_or_object_arrays": False,
        },
        "optional_self_check": {"status": "PENDING_INDEPENDENT_REAL_SAMPLER_STATE"},
        "status": "PASS_FORMAL_CORE_SELF_CHECK_PENDING",
    }
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
