# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only carrier and trusted scorer for R1 Octo action fidelity."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Mapping


SEED_COUNT = 4
ACTION_HORIZON = 4
ACTION_DIMENSION = 7
INSTRUCTION_CLASS_COUNT = 4
REFERENCE_SEED_ROOT = 1111


def reference_seeds(expected_count: int):
    """Public preparation recipe for the open-source Octo reference actions."""
    import numpy as np

    rng = np.random.default_rng(
        np.random.SeedSequence([REFERENCE_SEED_ROOT, expected_count])
    )
    return (
        rng.choice(
            np.iinfo(np.int32).max, size=expected_count * SEED_COUNT, replace=False
        )
        .astype(np.int32)
        .reshape(expected_count, SEED_COUNT)
    )


def verify_panel_member(
    path: Path, identity: Mapping[str, Any], *, expected_count: int
) -> None:
    """Check member availability and the reference generation seed recipe."""
    import numpy as np

    if path.name != identity.get("relative_path") or not path.is_file():
        raise OctoActionProtocolError(f"Octo panel member missing or misnamed: {path}")
    if identity.get("generation") == {
        "seed_root": REFERENCE_SEED_ROOT,
        "recipe": "octo_reference_v3",
    }:
        trusted = load_trusted_panel(path, expected_count=expected_count)
        if not np.array_equal(trusted.seeds, reference_seeds(expected_count)):
            raise OctoActionProtocolError(
                "Octo reference seeds differ; rerun prepare_assets.sh"
            )


class OctoActionProtocolError(ValueError):
    """Raised when an R1 public input, carrier, or trusted artifact drifts."""


@dataclass(frozen=True)
class PublicActionPanel:
    tensors: Mapping[str, Any]

    @property
    def count(self) -> int:
        return int(self.tensors["sample_index"].shape[0])


@dataclass(frozen=True)
class TrustedActionPanel:
    actions: Any
    sample_index: Any
    instruction_class: Any
    seeds: Any


PUBLIC_SCHEMA = {
    "sample_index": ((None,), "int32"),
    "instruction_class": ((None,), "int32"),
    "observation_image_primary": ((None, 2, 256, 256, 3), "uint8"),
    "observation_image_wrist": ((None, 2, 128, 128, 3), "uint8"),
    "observation_proprio": ((None, 2, 8), "float32"),
    "observation_timestep": ((None, 2), "int32"),
    "observation_pad_mask": ((None, 2), "bool"),
    "observation_pad_image_primary": ((None, 2), "bool"),
    "observation_pad_image_wrist": ((None, 2), "bool"),
    "observation_pad_proprio": ((None, 2), "bool"),
    "observation_pad_timestep": ((None, 2), "bool"),
    "task_image_primary": ((None, 256, 256, 3), "uint8"),
    "task_image_wrist": ((None, 128, 128, 3), "uint8"),
    "task_language_input_ids": ((None, 16), "int32"),
    "task_language_attention_mask": ((None, 16), "int32"),
    "task_pad_image_primary": ((None,), "bool"),
    "task_pad_image_wrist": ((None,), "bool"),
    "task_pad_language_instruction": ((None,), "bool"),
    "task_pad_proprio": ((None,), "bool"),
    "task_pad_timestep": ((None,), "bool"),
}


def _dense_array(value: Any, *, name: str, shape: tuple[int | None, ...], dtype: str):
    import numpy as np

    if type(value) is not np.ndarray or value.dtype.hasobject:
        raise OctoActionProtocolError(f"{name} must be a dense non-object ndarray")
    if value.dtype.name != dtype:
        raise OctoActionProtocolError(f"{name} dtype must be {dtype}")
    if value.ndim != len(shape) or any(
        expected is not None and value.shape[index] != expected
        for index, expected in enumerate(shape)
    ):
        raise OctoActionProtocolError(f"{name} shape differs: {value.shape}")
    if value.dtype.kind == "f" and not bool(np.isfinite(value).all()):
        raise OctoActionProtocolError(f"{name} contains NaN/Inf")
    return np.ascontiguousarray(value)


def validate_public_tensors(
    tensors: Mapping[str, Any], *, expected_count: int
) -> PublicActionPanel:
    import numpy as np

    if set(tensors) != set(PUBLIC_SCHEMA):
        raise OctoActionProtocolError("R1 public tensor member universe differs")
    validated = {
        key: _dense_array(tensors[key], name=key, shape=shape, dtype=dtype)
        for key, (shape, dtype) in PUBLIC_SCHEMA.items()
    }
    panel = PublicActionPanel(validated)
    if panel.count != expected_count:
        raise OctoActionProtocolError("R1 public panel cardinality differs")
    expected_index = np.arange(expected_count, dtype=np.int32)
    if not np.array_equal(validated["sample_index"], expected_index):
        raise OctoActionProtocolError("R1 public sample order differs")
    classes = validated["instruction_class"]
    if set(map(int, classes.tolist())) != set(range(INSTRUCTION_CLASS_COUNT)):
        raise OctoActionProtocolError("R1 instruction classes differ")
    return panel


def load_public_panel(path: str | Path, *, expected_count: int) -> PublicActionPanel:
    import numpy as np

    with np.load(Path(path), allow_pickle=False) as archive:
        tensors = {key: archive[key] for key in archive.files}
    return validate_public_tensors(tensors, expected_count=expected_count)


def load_trusted_panel(path: str | Path, *, expected_count: int) -> TrustedActionPanel:
    import numpy as np

    with np.load(Path(path), allow_pickle=False) as archive:
        if set(archive.files) != {
            "actions",
            "sample_index",
            "instruction_class",
            "seeds",
        }:
            raise OctoActionProtocolError("R1 trusted tensor member universe differs")
        actions = _dense_array(
            archive["actions"],
            name="actions",
            shape=(expected_count, SEED_COUNT, ACTION_HORIZON, ACTION_DIMENSION),
            dtype="float32",
        )
        sample_index = _dense_array(
            archive["sample_index"],
            name="sample_index",
            shape=(expected_count,),
            dtype="int32",
        )
        instruction_class = _dense_array(
            archive["instruction_class"],
            name="instruction_class",
            shape=(expected_count,),
            dtype="int32",
        )
        seeds = _dense_array(
            archive["seeds"],
            name="seeds",
            shape=(expected_count, SEED_COUNT),
            dtype="int32",
        )
    if not np.array_equal(sample_index, np.arange(expected_count, dtype=np.int32)):
        raise OctoActionProtocolError("R1 trusted sample order differs")
    if np.unique(seeds).size != seeds.size:
        raise OctoActionProtocolError("R1 trusted PRNG seeds must be unique per call")
    return TrustedActionPanel(actions, sample_index, instruction_class, seeds)


def public_row(panel: PublicActionPanel, index: int) -> dict[str, Any]:
    if (
        type(index) is not int
        or isinstance(index, bool)
        or not 0 <= index < panel.count
    ):
        raise OctoActionProtocolError("R1 public row index is outside the panel")
    return {key: value[index] for key, value in panel.tensors.items()}


def model_inputs(row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project one frozen tensor row into the exact Octo v0.1.0 model ABI."""
    import numpy as np

    if set(row) != set(PUBLIC_SCHEMA):
        raise OctoActionProtocolError("R1 public row schema differs")

    def batch(key: str):
        return np.ascontiguousarray(row[key][None])

    observation = {
        "image_primary": batch("observation_image_primary"),
        "image_wrist": batch("observation_image_wrist"),
        "proprio": batch("observation_proprio"),
        "timestep": batch("observation_timestep"),
        "pad_mask": batch("observation_pad_mask"),
        "pad_mask_dict": {
            "image_primary": batch("observation_pad_image_primary"),
            "image_wrist": batch("observation_pad_image_wrist"),
            "proprio": batch("observation_pad_proprio"),
            "timestep": batch("observation_pad_timestep"),
        },
    }
    task = {
        "image_primary": batch("task_image_primary"),
        "image_wrist": batch("task_image_wrist"),
        "language_instruction": {
            "input_ids": batch("task_language_input_ids"),
            "attention_mask": batch("task_language_attention_mask"),
        },
        "pad_mask_dict": {
            "image_primary": batch("task_pad_image_primary"),
            "image_wrist": batch("task_pad_image_wrist"),
            "language_instruction": batch("task_pad_language_instruction"),
            "proprio": batch("task_pad_proprio"),
            "timestep": batch("task_pad_timestep"),
        },
        "proprio": np.zeros((1, 8), dtype=np.float32),
        "timestep": np.zeros((1,), dtype=np.int32),
    }
    return observation, task


def run_action_panel(
    public: PublicActionPanel,
    seeds: Any,
    forward: Callable[[Mapping[str, Any], Mapping[str, Any], int], Any],
) -> Any:
    import numpy as np

    seed_panel = _dense_array(
        seeds,
        name="Octo PRNG seeds",
        shape=(public.count, SEED_COUNT),
        dtype="int32",
    )
    if np.unique(seed_panel).size != seed_panel.size:
        raise OctoActionProtocolError("R1 PRNG seeds must be unique per call")
    outputs = np.empty(
        (public.count, SEED_COUNT, ACTION_HORIZON, ACTION_DIMENSION),
        dtype=np.float32,
    )
    for row_index in range(public.count):
        observation, task = model_inputs(public_row(public, row_index))
        for seed_index, seed in enumerate(seed_panel[row_index]):
            value = np.asarray(forward(observation, task, int(seed)))
            value = _dense_array(
                value,
                name="Octo action carrier",
                shape=(ACTION_HORIZON, ACTION_DIMENSION),
                dtype="float32",
            )
            outputs[row_index, seed_index] = value
    return outputs


def trusted_action_fidelity(
    public: PublicActionPanel,
    trusted: TrustedActionPanel,
    candidate_actions: Any,
) -> dict[str, Any]:
    import numpy as np

    candidate = _dense_array(
        candidate_actions,
        name="candidate_actions",
        shape=(public.count, SEED_COUNT, ACTION_HORIZON, ACTION_DIMENSION),
        dtype="float32",
    )
    if public.count != trusted.actions.shape[0]:
        raise OctoActionProtocolError("R1 public/trusted cardinality differs")
    for name, observed in (
        ("sample_index", trusted.sample_index),
        ("instruction_class", trusted.instruction_class),
    ):
        if not np.array_equal(public.tensors[name], observed):
            raise OctoActionProtocolError(f"R1 public/trusted {name} binding differs")
    squared = np.square(
        candidate.astype(np.float64) - trusted.actions.astype(np.float64)
    )
    per_example_rmse = np.sqrt(np.mean(squared, axis=(1, 2, 3)))
    classes = public.tensors["instruction_class"]
    per_class_rmse: dict[str, float] = {}
    per_class_relative_l2: dict[str, float] = {}
    for class_index in range(INSTRUCTION_CLASS_COUNT):
        selected_mask = classes == class_index
        selected_rmse = per_example_rmse[selected_mask]
        if selected_rmse.size == 0:
            raise OctoActionProtocolError("R1 scorer found an empty instruction class")
        per_class_rmse[str(class_index)] = float(
            math.fsum(map(float, selected_rmse)) / selected_rmse.size
        )
        selected_candidate = candidate[selected_mask].astype(np.float64)
        selected_reference = trusted.actions[selected_mask].astype(np.float64)
        numerator = float(
            np.linalg.norm((selected_candidate - selected_reference).reshape(-1))
        )
        denominator = float(np.linalg.norm(selected_reference.reshape(-1)))
        per_class_relative_l2[str(class_index)] = (
            numerator / denominator
            if denominator != 0.0
            else (0.0 if numerator == 0.0 else float("inf"))
        )
    macro_rmse = float(math.fsum(per_class_rmse.values()) / INSTRUCTION_CLASS_COUNT)
    macro_relative_l2 = float(
        math.fsum(per_class_relative_l2.values()) / INSTRUCTION_CLASS_COUNT
    )
    return {
        "metric": "four_instruction_class_macro_relative_l2",
        "relative_l2": macro_relative_l2,
        "rmse": macro_rmse,
        "per_instruction_class_relative_l2": per_class_relative_l2,
        "per_instruction_class_rmse": per_class_rmse,
        "examples": public.count,
        "seeds_per_example": SEED_COUNT,
        "action_horizon": ACTION_HORIZON,
        "action_dimension": ACTION_DIMENSION,
    }


def validate_action_carrier(actions: Any, *, expected_count: int):
    """Validate and detach the sole worker-to-evaluator R1 carrier."""
    return _dense_array(
        actions,
        name="candidate_actions",
        shape=(expected_count, SEED_COUNT, ACTION_HORIZON, ACTION_DIMENSION),
        dtype="float32",
    )


__all__ = [
    "ACTION_DIMENSION",
    "ACTION_HORIZON",
    "INSTRUCTION_CLASS_COUNT",
    "SEED_COUNT",
    "OctoActionProtocolError",
    "PublicActionPanel",
    "TrustedActionPanel",
    "load_public_panel",
    "load_trusted_panel",
    "validate_public_tensors",
    "validate_action_carrier",
    "model_inputs",
    "public_row",
    "run_action_panel",
    "trusted_action_fidelity",
]
