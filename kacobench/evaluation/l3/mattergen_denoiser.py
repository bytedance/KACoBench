# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""C2 MatterGen ``GemNetTDenoiser.forward`` relative-L2 fidelity route."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from kacobench import asset_paths
from kacobench.evaluation.checkpoint import ModelRecipe


FAMILY = "mattergen_denoiser"
TASK = "mattergen_denoiser_forward_parity"
MODEL_ID = "microsoft/mattergen:checkpoints/mattergen_base"
MODEL_REVISION = "ea430eab64b80855029c2941b9fda15f245a771a"
SOURCE_REPOSITORY = "https://github.com/microsoft/mattergen.git"
SOURCE_TAG = "v1.0.3"
SOURCE_REVISION = "842ffe735f7d06cec89d56aa23d9f001e1124b30"
EXPECTED_PARAMETER_COUNT = 44_562_043
EXPECTED_BATCH_SIZE = 8
EXPECTED_ATOM_LOGITS = 101
MAX_TOTAL_NODES = 4096
MAX_CARRIER_VALUES = 2_000_000
FORMAL_DATASET_KEY = "mattergen_denoiser_panel"
FORMAL_ITERATIONS = (100, 500, 900)
SELF_CHECK_ITERATION = 300

# Files needed to load the pinned source checkout.
SOURCE_FILES = (
    "mattergen/denoiser.py",
    "mattergen/diffusion/lightning_module.py",
    "mattergen/generator.py",
    "mattergen/conf/lightning_module/diffusion_module/model/mattergen.yaml",
)

INPUT_FIELDS = frozenset(
    {
        "pos",
        "cell",
        "atomic_numbers",
        "num_atoms",
        "num_nodes",
        "batch",
        "ptr",
    }
)
OUTPUT_FIELDS = ("atomic_numbers", "cell", "pos")


class MatterGenInterfaceError(ValueError):
    pass


def _validate_state(state: Mapping[str, Any], timestep: Any) -> None:
    import torch

    if type(state) is not dict or set(state) != INPUT_FIELDS:
        raise MatterGenInterfaceError("MatterGen input field set differs")
    if (
        any(type(value) is not torch.Tensor for value in state.values())
        or type(timestep) is not torch.Tensor
    ):
        raise MatterGenInterfaceError("MatterGen interface accepts exact tensors only")
    for name, value in (*state.items(), ("timestep", timestep)):
        if value.layout is not torch.strided or not value.is_contiguous():
            raise MatterGenInterfaceError(
                f"MatterGen {name} must be dense and contiguous"
            )

    integers = ("atomic_numbers", "num_atoms", "num_nodes", "batch", "ptr")
    if any(state[name].dtype is not torch.int64 for name in integers):
        raise MatterGenInterfaceError("MatterGen structural tensors must be int64")
    if any(
        value.dtype is not torch.float32
        for value in (state["pos"], state["cell"], timestep)
    ):
        raise MatterGenInterfaceError(
            "MatterGen model-phase floating inputs must be fp32"
        )
    if state["num_nodes"].shape != ():
        raise MatterGenInterfaceError("num_nodes must be one int64 scalar")

    num_nodes = int(state["num_nodes"].item())
    num_atoms = state["num_atoms"].reshape(-1)
    ptr = state["ptr"].reshape(-1)
    batch = state["batch"].reshape(-1)
    if not 1 <= num_nodes <= MAX_TOTAL_NODES:
        raise MatterGenInterfaceError(
            "MatterGen total node count is outside the interface bound"
        )
    if tuple(num_atoms.shape) != (EXPECTED_BATCH_SIZE,) or bool((num_atoms <= 0).any()):
        raise MatterGenInterfaceError("MatterGen requires eight non-empty crystals")
    if tuple(ptr.shape) != (EXPECTED_BATCH_SIZE + 1,):
        raise MatterGenInterfaceError("MatterGen ptr geometry differs")
    if int(ptr[0]) != 0 or int(ptr[-1]) != num_nodes:
        raise MatterGenInterfaceError("MatterGen ptr endpoints differ")
    if (
        not bool(torch.equal(ptr[1:] - ptr[:-1], num_atoms))
        or batch.numel() != num_nodes
    ):
        raise MatterGenInterfaceError("MatterGen batch geometry differs")
    for index, (start, stop) in enumerate(zip(ptr[:-1].tolist(), ptr[1:].tolist())):
        if not bool(
            torch.equal(batch[start:stop], torch.full_like(batch[start:stop], index))
        ):
            raise MatterGenInterfaceError(
                "MatterGen batch indices differ from ptr segments"
            )
    if state["pos"].shape != (num_nodes, 3) or state["atomic_numbers"].shape != (
        num_nodes,
    ):
        raise MatterGenInterfaceError("MatterGen node tensor geometry differs")
    if state["cell"].shape != (EXPECTED_BATCH_SIZE, 3, 3):
        raise MatterGenInterfaceError("MatterGen cell geometry differs")
    if timestep.shape != (EXPECTED_BATCH_SIZE,):
        raise MatterGenInterfaceError("MatterGen timestep geometry differs")
    # MatterGen uses 1-based element ids and reserves 101 for the released
    # mask-diffusion class; the 101 output logits correspond to ids 1..101.
    if bool((state["atomic_numbers"] < 1).any()) or bool(
        (state["atomic_numbers"] > EXPECTED_ATOM_LOGITS).any()
    ):
        raise MatterGenInterfaceError(
            "MatterGen atom ids are outside the released class set"
        )
    for value in (state["pos"], state["cell"], timestep):
        if not bool(torch.isfinite(value).all()):
            raise MatterGenInterfaceError("MatterGen input contains non-finite values")


def _output_mapping(output: Any) -> Mapping[str, Any]:
    if isinstance(output, Mapping):
        return output
    to_dict = getattr(output, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
        if isinstance(value, Mapping):
            return value
    raise MatterGenInterfaceError(
        "MatterGen forward must return a tensor-backed ChemGraph"
    )


def select_output_tensors(output: Any, state: Mapping[str, Any]) -> dict[str, Any]:
    """Select only the three frozen model heads from the official ChemGraph."""

    import torch

    mapping = _output_mapping(output)
    if any(name not in mapping for name in OUTPUT_FIELDS):
        raise MatterGenInterfaceError("MatterGen output field set differs")
    num_nodes = int(state["num_nodes"].item())
    expected_shapes = {
        "pos": (num_nodes, 3),
        "cell": (EXPECTED_BATCH_SIZE, 3, 3),
        "atomic_numbers": (num_nodes, EXPECTED_ATOM_LOGITS),
    }
    selected = {name: mapping[name] for name in OUTPUT_FIELDS}
    for name, tensor in selected.items():
        if (
            type(tensor) is not torch.Tensor
            or tensor.dtype is not torch.float32
            or tensor.layout is not torch.strided
            or tuple(tensor.shape) != expected_shapes[name]
            or not tensor.is_contiguous()
            or not bool(torch.isfinite(tensor).all())
        ):
            raise MatterGenInterfaceError(
                f"MatterGen output {name} differs from the frozen fp32 geometry"
            )
    return selected


def rebuild_official_batch(state: Mapping[str, Any], timestep: Any) -> Any:
    """Rebuild the official PyG/ChemGraph batch from the tensor-only boundary.

    ``state``/``timestep`` were validated once when the panel was loaded."""

    from mattergen.common.data.chemgraph import ChemGraph
    from torch_geometric.data import Batch

    ptr = state["ptr"].tolist()
    graphs = []
    for index, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:])):
        graphs.append(
            ChemGraph(
                pos=state["pos"][start:stop].clone(),
                cell=state["cell"][index : index + 1].clone(),
                atomic_numbers=state["atomic_numbers"][start:stop].clone(),
                num_atoms=state["num_atoms"][index : index + 1].clone(),
                num_nodes=int(stop - start),
            )
        )
    batch = Batch.from_data_list(graphs).replace(num_nodes=state["num_nodes"].clone())
    rebuilt = batch.to_dict()
    for name in INPUT_FIELDS:
        if name not in rebuilt or not bool(rebuilt[name].equal(state[name])):
            raise MatterGenInterfaceError(
                f"official ChemGraph reconstruction changed {name}"
            )
    return batch


class MatterGenDenoiserForward:
    """Callable production phase wrapper; it never invokes the trajectory sampler."""

    def __init__(self, denoiser: Any) -> None:
        if not callable(denoiser):
            raise MatterGenInterfaceError("MatterGen denoiser is not callable")
        self.denoiser = denoiser

    def __call__(self, case_input: Mapping[str, Any]) -> dict[str, Any]:
        state = {name: case_input[name] for name in INPUT_FIELDS}
        timestep = case_input["timestep"]
        batch = rebuild_official_batch(state, timestep)
        return select_output_tensors(self.denoiser(batch, timestep), state)


def _verify_source_root(root: Path) -> Path:
    resolved = root.resolve()
    for relative in SOURCE_FILES:
        path = resolved / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise MatterGenInterfaceError(
                f"MatterGen official source mismatch at {relative} ({SOURCE_REVISION})"
            )
    return resolved


def _install_torch_sparse_compat() -> None:
    """Provide the one ``SparseTensor`` operation used by MatterGen.

    The released MatterGen environment pins a compiled torch-sparse wheel to
    Torch 2.2/CUDA 11.8.  Current KACo GPU environments deliberately reuse the
    host Torch instead, so that wheel is not ABI-compatible.  GemNet only uses
    SparseTensor to group incoming edges while constructing triplets; this
    small implementation preserves its row/column ordering and indexed-row
    storage contract with ordinary Torch tensors.
    """

    try:
        import torch_sparse  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    import types
    import torch

    class _Storage:
        def __init__(
            self,
            row: torch.Tensor,
            col: torch.Tensor,
            value: torch.Tensor,
        ) -> None:
            self._row = row
            self._col = col
            self._value = value

        def row(self) -> torch.Tensor:
            return self._row

        def value(self) -> torch.Tensor:
            return self._value

    class SparseTensor:
        def __init__(
            self,
            *,
            row: torch.Tensor,
            col: torch.Tensor,
            value: torch.Tensor,
            sparse_sizes: tuple[Any, Any],
            _presorted: bool = False,
        ) -> None:
            if not _presorted and row.numel():
                column_count = int(sparse_sizes[1])
                order = torch.argsort(row * column_count + col, stable=True)
                row, col, value = row[order], col[order], value[order]
            self._row = row
            self._col = col
            self._value = value
            self._sizes = sparse_sizes
            self.storage = _Storage(row, col, value)

        def __getitem__(self, selected_rows: torch.Tensor) -> "SparseTensor":
            selected_rows = selected_rows.reshape(-1).to(self._row.device)
            row_count = int(self._sizes[0])
            counts = torch.bincount(self._row, minlength=row_count)
            offsets = counts.cumsum(0) - counts
            selected_counts = counts[selected_rows]
            output_row = torch.repeat_interleave(
                torch.arange(
                    selected_rows.numel(),
                    device=self._row.device,
                    dtype=self._row.dtype,
                ),
                selected_counts,
            )
            total = int(selected_counts.sum())
            if total:
                selected_offsets = selected_counts.cumsum(0) - selected_counts
                rank = torch.arange(
                    total, device=self._row.device
                ) - torch.repeat_interleave(
                    selected_offsets,
                    selected_counts,
                )
                positions = offsets[selected_rows[output_row]] + rank
                output_col = self._col[positions]
                output_value = self._value[positions]
            else:
                output_col = self._col.new_empty((0,))
                output_value = self._value.new_empty((0,))
            return SparseTensor(
                row=output_row,
                col=output_col,
                value=output_value,
                sparse_sizes=(selected_rows.numel(), self._sizes[1]),
                _presorted=True,
            )

        def to(self, device: Any) -> "SparseTensor":
            return SparseTensor(
                row=self._row.to(device),
                col=self._col.to(device),
                value=self._value.to(device),
                sparse_sizes=self._sizes,
                _presorted=True,
            )

    module = types.ModuleType("torch_sparse")
    module.SparseTensor = SparseTensor
    sys.modules["torch_sparse"] = module


def _install_numpy_compat() -> None:
    """Restore the NumPy 1.x alias used by the pinned MatterGen source."""

    import numpy

    if not hasattr(numpy, "math"):
        setattr(numpy, "math", math)


def load_official_denoiser(
    meta: Mapping[str, Any],
    *,
    checkpoint_dir: str | Path | None = None,
    source_root: str | Path | None = None,
    device: str = "cpu",
) -> MatterGenDenoiserForward:
    """Load the exact local checkpoint; network/download fallbacks are forbidden."""

    checkpoint_cache = asset_paths.checkpoint_cache()
    source_cache = asset_paths.source_cache()
    checkpoint_value = (
        checkpoint_dir
        or checkpoint_cache / "mattergen-base" / "checkpoints" / "mattergen_base"
    )
    source_value = source_root or source_cache / "mattergen-v1.0.3"
    checkpoint = Path(checkpoint_value).resolve()
    if (
        not (checkpoint / "config.yaml").is_file()
        or not (checkpoint / "checkpoints" / "last.ckpt").is_file()
    ):
        raise MatterGenInterfaceError("MatterGen checkpoint directory is incomplete")
    source = _verify_source_root(Path(source_value))
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

    import torch
    import mattergen
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
    from mattergen.denoiser import GemNetTDenoiser
    from mattergen.generator import CrystalGenerator

    imported_root = Path(mattergen.__file__).resolve().parents[1]
    if imported_root != source:
        raise MatterGenInterfaceError(
            f"MatterGen imported from {imported_root}, expected pinned source {source}"
        )
    info = MatterGenCheckpointInfo(
        model_path=str(checkpoint),
        load_epoch="last",
        strict_checkpoint_loading=True,
    )
    generator = CrystalGenerator(
        checkpoint_info=info,
        batch_size=EXPECTED_BATCH_SIZE,
        num_batches=1,
        sampling_config_overrides=["sampler_partial.N=1000"],
        record_trajectories=False,
    )
    _install_torch_sparse_compat()
    _install_numpy_compat()
    lightning_model = generator.model.to(device)
    denoiser = lightning_model.diffusion_module.model
    if not isinstance(denoiser, GemNetTDenoiser):
        raise MatterGenInterfaceError("MatterGen loader did not return GemNetTDenoiser")
    parameters = {
        id(parameter): parameter for parameter in lightning_model.parameters()
    }
    if (
        sum(parameter.numel() for parameter in parameters.values())
        != EXPECTED_PARAMETER_COUNT
    ):
        raise MatterGenInterfaceError(
            "MatterGen exact checkpoint parameter count differs"
        )
    if any(parameter.dtype is not torch.float32 for parameter in denoiser.parameters()):
        raise MatterGenInterfaceError("MatterGen denoiser must remain fp32")
    denoiser.eval()
    return MatterGenDenoiserForward(denoiser)


def run_forward_carrier(
    state: Mapping[str, Any],
    timestep: Any,
    forward: Callable[[Mapping[str, Any], Any], Any],
) -> bytes:
    """Run one denoiser call and encode selected heads as bounded JSON primitives."""

    output = select_output_tensors(forward(state, timestep), state)
    rows: dict[str, Any] = {}
    total = 0
    for name in OUTPUT_FIELDS:
        tensor = output[name]
        flat = tensor.detach().cpu().reshape(-1).tolist()
        total += len(flat)
        rows[name] = {"shape": list(tensor.shape), "values": [float(x) for x in flat]}
    if total > MAX_CARRIER_VALUES:
        raise MatterGenInterfaceError(
            "MatterGen primitive carrier exceeds the interface bound"
        )
    return json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _strict_json(carrier: bytes) -> Any:
    if type(carrier) is not bytes or not 1 <= len(carrier) <= 32_000_000:
        raise MatterGenInterfaceError("MatterGen carrier byte bound differs")

    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise MatterGenInterfaceError(
                    "MatterGen carrier contains duplicate keys"
                )
            value[key] = item
        return value

    try:
        return json.loads(
            carrier.decode("utf-8"),
            object_pairs_hook=object_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                MatterGenInterfaceError(f"invalid JSON constant {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MatterGenInterfaceError(
            "MatterGen carrier is not strict UTF-8 JSON"
        ) from exc


def trusted_parity(reference: Any, carrier: bytes) -> dict[str, Any]:
    """Return the maximum relative L2 error across MatterGen's three output heads."""

    import torch

    reference_map = _output_mapping(reference)
    state_nodes = int(reference_map["pos"].shape[0])
    expected_shapes = {
        "pos": (state_nodes, 3),
        "cell": (EXPECTED_BATCH_SIZE, 3, 3),
        "atomic_numbers": (state_nodes, EXPECTED_ATOM_LOGITS),
    }
    value = _strict_json(carrier)
    if type(value) is not dict or set(value) != set(OUTPUT_FIELDS):
        raise MatterGenInterfaceError("MatterGen trusted output fields differ")
    maximum_relative_l2 = 0.0
    heads: dict[str, dict[str, Any]] = {}
    for name in OUTPUT_FIELDS:
        expected = reference_map[name]
        row = value[name]
        if (
            type(expected) is not torch.Tensor
            or expected.dtype is not torch.float32
            or tuple(expected.shape) != expected_shapes[name]
            or type(row) is not dict
            or set(row) != {"shape", "values"}
            or row["shape"] != list(expected_shapes[name])
            or type(row["values"]) is not list
            or len(row["values"]) != expected.numel()
            or any(
                type(item) not in (int, float) or isinstance(item, bool)
                for item in row["values"]
            )
        ):
            raise MatterGenInterfaceError("MatterGen parity schema differs")
        observed = torch.tensor(row["values"], dtype=torch.float32).reshape(
            expected.shape
        )
        if not bool(torch.isfinite(observed).all()):
            raise MatterGenInterfaceError(
                "MatterGen carrier contains non-finite values"
            )
        expected_cpu = expected.detach().cpu().to(torch.float64)
        observed_cpu = observed.to(torch.float64)
        numerator = float(torch.linalg.vector_norm(observed_cpu - expected_cpu).item())
        denominator = float(torch.linalg.vector_norm(expected_cpu).item())
        relative_l2 = (
            numerator / denominator
            if denominator != 0.0
            else (0.0 if numerator == 0.0 else float("inf"))
        )
        maximum_relative_l2 = max(maximum_relative_l2, relative_l2)
        heads[name] = {"relative_l2": relative_l2}
    return {
        "metric": "maximum_three_head_relative_l2",
        "relative_l2": maximum_relative_l2,
        "heads": heads,
    }


@dataclass(frozen=True)
class MatterGenFormalHelper:
    pass


def load_mattergen_formal_helper(
    recipe: ModelRecipe | Mapping[str, Any],
    *,
    allow_download: bool = True,
) -> MatterGenFormalHelper:
    del recipe, allow_download
    return MatterGenFormalHelper()


def install_public_build_assets(root: str | Path, dataset_cache: str | Path) -> None:
    """Stage the same public input used by handoff, never the formal panel."""
    source = Path(dataset_cache) / FORMAL_DATASET_KEY / "self_check_inputs.npz"
    if not source.is_file():
        raise FileNotFoundError(
            f"MatterGen self-check asset is missing: {source}. Run `make l3-cache` first."
        )
    target = Path(root) / "mattergen_selfcheck"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target / source.name)


def _load_public_self_check_input(
    root: str | Path,
    *,
    device: str,
) -> tuple[dict[str, Any], Any]:
    import numpy as np
    import torch

    path = Path(root) / "mattergen_selfcheck" / "self_check_inputs.npz"
    prefix = f"self_check_{SELF_CHECK_ITERATION}"
    expected = {
        "meta_seed",
        "meta_sampling_steps",
        "meta_iteration",
        f"{prefix}__model_call_index",
        f"{prefix}__timestep",
        *(f"{prefix}__{name}" for name in INPUT_FIELDS),
    }
    if not path.is_file():
        raise MatterGenInterfaceError(f"C2 public self-check input is absent: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected:
            raise MatterGenInterfaceError("C2 public self-check input schema differs")
        if (
            archive["meta_iteration"].shape != (1,)
            or int(archive["meta_iteration"][0]) != SELF_CHECK_ITERATION
            or archive[f"{prefix}__model_call_index"].shape != (1,)
            or int(archive[f"{prefix}__model_call_index"][0])
            != (SELF_CHECK_ITERATION - 1) * 2
        ):
            raise MatterGenInterfaceError(
                "C2 public self-check capture identity differs"
            )
        state = {
            name: torch.from_numpy(archive[f"{prefix}__{name}"].copy())
            .to(device=device)
            .contiguous()
            for name in INPUT_FIELDS
        }
        timestep = (
            torch.from_numpy(archive[f"{prefix}__timestep"].copy())
            .to(device=device)
            .contiguous()
        )
    _validate_state(state, timestep)
    return state, timestep


def build_mattergen_denoiser_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    del allow_download
    protocol = (meta.get("eval") or {}).get("protocol")
    module = load_official_denoiser(meta, device=device)
    case_input = {
        "module": module,
        "phase": "GemNetTDenoiser.forward",
        "model_kind": FAMILY,
        "_dtype": __import__("torch").float32,
    }
    if protocol is None:
        state, timestep = _load_public_self_check_input(root, device=device)
        case_input.update(state)
        case_input["timestep"] = timestep
    return case_input


def mattergen_denoiser_baseline(case_input: Mapping[str, Any]) -> dict[str, Any]:
    return case_input["module"](case_input)


def make_mattergen_denoiser_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return mattergen_denoiser_baseline


def _bound_npz(path: Path, binding: Mapping[str, Any]) -> dict[str, Any]:
    import numpy as np

    arrays: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            value = archive[key]
            if value.dtype.kind not in {"b", "i", "u", "f"} or not bool(
                np.isfinite(value).all()
            ):
                raise MatterGenInterfaceError(f"C2 formal NPZ array is unsafe: {key}")
            arrays[key] = value.copy()
    if len(arrays) != int(binding["array_count"]):
        raise MatterGenInterfaceError("C2 formal NPZ array count differs")
    return arrays


def load_mattergen_denoiser_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
    self_check: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    del allow_download
    import torch

    protocol = meta["eval"]["protocol"]
    panel = protocol["self_check_panel"] if self_check else protocol["formal_panel"]
    iterations = (
        (int(panel.get("iteration_one_based", 0)),)
        if self_check
        else tuple(panel.get("iterations_one_based", ()))
    )
    if (
        panel.get("dataset_key") != FORMAL_DATASET_KEY
        or iterations != ((300,) if self_check else FORMAL_ITERATIONS)
        or int(panel.get("batch_size", 0)) != EXPECTED_BATCH_SIZE
        or (self_check and panel.get("independent_from_formal") is not True)
    ):
        raise MatterGenInterfaceError("C2 selected panel binding differs")
    root = asset_paths.dataset_cache() / FORMAL_DATASET_KEY
    inputs = _bound_npz(root / panel["input"]["relative_path"], panel["input"])
    references = _bound_npz(
        root / panel["reference"]["relative_path"], panel["reference"]
    )
    cap = len(iterations) if max_examples is None else max_examples
    if type(cap) is not int or isinstance(cap, bool) or not 1 <= cap <= len(iterations):
        raise MatterGenInterfaceError(
            "C2 max_examples is outside the selected state panel"
        )
    examples = []
    for iteration in iterations[:cap]:
        prefix = f"self_check_{iteration}" if self_check else f"state_{iteration}"
        state = {
            name: torch.from_numpy(inputs[f"{prefix}__{name}"].copy()).contiguous()
            for name in INPUT_FIELDS
        }
        timestep = torch.from_numpy(inputs[f"{prefix}__timestep"].copy()).contiguous()
        _validate_state(state, timestep)
        reference = {
            name: torch.from_numpy(references[f"{prefix}__{name}"].copy()).contiguous()
            for name in OUTPUT_FIELDS
        }
        select_output_tensors(reference, state)
        expected_call = (iteration - 1) * 2
        call = inputs[f"{prefix}__model_call_index"]
        if call.shape != (1,) or int(call[0]) != expected_call:
            raise MatterGenInterfaceError(
                "C2 formal corrector-entry call index differs"
            )
        examples.append(
            {
                "iteration_one_based": iteration,
                "state": state,
                "timestep": timestep,
                "reference": reference,
            }
        )
    return {TASK: examples}


def eval_mattergen_denoiser_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Any],
    *,
    helper: MatterGenFormalHelper,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise MatterGenInterfaceError("C2 accepts only the formal denoiser state panel")
    rows = []
    for example in by_task[TASK]:
        state = {
            name: value.to(device=device) for name, value in example["state"].items()
        }
        timestep = example["timestep"].to(device=device)
        current = dict(case_input)
        current.update(state)
        current["timestep"] = timestep
        output = forward_fn(current)
        carrier = run_forward_carrier(
            state,
            timestep,
            lambda _state, _timestep: output,
        )
        result = trusted_parity(example["reference"], carrier)
        rows.append(
            {
                "iteration_one_based": example["iteration_one_based"],
                **result,
            }
        )
    error = max(float(row["relative_l2"]) for row in rows)
    return error, [
        {
            "task": TASK,
            "acc": error,
            "metric": "maximum_three_head_relative_l2",
            "states": rows,
        }
    ]


def isolated_mattergen_denoiser_accuracy(
    proxy: Any,
    examples: list[Mapping[str, Any]],
    helper: MatterGenFormalHelper,
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    import torch

    rows = []
    for example in examples:
        state = {
            name: value.to(device=device) for name, value in example["state"].items()
        }
        timestep = example["timestep"].to(device=device)
        tensors = {**state, "timestep": timestep}
        reduced = proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=tensors,
            rows=[
                {
                    "num_nodes": int(state["num_nodes"].item()),
                    "batch_size": EXPECTED_BATCH_SIZE,
                    "atom_logits": EXPECTED_ATOM_LOGITS,
                }
            ],
        )
        if type(reduced) is not dict or set(reduced) != set(OUTPUT_FIELDS):
            raise MatterGenInterfaceError(
                "C2 isolated reducer returned invalid named heads"
            )
        output = {
            name: reduced[name].to(dtype=torch.float32).contiguous()
            for name in OUTPUT_FIELDS
        }
        carrier = run_forward_carrier(state, timestep, lambda _state, _timestep: output)
        result = trusted_parity(example["reference"], carrier)
        rows.append({"iteration_one_based": example["iteration_one_based"], **result})
    error = max(float(row["relative_l2"]) for row in rows)
    return error, [
        {
            "task": TASK,
            "acc": error,
            "metric": "maximum_three_head_relative_l2",
            "states": rows,
        }
    ]


def prepare_mattergen_denoiser_timing(
    *,
    scored_by_task: Mapping[str, Any],
    helper: MatterGenFormalHelper,
    case_input: Mapping[str, Any],
    params: Mapping[str, Any],
    ref_dtype: Any,
    baseline_fn: Any,
    device: str,
    timed_input_seed: int | None = None,
    n_prompts: int | None = None,
) -> tuple[Any, Any, str]:
    del helper, params, ref_dtype, baseline_fn, timed_input_seed, n_prompts
    examples = scored_by_task.get(TASK)
    if not isinstance(examples, list) or len(examples) != len(FORMAL_ITERATIONS):
        raise MatterGenInterfaceError("C2 timing requires all three formal states")
    prepared = []
    for example in examples:
        current = dict(case_input)
        current.update(
            {name: value.to(device=device) for name, value in example["state"].items()}
        )
        current["timestep"] = example["timestep"].to(device=device)
        prepared.append(current)

    def input_for(index: int) -> dict[str, Any]:
        return prepared[int(index) % len(prepared)]

    return (
        (lambda fn: lambda current: fn(current)),
        input_for,
        "GemNetTDenoiser.forward",
    )


__all__ = [
    "FAMILY",
    "TASK",
    "MODEL_ID",
    "MODEL_REVISION",
    "SOURCE_REPOSITORY",
    "SOURCE_TAG",
    "SOURCE_REVISION",
    "EXPECTED_PARAMETER_COUNT",
    "EXPECTED_BATCH_SIZE",
    "EXPECTED_ATOM_LOGITS",
    "INPUT_FIELDS",
    "OUTPUT_FIELDS",
    "FORMAL_DATASET_KEY",
    "FORMAL_ITERATIONS",
    "SELF_CHECK_ITERATION",
    "MatterGenInterfaceError",
    "MatterGenDenoiserForward",
    "rebuild_official_batch",
    "select_output_tensors",
    "load_official_denoiser",
    "run_forward_carrier",
    "trusted_parity",
    "MatterGenFormalHelper",
    "load_mattergen_formal_helper",
    "build_mattergen_denoiser_case_input",
    "mattergen_denoiser_baseline",
    "make_mattergen_denoiser_baseline_fn",
    "load_mattergen_denoiser_examples",
    "eval_mattergen_denoiser_accuracy",
    "isolated_mattergen_denoiser_accuracy",
    "prepare_mattergen_denoiser_timing",
]
