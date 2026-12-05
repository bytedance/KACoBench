#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Author one independent real-sampler C2 self-check state and stop early."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any


SEED = 20260822
ITERATION = 300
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


class _CaptureComplete(RuntimeError):
    pass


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


def _binding(path: Path, root: Path, count: int) -> dict[str, Any]:
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "allow_pickle": False,
        "array_count": count,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    source_root = args.source_root.resolve()
    if str(source_root) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(source_root))

    import numpy as np
    import torch
    from hydra.utils import instantiate
    import mattergen
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
    from mattergen.denoiser import GemNetTDenoiser
    from mattergen.generator import CrystalGenerator
    from kacobench.evaluation.l3.mattergen_denoiser import (
        _verify_source_root,
        _install_torch_sparse_compat,
        _install_numpy_compat,
    )

    _verify_source_root(source_root)
    if Path(mattergen.__file__).resolve().parents[1] != source_root:
        raise RuntimeError("C2 self-check imported a non-pinned MatterGen source")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("C2 self-check authoring requires CUDA")
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    checkpoint = args.checkpoint_dir.resolve()
    if (
        not (checkpoint / "config.yaml").is_file()
        or not (checkpoint / "checkpoints/last.ckpt").is_file()
    ):
        raise RuntimeError("C2 self-check checkpoint directory is incomplete")
    info = MatterGenCheckpointInfo(
        model_path=str(checkpoint),
        load_epoch="last",
        strict_checkpoint_loading=True,
    )
    generator = CrystalGenerator(
        checkpoint_info=info,
        batch_size=BATCH_SIZE,
        num_batches=1,
        sampling_config_overrides=[f"sampler_partial.N={SAMPLING_STEPS}"],
        record_trajectories=False,
    )
    _install_torch_sparse_compat()
    _install_numpy_compat()
    model = generator.model.to(device)
    config = generator.load_sampling_config(batch_size=BATCH_SIZE, num_batches=1)
    sampler = instantiate(config.sampler_partial)(pl_module=model)
    denoiser = sampler.diffusion_module.model
    if not isinstance(denoiser, GemNetTDenoiser):
        raise RuntimeError("C2 self-check did not load GemNetTDenoiser")
    loader = iter(generator.get_condition_loader(config))
    conditioning_data, mask = next(loader)

    target_call = (ITERATION - 1) * CALLS_PER_ITERATION
    counter = {"calls": 0}
    capture: dict[str, Any] = {}

    def pre_hook(_module: Any, inputs: tuple[Any, ...]) -> None:
        call = counter["calls"]
        counter["calls"] += 1
        if call == target_call:
            state, timestep = inputs
            capture["state"] = state.clone().to("cpu")
            capture["timestep"] = timestep.detach().clone().to("cpu")
            capture["model_call_index_zero_based"] = call

    def post_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        if capture and "output" not in capture:
            capture["output"] = output.clone().to("cpu")
            raise _CaptureComplete()

    pre = denoiser.register_forward_pre_hook(pre_hook)
    post = denoiser.register_forward_hook(post_hook)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    try:
        sampler.sample(conditioning_data, mask)
    except _CaptureComplete:
        pass
    finally:
        pre.remove()
        post.remove()
    torch.cuda.synchronize(device)
    authoring_seconds = time.perf_counter() - started
    if set(capture) != {"state", "timestep", "model_call_index_zero_based", "output"}:
        raise RuntimeError("C2 self-check target state was not captured")

    state_map = capture["state"].to_dict()
    output_map = capture["output"].to_dict()
    prefix = f"self_check_{ITERATION}"
    input_arrays = {
        "meta_seed": np.asarray([SEED], dtype=np.int64),
        "meta_sampling_steps": np.asarray([SAMPLING_STEPS], dtype=np.int64),
        "meta_iteration": np.asarray([ITERATION], dtype=np.int64),
        f"{prefix}__model_call_index": np.asarray([target_call], dtype=np.int64),
        f"{prefix}__timestep": capture["timestep"].contiguous().numpy(),
    }
    for name in STATE_FIELDS:
        input_arrays[f"{prefix}__{name}"] = (
            state_map[name].detach().cpu().contiguous().numpy()
        )
    reference_arrays = {
        f"{prefix}__{name}": output_map[name].detach().cpu().contiguous().numpy()
        for name in REFERENCE_FIELDS
    }
    if any(
        not bool(np.isfinite(value).all())
        for value in (*input_arrays.values(), *reference_arrays.values())
    ):
        raise RuntimeError("C2 self-check capture contains non-finite values")

    root = args.output_root.resolve()
    input_path = root / "self_check_inputs.npz"
    reference_path = root / "evaluator_only/self_check_references.npz"
    _atomic_npz(input_path, input_arrays, np)
    _atomic_npz(reference_path, reference_arrays, np)
    input_binding = _binding(input_path, root, len(input_arrays))
    reference_binding = {
        **_binding(reference_path, root, len(reference_arrays)),
        "evaluator_only": True,
    }

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest["optional_self_check"] = {
        "status": "PASS_AUTHORED",
        "independent_from_formal": True,
        "seed": SEED,
        "iteration_one_based": ITERATION,
        "model_call_index_zero_based": target_call,
        "call_role": "first corrector-entry denoiser call",
        "batch_size": BATCH_SIZE,
        "timestep": float(capture["timestep"].reshape(-1)[0].item()),
        "input": input_binding,
        "reference": reference_binding,
    }
    manifest["status"] = "PASS"
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    evidence = {
        "status": "PASS",
        "slot_id": "C2",
        "gpu": torch.cuda.get_device_name(device),
        "seed": SEED,
        "iteration_one_based": ITERATION,
        "model_call_index_zero_based": target_call,
        "denoiser_calls_observed": counter["calls"],
        "authoring_trajectory_stopped_after_capture": True,
        "authoring_seconds_not_benchmark": authoring_seconds,
        "input": input_binding,
        "reference": reference_binding,
    }
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
