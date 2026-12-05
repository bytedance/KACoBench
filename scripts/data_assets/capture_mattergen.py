#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Capture the three formal denoiser states from the pinned MatterGen sampler."""

import argparse
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.data_assets.build_mattergen_panel import (  # noqa: E402
    ITERATIONS,
    BATCH_SIZE,
    SAMPLING_STEPS,
    STATE_FIELDS,
    REFERENCE_FIELDS,
    _atomic_npz,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(args.source_root))
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
    from mattergen.denoiser import GemNetTDenoiser
    from mattergen.generator import CrystalGenerator
    from kacobench.evaluation.l3.mattergen_denoiser import (
        _verify_source_root,
        _install_torch_sparse_compat,
        _install_numpy_compat,
    )

    _verify_source_root(args.source_root)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MatterGen preparation requires CUDA")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    seed = 20260821
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = CrystalGenerator(
        checkpoint_info=MatterGenCheckpointInfo(
            model_path=str(args.checkpoint_dir),
            load_epoch="last",
            strict_checkpoint_loading=True,
        ),
        batch_size=BATCH_SIZE,
        num_batches=1,
        sampling_config_overrides=[f"sampler_partial.N={SAMPLING_STEPS}"],
        record_trajectories=False,
    )
    _install_torch_sparse_compat()
    _install_numpy_compat()
    model = generator.model
    config = generator.load_sampling_config(batch_size=BATCH_SIZE, num_batches=1)
    sampler = instantiate(config.sampler_partial)(pl_module=model)
    denoiser = sampler.diffusion_module.model
    if (
        not isinstance(denoiser, GemNetTDenoiser)
        or sampler.N != SAMPLING_STEPS
        or sampler._n_steps_corrector != 1
    ):
        raise ValueError("MatterGen sampler protocol differs")
    conditioning, mask = next(iter(generator.get_condition_loader(config)))
    calls = 0
    captures = {}
    pending = []

    def before(module, inputs):
        nonlocal calls
        iteration, within = divmod(calls, 2)
        calls += 1
        iteration += 1
        selected = iteration if within == 0 and iteration in ITERATIONS else None
        pending.append(selected)
        if selected:
            state, t = inputs
            captures[selected] = {
                "state": state.clone().cpu(),
                "t": t.detach().clone().cpu(),
            }

    def after(module, inputs, output):
        selected = pending.pop()
        if selected:
            captures[selected]["output"] = output.clone().cpu()

    pre = denoiser.register_forward_pre_hook(before)
    post = denoiser.register_forward_hook(after)
    try:
        sampler.sample(conditioning, mask)
    finally:
        pre.remove()
        post.remove()
    if set(captures) != set(ITERATIONS) or calls != 2 * SAMPLING_STEPS:
        raise RuntimeError("MatterGen did not complete the declared trajectory")
    arrays = {
        "meta_seed": np.asarray([seed], dtype=np.int64),
        "meta_batch_size": np.asarray([BATCH_SIZE], dtype=np.int64),
        "meta_sampling_steps": np.asarray([SAMPLING_STEPS], dtype=np.int64),
        "meta_target_iterations": np.asarray(ITERATIONS, dtype=np.int64),
    }
    for iteration, record in sorted(captures.items()):
        prefix = f"iteration_{iteration}"
        arrays[f"{prefix}__t"] = record["t"].contiguous().numpy()
        arrays[f"{prefix}__model_call_index"] = np.asarray(
            [(iteration - 1) * 2], dtype=np.int64
        )
        for field in STATE_FIELDS:
            arrays[f"{prefix}__state__{field}"] = (
                record["state"][field].detach().contiguous().numpy()
            )
        for field in REFERENCE_FIELDS:
            arrays[f"{prefix}__official_output__{field}"] = (
                record["output"][field].detach().contiguous().numpy()
            )
    _atomic_npz(args.output, arrays, np)
    print(f"Captured MatterGen states {ITERATIONS}: {args.output}")


if __name__ == "__main__":
    main()
