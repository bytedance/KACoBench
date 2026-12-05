#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Generate Octo reference actions locally using the published fixed seed recipe."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    # TensorFlow is used for input processing only; leave GPU memory to JAX.
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    import jax
    import numpy as np
    from kacobench.evaluation.l3.octo_action_fidelity import (
        REFERENCE_SEED_ROOT,
        load_public_panel,
        reference_seeds,
        run_action_panel,
    )
    from kacobench.sandbox.octo_candidate_worker_main import (
        _load_model,
        _forward_function,
    )

    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError(
            "Octo reference preparation requires the CUDA JAX runtime (make setup-octo)"
        )
    model = _load_model(args.checkpoint_dir, args.source_root)
    manifest = {
        "recipe": "octo_reference_v3",
        "seed_root": REFERENCE_SEED_ROOT,
        "checkpoint_revision": "39d6c88fdbbcf6f841481a7d732f68c612d04609",
        "source_revision": "37951e4e6d708fd76374f6e09e716763fe2673b1",
        "panels": {},
    }
    for label, count in [("scoring", 64), ("fixture", 16)]:
        prefix = "self_check" if label == "fixture" else label
        public = load_public_panel(
            args.output_root / f"{prefix}_inputs.npz", expected_count=count
        )
        seeds = reference_seeds(count)
        actions = run_action_panel(public, seeds, _forward_function(model))
        path = args.output_root / f"{prefix}_references.npz"
        temporary = path.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                actions=actions,
                sample_index=public.tensors["sample_index"],
                instruction_class=public.tensors["instruction_class"],
                seeds=seeds,
            )
        temporary.replace(path)
        manifest["panels"][label] = {
            "relative_path": path.name,
            "examples": count,
            "bytes": path.stat().st_size,
        }
    (args.output_root / "references.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
