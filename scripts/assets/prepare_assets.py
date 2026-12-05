#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare all current L3 assets; L2 tensor extraction is a separate operation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.assets.asset_utils import ROOT, link_directory, write_json
from scripts.assets.download_progress import DownloadDisplay

STEPS = {
    "sources": "scripts/assets/build_source_cache.py",
    "weights": "scripts/assets/build_checkpoint_cache.py",
    "data": "scripts/assets/build_dataset_cache.py",
    "panels": "scripts/data_assets/build_l3_panels.py",
}


def configure(root: Path, *, verify_only: bool = False) -> dict[str, str]:
    links = ROOT / "assets"
    eval_root = root / "datasets/eval"
    destinations = {
        "checkpoints": root / "checkpoints",
        "datasets": eval_root,
        "sources": root / "sources",
        "materialized_l2": root / "materialized_l2",
        "materialized_l2_self_check": root / "materialized_l2_self_check",
    }
    if not verify_only:
        # Validate all bindings before making any changes.
        for name, destination in destinations.items():
            target = links / name
            if target.resolve() in destination.resolve().parents:
                raise ValueError(f"Choose an asset root outside {target}: {root}")
            if (target.exists() or target.is_symlink()) and (
                target.resolve() != destination.resolve()
            ):
                raise FileExistsError(
                    f"{target} already points elsewhere; move it aside before selecting {root}"
                )
        (root / "datasets/source").mkdir(parents=True, exist_ok=True)
        for name, destination in destinations.items():
            destination.mkdir(parents=True, exist_ok=True)
            link_directory(destination, links / name)
    env = os.environ.copy()
    # Explicitly override ambient caches so a new resource root really is independent.
    env.update(
        {
            "KACO_CHECKPOINT_CACHE": str(root / "checkpoints"),
            "KACO_DATASET_CACHE": str(eval_root),
            "KACO_SOURCE_CACHE": str(root / "sources"),
            "HF_HOME": str(root / ".kaco/hf"),
            "HF_HUB_CACHE": str(root / ".kaco/hf/hub"),
            "HUGGINGFACE_HUB_CACHE": str(root / ".kaco/hf/hub"),
            "HF_DATASETS_CACHE": str(root / "datasets/source/hf/datasets"),
            "HF_MODULES_CACHE": str(root / ".kaco/hf/modules"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(ROOT),
        }
    )
    return env


def command_for(
    step: str,
    root: Path,
    verify_only: bool,
    download_jobs: int = 3,
    device: str = "cuda:0",
) -> list[str]:
    command = [sys.executable, str(ROOT / STEPS[step])]
    if step == "data":
        command += ["--source-root", str(root / "datasets/source")]
        if not verify_only:
            command += ["--device", device]
    if step == "weights":
        command += ["--download-jobs", str(download_jobs)]
        if not verify_only:
            command.append("--progress-events")
    if step == "panels":
        command += [
            "--source-root",
            str(root / "datasets/source"),
            "--data-root",
            str(root / "datasets/eval"),
            "--receipt",
            str(root / ".kaco/prepare_assets/panels.json"),
        ]
    if verify_only:
        command.append("--verify-only")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_root", type=Path)
    parser.add_argument(
        "--download-jobs",
        type=int,
        choices=range(1, 6),
        default=3,
        help="maximum concurrent model downloads (default: 3); other stages stay sequential",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="MatterGen capture device; use CUDA_VISIBLE_DEVICES for Octo",
    )
    parser.add_argument(
        "--only", choices=STEPS, action="append", help="retry one stage; repeatable"
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print commands without writing files or downloading",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="check prepared versions/files without downloading or capturing",
    )
    args = parser.parse_args()
    root = args.asset_root.expanduser().resolve()
    selected = [step for step in STEPS if not args.only or step in args.only]
    if args.plan:
        print(
            json.dumps(
                {
                    "asset_root": str(root),
                    "stages": {
                        step: command_for(
                            step,
                            root,
                            args.verify_only,
                            args.download_jobs,
                            args.device,
                        )
                        for step in selected
                    },
                    "gpu_steps": [
                        "InternImage extension build",
                        "MatterGen capture",
                        "Octo reference actions",
                    ],
                    "prerequisites": [
                        "make setup",
                        "Java 11+ for the pinned BGE BM25 builder",
                    ],
                },
                indent=2,
            )
        )
        return 0
    env = configure(root, verify_only=args.verify_only)
    if args.verify_only:
        env.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        failed = []
        for step in selected:
            print(f"\n=== Check {step} (read-only) ===", flush=True)
            if subprocess.run(
                command_for(step, root, True, args.download_jobs), cwd=ROOT, env=env
            ).returncode:
                failed.append(step)
        print("FAILED: " + ", ".join(failed) if failed else "READY: existing resources")
        return int(bool(failed))
    state = root / ".kaco/prepare_assets"
    state.mkdir(parents=True, exist_ok=True)
    report = {
        "asset_root": str(root),
        "verify_only": args.verify_only,
        "stages": {},
        "status": "RUNNING",
        "scope": "all" if not args.only else "selected stages",
    }
    for step in selected:
        command = command_for(
            step, root, args.verify_only, args.download_jobs, args.device
        )
        log = state / f"{step}.log"
        print(f"\n=== {step}: {log} ===", flush=True)
        record = {"status": "RUNNING", "log": str(log), "command": command}
        report["stages"][step] = record
        write_json(state / "report.json", report)
        with log.open("w") as stream:
            display = DownloadDisplay()
            step_env = env.copy()
            if step == "data":
                hub = str(root / "datasets/source/hf/hub")
                step_env.update(HF_HUB_CACHE=hub, HUGGINGFACE_HUB_CACHE=hub)
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=step_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                for line in process.stdout:
                    display.handle(line, stream)
                code = process.wait()
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                record["status"] = "INTERRUPTED"
                report["status"] = "INTERRUPTED"
                write_json(state / "report.json", report)
                raise
            finally:
                process.stdout.close()
                display.clear()
        record.update(status="READY" if code == 0 else "FAILED", exit_code=code)
        write_json(state / "report.json", report)
    failed = [
        step for step, record in report["stages"].items() if record["status"] != "READY"
    ]
    report["status"] = (
        "FAILED" if failed else ("READY" if not args.only else "SELECTED_STAGES_READY")
    )
    write_json(state / "report.json", report)
    print(f"\n{report['status']}: {state / 'report.json'}")
    if failed:
        print(
            "Failed stages: "
            + ", ".join(failed)
            + ". Fix the reported prerequisites and rerun the same command."
        )
    elif not args.only:
        print(
            "L3 model/data preparation finished. L2 tensor extraction has not been run."
        )
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
