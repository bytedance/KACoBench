# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Trusted evaluator and isolated-worker dispatcher for R1 Octo fidelity."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from kacobench import asset_paths, runtime_env
from kacobench.inputs.l3.source_archive import validate_source_archive

from kacobench.evaluation.l3.octo_action_fidelity import (
    SEED_COUNT,
    load_public_panel,
    load_trusted_panel,
    trusted_action_fidelity,
    validate_action_carrier,
)
from kacobench.sandbox import candidate_ipc as P
from kacobench.sandbox import candidate_proxy as CP
from kacobench.sandbox import staging as S
from kacobench.evaluation.l3.frozen_io import hf_snapshot_dir


CHECKPOINT_REVISION = "39d6c88fdbbcf6f841481a7d732f68c612d04609"
OCTO_SOURCE_COMMIT = "37951e4e6d708fd76374f6e09e716763fe2673b1"
T5_SNAPSHOT = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
WORKER_MODULE = "kacobench.sandbox.octo_candidate_worker_main"
XLA_DETERMINISTIC_FLAGS = "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"


@dataclass(frozen=True)
class OctoExternalRunConfig:
    checkpoint_dir: Path
    candidate_source: Path
    octo_archive: Path | None
    hf_cache: Path
    input_path: Path
    expected_count: int
    reference_path: Path
    report_path: Path
    mode: str
    repo_root: Path
    overlay_path: Path | None
    octo_python: Path
    containment: S.ContainmentConfig
    deadline_s: float = 300.0
    parent_dir: Path | None = None
    require_attested: bool = True
    submission_path: Path | None = None
    public_meta: dict[str, Any] | None = None
    prep_timeout_s: float | None = None
    seed_root: int | None = None
    self_check_timing: tuple[int, int] | None = None


class OctoCandidateProxy(CP.CandidateProxy):
    """Evaluator-side protocol for the one allowed JAX action carrier."""

    def build_candidate(
        self,
        *,
        checkpoint_dir: Path,
        candidate_source: Path,
        hf_cache: Path,
        submission_path: Path | None,
        public_meta: dict[str, Any] | None,
        prep_timeout_s: float | None,
    ) -> dict[str, Any]:
        body = {
            "checkpoint_dir": str(checkpoint_dir),
            "candidate_source": str(candidate_source),
            "hf_cache": str(hf_cache),
            "checkpoint_revision": CHECKPOINT_REVISION,
            "submission_path": str(submission_path)
            if submission_path is not None
            else None,
            "meta": public_meta or {},
            "prep_timeout_s": prep_timeout_s,
        }
        self._send(P.MsgType.BUILD, body)
        message, response = self._recv_control()
        if message == P.MsgType.BUILD_ERR:
            raise CP.CandidateWorkerFailed(
                f"R1 candidate build failed: {response.get('error')}"
            )
        if message != P.MsgType.BUILD_OK:
            raise CP.CandidateWorkerFailed(f"R1 expected BUILD_OK, got {message}")
        return response

    def run_panel(
        self,
        public: Any,
        seeds: np.ndarray,
        *,
        self_check_timing: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._send(
            P.MsgType.RUN,
            {
                "family": "octo_action_fidelity_external",
                "expected_count": public.count,
                "warmup": True,
                "self_check_timing": self_check_timing,
            },
        )
        try:
            P.send_numpy_tensor_dict(self._stream, dict(public.tensors))
            P.send_numpy_tensor(
                self._stream, np.ascontiguousarray(seeds, dtype=np.int32)
            )
        except (P.ProtocolError, OSError) as exc:
            raise CP.CandidateWorkerFailed(
                f"R1 channel broke while sending public tensors: {exc!r}"
            ) from exc
        message, response = self._recv_control()
        if message == P.MsgType.RUN_ERR:
            raise CP.CandidateWorkerFailed(
                f"R1 candidate run failed: {response.get('error')}"
            )
        if message != P.MsgType.RUN_RESULT:
            raise CP.CandidateWorkerFailed(f"R1 expected RUN_RESULT, got {message}")
        try:
            actions = P.recv_numpy_tensor(self._stream, **self._dl())
        except (P.ProtocolError, P.DeadlineExceeded, OSError) as exc:
            raise CP.CandidateWorkerFailed(
                f"R1 action carrier receive failed: {exc!r}"
            ) from exc
        return validate_action_carrier(actions, expected_count=public.count), response


def _gpu_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,uuid,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        fields = (
            subprocess.check_output(command, text=True, timeout=10).strip().split(", ")
        )
        return {
            "name": fields[0],
            "uuid": fields[1],
            "memory_total_mib": int(fields[2]),
            "driver_version": fields[3],
        }
    except Exception as error:
        return {"probe_error": repr(error)}


def _validate_public_identity(config: OctoExternalRunConfig) -> None:
    if config.expected_count not in {16, 64}:
        raise ValueError("R1 external panel cardinality must be 16 or 64")
    if config.mode not in {"author-reference", "score"}:
        raise ValueError("R1 external mode differs")
    if not config.octo_python.is_file() or not os.access(config.octo_python, os.X_OK):
        raise RuntimeError(
            f"repo-local Octo Python is unavailable: {config.octo_python}"
        )
    if config.octo_archive is not None:
        validate_source_archive(config.octo_archive, f"octo-{OCTO_SOURCE_COMMIT}")
    if not (config.candidate_source / "octo/model/octo_model.py").is_file():
        raise RuntimeError("R1 candidate source root is incomplete")
    t5_root = hf_snapshot_dir(config.hf_cache / "hub", "t5-base", T5_SNAPSHOT)
    if not all(
        (t5_root / name).is_file()
        for name in ("config.json", "spiece.model", "tokenizer.json")
    ):
        raise RuntimeError("exact local T5-base tokenizer snapshot is incomplete")


def _assert_answer_isolation(config: OctoExternalRunConfig) -> bool:
    cfg = config.containment
    if config.require_attested and not cfg.attestable:
        raise RuntimeError(
            "R1 complete validation requires attested low-privilege containment"
        )
    if not cfg.attestable:
        return False
    target = (
        config.reference_path
        if config.reference_path.exists()
        else config.reference_path.parent
    )
    if S._grading_uid_can_access(cfg.grading_user, str(target)):
        raise RuntimeError(
            "R1 evaluator-only tensor is readable or traversable by the candidate UID"
        )
    return True


def _save_reference(
    path: Path,
    public: Any,
    seeds: np.ndarray,
    actions: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        actions=np.ascontiguousarray(actions, dtype=np.float32),
        sample_index=np.ascontiguousarray(
            public.tensors["sample_index"], dtype=np.int32
        ),
        instruction_class=np.ascontiguousarray(
            public.tensors["instruction_class"], dtype=np.int32
        ),
        seeds=np.ascontiguousarray(seeds, dtype=np.int32),
    )


def _author_seed_panel(*, seed_root: int, expected_count: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed_root, expected_count]))
    seeds = rng.choice(
        np.iinfo(np.int32).max,
        size=expected_count * SEED_COUNT,
        replace=False,
    ).astype(np.int32)
    return np.ascontiguousarray(seeds.reshape(expected_count, SEED_COUNT))


def run_octo_action_fidelity_external(config: OctoExternalRunConfig) -> dict[str, Any]:
    """Run each side in its own JAX worker, then score after both workers exit."""
    process_started = time.perf_counter()
    _validate_public_identity(config)
    answer_isolated = _assert_answer_isolation(config)
    public = load_public_panel(config.input_path, expected_count=config.expected_count)
    trusted = None
    if config.mode == "score":
        trusted = load_trusted_panel(
            config.reference_path, expected_count=config.expected_count
        )
        seeds = trusted.seeds
    else:
        if config.seed_root is None:
            raise ValueError("R1 author-reference mode requires a seed root")
        seeds = _author_seed_panel(
            seed_root=config.seed_root, expected_count=config.expected_count
        )

    parent_dir = str(config.parent_dir) if config.parent_dir is not None else None
    worker_cwd = tempfile.mkdtemp(prefix="kaco_r1_candidate_", dir=parent_dir)
    scratch = Path(worker_cwd) / "scratch"
    scratch.mkdir()
    os.chmod(worker_cwd, 0o755)
    os.chmod(scratch, 0o777)
    python_roots = [str(config.repo_root)]
    if config.overlay_path is not None:
        python_roots.append(str(config.overlay_path))
    python_path = os.pathsep.join(python_roots)
    jail_env = {
        "PYTHONPATH": python_path,
        # The grading user has no home directory, and the system /tmp is shared with the agent.
        **S.private_tmp_env(str(scratch / "tmp")),
        "HOME": str(scratch / "home"),
        "XDG_CACHE_HOME": str(scratch / ".cache"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        # Octo's pinned environment uses its normal Keras stack and does not
        # install the optional ``tf_keras`` compatibility package.
        "TF_USE_LEGACY_KERAS": "0",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "XLA_FLAGS": XLA_DETERMINISTIC_FLAGS,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }
    # A venv's ``bin/python`` is normally a symlink to the host interpreter.
    # Preserve the launcher path so Python discovers the adjacent pyvenv.cfg
    # and Octo's JAX/Flax site-packages.
    runtime_python = os.path.abspath(os.fspath(config.octo_python))
    proxy = None
    actions = None
    build_evidence: dict[str, Any] = {}
    run_evidence: dict[str, Any] = {}
    uid_sweep_remaining = 0
    staged_submission: Path | None = None
    try:
        if config.submission_path is not None:
            staged_submission = Path(
                S.stage_submission(
                    os.fspath(config.submission_path),
                    worker_cwd,
                    "",
                )
            )
        from kacobench.evaluation.compilation_cache import compilation_cache_env

        legs = [("baseline", None)]
        if staged_submission is not None:
            legs.append(("candidate", staged_submission))
        for leg, leg_submission in legs:
            leg_env = {**jail_env, **compilation_cache_env(scratch / leg, mode=0o777)}
            proxy = CP.launch_candidate_worker(
                config.containment,
                cwd=worker_cwd,
                jail_env=leg_env,
                device="cuda:0",
                deadline_s=config.deadline_s,
                runtime_python=runtime_python,
                worker_module=WORKER_MODULE,
                proxy_class=OctoCandidateProxy,
            )
            leg_build = proxy.build_candidate(
                checkpoint_dir=config.checkpoint_dir,
                candidate_source=config.candidate_source,
                hf_cache=config.hf_cache,
                submission_path=leg_submission,
                public_meta=config.public_meta,
                prep_timeout_s=config.prep_timeout_s,
            )
            actions, leg_run = proxy.run_panel(
                public,
                seeds,
                self_check_timing=config.self_check_timing,
            )
            proxy.shutdown()
            proxy = None
            if leg == "baseline":
                build_evidence.update(leg_build)
                build_evidence["candidate_model_load_seconds"] = 0.0
            else:
                build_evidence["candidate_model_load_seconds"] = leg_build[
                    "model_load_seconds"
                ]
            run_evidence[f"{leg}_inference_seconds"] = leg_run["inference_seconds"]
            run_evidence[f"{leg}_jit_warmup_seconds"] = leg_run["jit_warmup_seconds"]
            run_evidence["inference_calls"] = leg_run["inference_calls"]
            run_evidence["timing_calls"] = leg_run["timing_calls"]
            run_evidence["memory_stats"] = leg_run["memory_stats"]
        if staged_submission is None:
            run_evidence["candidate_inference_seconds"] = run_evidence[
                "baseline_inference_seconds"
            ]
            run_evidence["candidate_jit_warmup_seconds"] = run_evidence[
                "baseline_jit_warmup_seconds"
            ]
    finally:
        if proxy is not None:
            proxy.shutdown()
        if config.containment.attestable:
            uid_sweep_remaining = S.kill_grading_user_procs(
                config.containment.grading_user
            )
        S.remove_job_dir(worker_cwd, config.containment)

    if actions is None:
        raise RuntimeError("R1 isolated worker returned no action carrier")
    if uid_sweep_remaining:
        raise RuntimeError(
            f"R1 candidate UID retained {uid_sweep_remaining} process(es) after teardown"
        )
    scorer_started = time.perf_counter()
    if config.mode == "author-reference":
        _save_reference(config.reference_path, public, seeds, actions)
        score = None
    else:
        assert trusted is not None
        score = trusted_action_fidelity(public, trusted, actions)
    scorer_seconds = time.perf_counter() - scorer_started

    report: dict[str, Any] = {
        "artifact_kind": "r1_octo_action_fidelity_isolated_validation_evidence",
        "mode": config.mode,
        "slot": "R1",
        "checkpoint_id": "rail-berkeley/octo-base",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "octo_release": "v0.1.0",
        "octo_source_commit": OCTO_SOURCE_COMMIT,
        "argmax": False,
        "seeds_per_example": SEED_COUNT,
        "action_horizon": 4,
        "action_dimension": 7,
        "input": {
            "path": str(config.input_path),
            "examples": public.count,
        },
        "reference": {
            "path": str(config.reference_path),
            "bytes": config.reference_path.stat().st_size,
        },
        "machine": _gpu_snapshot(),
        "candidate_boundary": {
            "attestable": config.containment.attestable,
            "grading_user": config.containment.grading_user,
            "nsjail": config.containment.nsjail_bin
            if config.containment.attestable
            else None,
            "peer_uid_verified_by_launcher": config.containment.attestable,
            "evaluator_tensor_inaccessible_to_candidate_uid": answer_isolated,
            "worker_module": WORKER_MODULE,
            "xla_flags": XLA_DETERMINISTIC_FLAGS,
            "public_transport": "bounded_safetensors_numpy_over_unix_socket",
            "worker_control_fields": [
                "candidate_source",
                "checkpoint_dir",
                "checkpoint_revision",
                "hf_cache",
                "meta",
                "prep_timeout_s",
                "submission_path",
            ],
            "worker_received_evaluator_tensor": False,
            "scoring_started_after_worker_shutdown": True,
            "post_worker_uid_sweep_remaining_processes": uid_sweep_remaining,
        },
        **build_evidence,
        **run_evidence,
        "trusted_scorer_inference_seconds": 0.0,
        "non_model_scorer_seconds": scorer_seconds,
    }
    if score is not None:
        report["result"] = score
    report["total_evaluation_wall_seconds"] = time.perf_counter() - process_started
    config.report_path.parent.mkdir(parents=True, exist_ok=True)
    config.report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def run_octo_submission(
    meta: dict[str, Any],
    submission_path: str | Path,
    *,
    repo_root: str | Path,
    self_check: bool,
    prep_timeout_s: float | None = None,
    containment: S.ContainmentConfig | None = None,
    self_check_timing: tuple[int, int] = (1, 3),
) -> dict[str, Any]:
    """Run a standard ``solution.py`` through the existing Octo JAX boundary.

    Asset locations follow the same repository links installed by ``make assets``;
    callers do not pass machine-specific checkpoint, dataset, or source paths.
    ``self_check`` selects the disjoint 16-example fixture panel, while the grader
    selects the frozen 64-example formal panel.
    """

    from kacobench.case_spec import submission_meta

    root = Path(repo_root).resolve()
    checkpoint_cache = asset_paths.checkpoint_cache(repo_root=root).resolve()
    dataset_cache = asset_paths.dataset_cache(repo_root=root).resolve()
    source_cache = asset_paths.source_cache(repo_root=root).resolve()
    checkpoint_dir = hf_snapshot_dir(
        checkpoint_cache, "rail-berkeley/octo-base", CHECKPOINT_REVISION
    )
    octo_source = source_cache / "octo-v0.1.0"
    hf_cache = checkpoint_cache / "hf"
    shipped_self_check = root / "octo_selfcheck"
    panel_root = (
        shipped_self_check
        if self_check and shipped_self_check.is_dir()
        else dataset_cache / "octo_bridge_debug_action_fidelity"
    )
    if self_check:
        expected_count = 16
        input_path = panel_root / "self_check_inputs.npz"
        reference_path = panel_root / "self_check_references.npz"
    else:
        expected_count = 64
        input_path = panel_root / "scoring_inputs.npz"
        reference_path = panel_root / "scoring_references.npz"

    from kacobench.evaluation.l3.octo_action_fidelity import (
        REFERENCE_SEED_ROOT,
        verify_panel_member,
    )

    if self_check:
        # Public spec.json deliberately omits evaluator metadata. Its shipped
        # reference still follows the same published preparation seed recipe.
        verify_panel_member(
            reference_path,
            {
                "relative_path": reference_path.name,
                "generation": {
                    "recipe": "octo_reference_v3",
                    "seed_root": REFERENCE_SEED_ROOT,
                },
            },
            expected_count=expected_count,
        )
    else:
        binding = meta["eval"]["protocol"]["formal_panel"]
        verify_panel_member(input_path, binding["input"], expected_count=expected_count)
        verify_panel_member(
            reference_path, binding["reference"], expected_count=expected_count
        )

    octo_python_value = os.environ.get("KACO_OCTO_PYTHON") or os.fspath(
        runtime_env.tool_path(
            "octo_python",
            containment.runtime_dir
            if containment is not None and containment.runtime_dir
            else None,
        )
    )
    octo_python = Path(os.path.abspath(octo_python_value))
    public_meta = submission_meta(meta)
    public_meta.setdefault("case_id", "octo_bridge_action_fidelity")
    public_meta.setdefault("input_id", "full")
    public_meta.setdefault("family", "robotics")
    cfg = containment or S.ContainmentConfig(grading_user="")
    with tempfile.TemporaryDirectory(prefix="kaco_octo_report_") as report_dir:
        config = OctoExternalRunConfig(
            checkpoint_dir=checkpoint_dir,
            candidate_source=octo_source,
            octo_archive=None,
            hf_cache=hf_cache,
            input_path=input_path,
            expected_count=expected_count,
            reference_path=reference_path,
            report_path=Path(report_dir) / "report.json",
            mode="score",
            repo_root=root,
            overlay_path=None,
            octo_python=octo_python,
            containment=cfg,
            deadline_s=1800.0,
            require_attested=cfg.attestable,
            submission_path=Path(submission_path).resolve(),
            public_meta=public_meta,
            prep_timeout_s=prep_timeout_s,
            self_check_timing=self_check_timing if self_check else None,
        )
        return run_octo_action_fidelity_external(config)


__all__ = [
    "OctoCandidateProxy",
    "OctoExternalRunConfig",
    "run_octo_action_fidelity_external",
    "run_octo_submission",
]
