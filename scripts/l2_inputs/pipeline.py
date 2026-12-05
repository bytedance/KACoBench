# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""End-user orchestration for reproducible L2 formal-input panels."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from kacobench import runtime_env
from kacobench.inputs.l2.formal_input_panel import (
    load_formal_input_panel_inputs,
    load_formal_input_panel_manifest,
)
from kacobench.inputs.l2.materialized_l2 import (
    GRADER_PANEL_PURPOSE,
    PANEL_PURPOSE_ENV,
    SELF_CHECK_PANEL_PURPOSE,
)
from scripts.l2_inputs.capture_utils import read_json as _read_json
from scripts.l2_inputs.routes import (
    PackageExecutionRoute,
    RUNTIME_EXCEPTION_CONFIG,
    SOURCE_MATERIALIZERS,
    package_execution_route,
    source_slot,
)

LOCAL_REPORT_SCHEMA = "kaco_l2_local_materialization_report_v1"
# Machine paths are derived from one user-selected asset root.  The names below
# are the retained, already-published asset layout; they are intentionally
# relative so an asset bundle can move between machines without rewriting a
# JSON file full of absolute paths.
SOURCE_ASSET_PATHS: Mapping[str, Mapping[str, str]] = {
    "A1": {
        "checkpoint_root": "checkpoints/models--openai--whisper-large-v3/snapshots/06f233fe06e710322aca913c1bc4249a0d71fce1",
        "data_root": "datasets",
    },
    "A2": {
        "checkpoint_root": "checkpoints/models--mistralai--Voxtral-Mini-3B-2507/snapshots/3060fe34b35ba5d44202ce9ff3c097642914f8f3",
        "data_root": "datasets",
    },
    "A3": {
        "checkpoint_dir": "checkpoints/models--facebook--seamless-m4t-v2-large/snapshots/5f8cc790b19fc3f67a61c105133b20b34e3dcb76",
        "data_root": "datasets",
    },
    "B1": {
        "checkpoint": "checkpoints/models--zhihan1996--DNA_bert_3/snapshots/6531a531c2fba495bc9bf4ec6518f99ed0032fb1",
        "input_root": "datasets/genomic_benchmarks_v1_human_enhancers_cohn",
    },
    "B2": {
        "checkpoint": "checkpoints/esm1v_t33_650M_UR90S_1/W_8uUvmiCxJ2ZvmaHOZ9ISsi9n2rt0L8/esm1v_t33_650M_UR90S_1.pt",
        "data_root": "datasets/proteingym_v1_3_stratified_12_complete_single_assays",
    },
    "B3": {
        "checkpoint": "checkpoints/models--nferruz--ProtGPT2/snapshots/ff981fc96771d6f6d3b6453f94772d3cb6c7b90b",
        "input_root": "datasets/uniprot_swissprot_2026_02_continuation_1000",
    },
    "C1": {
        "checkpoint_cache": "checkpoints",
        "data_root": "datasets",
    },
    "C2": {
        "checkpoint_dir": "checkpoints/mattergen-base/checkpoints/mattergen_base",
        "data_root": "datasets",
        "source_root": "sources/mattergen-v1.0.3",
    },
    "E1": {
        "checkpoint": "checkpoints/models--ibm-nasa-geospatial--Prithvi-WxC-1.0-2300M-rollout/snapshots/53cce4de1e1500dbce42283eae6242e73f60f8a1/prithvi.wxc.rollout.2300m.v1.pt",
        "config": "checkpoints/models--ibm-nasa-geospatial--Prithvi-WxC-1.0-2300M-rollout/snapshots/53cce4de1e1500dbce42283eae6242e73f60f8a1/config.yaml",
        "data_root": "datasets",
        "inputs": "datasets/prithvi_wxc_official_rollout/inputs.jsonl",
        "source_root": "sources/prithvi-wxc-v1.0.0",
    },
    "H1": {
        "checkpoint_root": "checkpoints/models--LGAI-EXAONE--EXAONE-Path-2.0/snapshots/dfa9c5f85e193bdee4429115fd96b55fe5d5ae7a",
        "data_root": "datasets",
    },
    "M1-1": {
        "checkpoint_dir": "checkpoints/models--deepseek-ai--DeepSeek-OCR/snapshots/9f30c71f441d010e5429c532364a86705536c53a",
        "data_root": "datasets",
        "source_dir": "sources/kaco-olmocr-f7cfe4c",
    },
    "M1-2": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "R1": {
        "checkpoint_dir": "checkpoints/models--rail-berkeley--octo-base/snapshots/39d6c88fdbbcf6f841481a7d732f68c612d04609",
        "candidate_source": "sources/octo-v0.1.0",
        "input": "datasets/octo_bridge_debug_action_fidelity/scoring_inputs.npz",
        "reference": "datasets/octo_bridge_debug_action_fidelity/scoring_references.npz",
        "hf_home": "checkpoints/hf",
    },
    "T1-1": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T1-2": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T1-3": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T2-1": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T2-2": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T3-2": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T4-1": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T4-2": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "T6": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "V1": {
        "checkpoint_dir": "checkpoints/models--deepseek-ai--deepseek-vl-1.3b-base/snapshots/3729510359afff41411fc11fa4f487fd5b5a610c",
        "data_root": "datasets",
        "source_dir": "sources/DeepSeek-VL-681bffb4519856ad27cc17531aacde31ddf6f1a7",
    },
    "V2": {
        "checkpoint": "checkpoints/Megvii-BaseDetection--YOLOX/e1052df71842031413f6030723c3607b839c80ce/yolox_x.pth",
        "data_root": "datasets",
        "source_root": "sources/yolox-0.1.1rc0",
    },
    "V3": {
        "checkpoint": "checkpoints/OpenGVLab--InternImage/e605869a3b119d8a815830455c47b16f64387cd3/upernet_internimage_t_512_160k_ade20k.pth",
        "data_root": "datasets",
        "source_root": "sources/internimage-31c962d",
    },
    "V4": {"checkpoint_cache": "checkpoints", "data_root": "datasets"},
    "V5": {
        "checkpoint": "checkpoints/models--CompVis--stable-diffusion-v1-4/snapshots/133a221b8aa7292a167afc5127cb63fb5005638b",
        "data_root": "datasets/coco_caption_panels",
    },
    "VD1": {
        "checkpoint_dir": "checkpoints/models--Efficient-Large-Model--qwen2-1.5b-longvila-256f/snapshots/4f639d8e2b2d16f70d5b4600b05b33b0c87ead25",
        "data_root": "datasets",
        "source_root": "sources/NVlabs-VILA-36f6adcd",
    },
}


@dataclass(frozen=True)
class PackageDeclaration:
    package_id: str
    source_id: str
    source_slot: str
    family: str
    case_id: str
    input_id: str
    panel_purpose: str = GRADER_PANEL_PURPOSE


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def authority_declarations(
    repo_root: Path,
    *,
    panel_purpose: str = GRADER_PANEL_PURPOSE,
) -> list[PackageDeclaration]:
    """Read the packages required by current L2 cases."""
    if panel_purpose not in {GRADER_PANEL_PURPOSE, SELF_CHECK_PANEL_PURPOSE}:
        raise ValueError(f"unsupported panel purpose: {panel_purpose!r}")
    declarations = []
    for path in sorted((repo_root / "cases/l2").rglob("meta.json")):
        meta = _read_json(path)
        for record in meta.get("formal_input_panel", {}).get("source_packages", []):
            declarations.append(
                PackageDeclaration(
                    package_id=record["asset_package"],
                    source_id=record["source_id"],
                    source_slot=source_slot(record["source_id"]),
                    family=meta["family"],
                    case_id=meta["problem_id"],
                    input_id=meta["case_id"],
                    panel_purpose=panel_purpose,
                )
            )
    return declarations


def _package_mismatch(
    manifest: Mapping[str, Any],
    declaration: PackageDeclaration,
) -> str | None:
    """Check routing and purpose, without comparing capture metadata."""
    if (manifest.get("family"), manifest.get("case_id"), manifest.get("input_id")) != (
        declaration.family,
        declaration.case_id,
        declaration.input_id,
    ):
        return "case identity differs"
    if manifest.get("package_id") != declaration.package_id:
        return "package identity differs"
    if manifest.get("source_id") != declaration.source_id:
        return "source identity differs"
    if manifest.get("panel_purpose", GRADER_PANEL_PURPOSE) != declaration.panel_purpose:
        return "panel purpose differs"
    if declaration.panel_purpose == SELF_CHECK_PANEL_PURPOSE:
        if manifest.get("available_depth_roles") != ["self_check"]:
            return "self-check package must contain exactly one self_check input"
    return None


def loader_validate(package: Path) -> dict[str, Any]:
    inputs = load_formal_input_panel_inputs(package)
    return {"package_id": package.name, "depth_roles": list(inputs)}


def is_valid_skip(
    asset_root: Path,
    declaration: PackageDeclaration,
) -> tuple[bool, str]:
    package = asset_root / declaration.package_id
    if not package.is_dir():
        return False, "package absent"
    try:
        manifest = load_formal_input_panel_manifest(package)
        mismatch = _package_mismatch(manifest, declaration)
        if mismatch is not None:
            return False, mismatch
        loader_validate(package)
    except Exception as exc:
        return False, f"package cannot be loaded: {exc}"
    return True, "complete package with matching source and purpose"


def _source_config(cache_root: Path, repo_root: Path) -> dict[str, Any]:
    """Resolve source inputs from one movable asset root.

    Compatibility interpreters are setup state, not checkpoint/data assets,
    and therefore always resolve repo-locally.
    """
    datasets = (cache_root / "datasets").resolve()
    # The checkout exposes eval through assets/datasets; the public
    # preparation command passes the physical asset root directly.
    if datasets.name == "eval" and datasets.parent.name == "datasets":
        datasets = datasets.parent
    split = (datasets / "eval").is_dir()
    configured = {}
    for slot, paths in SOURCE_ASSET_PATHS.items():
        configured[slot] = {}
        for key, relative in paths.items():
            path = Path(relative)
            if path.parts[0] == "datasets" and split:
                layer = "source" if slot == "V5" else "eval"
                resolved = datasets.joinpath(layer, *path.parts[1:])
            else:
                resolved = cache_root / path
            configured[slot][key] = str(resolved.resolve())
    # Do not resolve this symlink: venv Python launchers commonly point at the
    # host interpreter, and resolving it would discard the venv's site-packages.
    configured.setdefault("R1", {})["octo_jax_python"] = str(
        runtime_env.tool_path("octo_python", repo_root)
    )
    transformers_4_46_python_path = str(
        runtime_env.tool_path("transformers_4_46_python", repo_root)
    )
    for slot in sorted(runtime_env.TRANSFORMERS_4_46_L3_SLOTS):
        configured.setdefault(slot, {})["transformers_4_46_python"] = (
            transformers_4_46_python_path
        )
    poppler_root = runtime_env.tool_path("poppler_root", repo_root)
    configured.setdefault("M1-1", {}).update(
        {
            "poppler_bin": str((poppler_root / "usr/bin").resolve()),
            "poppler_lib": str((poppler_root / "usr/lib/x86_64-linux-gnu").resolve()),
            "poppler_root_lib": str((poppler_root / "lib/x86_64-linux-gnu").resolve()),
        }
    )
    return configured


def adapter_command(
    *,
    repo_root: Path,
    route: PackageExecutionRoute,
    source_config: Mapping[str, Any],
    staging_assets: Path,
    panel_purpose: str = GRADER_PANEL_PURPOSE,
) -> tuple[list[str], dict[str, str]]:
    config = source_config.get(route.source_slot, {})
    if not isinstance(config, dict):
        raise ValueError(f"source {route.source_slot} config must be an object")
    missing = [key for key in route.required_config if not config.get(key)]
    if missing:
        raise FileNotFoundError(
            f"source {route.source_slot} route {route.route_id} requires "
            f"{', '.join(missing)} below the selected asset root"
        )
    if route.runtime_exception is None:
        interpreter = Path(sys.executable)
    else:
        try:
            interpreter_key = RUNTIME_EXCEPTION_CONFIG[route.runtime_exception]
        except KeyError as exc:
            raise ValueError(
                f"unregistered runtime exception: {route.runtime_exception}"
            ) from exc
        interpreter = Path(str(config[interpreter_key]))
    if not interpreter.is_file():
        raise FileNotFoundError(
            f"source {route.source_slot} Python interpreter is absent: {interpreter}"
        )
    command = [str(interpreter), str(repo_root / route.script)]
    for flag, relative in route.repo_arguments:
        command += [flag, str((repo_root / relative).resolve())]
    for flag, key in route.config_arguments:
        command += [flag, str(config[key])]
    for flag in route.current_python_arguments:
        command += [flag, sys.executable]
    command += ["--asset-root", str(staging_assets)]
    route_env = {
        variable: str(config[key]) for variable, key in route.environment_config
    }
    route_env[PANEL_PURPOSE_ENV] = panel_purpose
    route_env.update(dict(route.fixed_environment))
    if route.path_prepend_config:
        route_env["PATH"] = os.pathsep.join(
            [
                *(str(config[key]) for key in route.path_prepend_config),
                os.environ.get("PATH", ""),
            ]
        )
    if route.library_path_prepend_config:
        route_env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [
                *(str(config[key]) for key in route.library_path_prepend_config),
                os.environ.get("LD_LIBRARY_PATH", ""),
            ]
        )
    return command, route_env


def _run(command: list[str], *, cwd: Path, env: Mapping[str, str]) -> None:
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=dict(env),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        output = "\n".join(
            part.strip()
            for part in (completed.stdout, completed.stderr)
            if part.strip()
        )
        if len(output) > 16_000:
            output = "...[subprocess output truncated]...\n" + output[-16_000:]
        detail = f"\n{output}" if output else ""
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}{detail}"
        )


@dataclass(frozen=True)
class ScriptMaterializationAdapter:
    """Adapter over one already-validated source-specific capture script."""

    repo_root: Path
    source_slot: str
    source_config: Mapping[str, Any]
    panel_purpose: str = GRADER_PANEL_PURPOSE

    @property
    def registration(self):
        return SOURCE_MATERIALIZERS[self.source_slot]

    def declare_packages(self, selected: Sequence[PackageDeclaration]) -> list[str]:
        return [row.package_id for row in selected]

    def preflight(self, selected: Sequence[PackageDeclaration]) -> dict[str, Any]:
        routes = {package_execution_route(row.package_id) for row in selected}
        if not routes or None in routes:
            raise ValueError(f"source {self.source_slot} has unmapped packages")
        config = self.source_config.get(self.source_slot, {})
        required = sorted({key for route in routes for key in route.required_config})
        missing = [key for key in required if not config.get(key)]
        absent = [
            key
            for key in sorted({key for route in routes for key in route.required_paths})
            if config.get(key) and not Path(str(config[key])).exists()
        ]
        scripts = sorted(
            {
                route.script
                for route in routes
                if not (self.repo_root / route.script).is_file()
            }
        )
        return {
            "source_slot": self.source_slot,
            "source_batch": self.registration.source_batch,
            "status": "BLOCKED" if missing or absent or scripts else "READY",
            "reason": f"missing_config={missing}, absent_paths={absent}, missing_scripts={scripts}"
            if missing or absent or scripts
            else "",
            "packages": self.declare_packages(selected),
        }

    def materialize(
        self,
        *,
        selected: Sequence[PackageDeclaration],
        staging_assets: Path,
        env: Mapping[str, str],
    ) -> None:
        routes = sorted(
            {package_execution_route(row.package_id) for row in selected},
            key=lambda row: row.route_id if row is not None else "",
        )
        if not routes or any(route is None for route in routes):
            raise RuntimeError(
                f"source {self.source_slot} has unmapped unified CLI packages"
            )
        for route in routes:
            command, route_env = adapter_command(
                repo_root=self.repo_root,
                route=route,
                source_config=self.source_config,
                staging_assets=staging_assets,
                panel_purpose=self.panel_purpose,
            )
            merged_env = dict(env)
            merged_env.update(route_env)
            _run(command, cwd=self.repo_root, env=merged_env)
            missing = sorted(
                package_id
                for package_id in route.package_ids
                if not (staging_assets / package_id).is_dir()
            )
            if missing:
                raise FileNotFoundError(
                    f"route {route.route_id} did not generate its declared packages: {missing}"
                )


def atomic_commit_package(staged: Path, destination: Path) -> None:
    """Commit one validated package with a same-filesystem atomic rename."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite package: {destination}")
    if not staged.is_dir():
        raise FileNotFoundError(staged)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if staged.stat().st_dev != destination.parent.stat().st_dev:
        raise OSError("staging and live asset roots must be on the same filesystem")
    os.replace(staged, destination)


def run_materialization(
    *,
    repo_root: Path,
    asset_root: Path,
    cache_root: Path,
    device: str,
    selected_sources: Iterable[str],
    selected_packages: Iterable[str],
    dry_run: bool,
    panel_purpose: str = GRADER_PANEL_PURPOSE,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    emit = progress or (lambda _message: None)
    declarations = authority_declarations(repo_root, panel_purpose=panel_purpose)
    source_filter, package_filter = set(selected_sources), set(selected_packages)
    if source_filter:
        unknown = source_filter - {row.source_slot for row in declarations}
        if unknown:
            raise ValueError(f"unknown source slots: {sorted(unknown)}")
        declarations = [row for row in declarations if row.source_slot in source_filter]
    if package_filter:
        unknown = package_filter - {row.package_id for row in declarations}
        if unknown:
            raise ValueError(f"unknown package ids: {sorted(unknown)}")
        declarations = [row for row in declarations if row.package_id in package_filter]
    if not declarations:
        raise ValueError("selection produced no packages")

    results = []
    pending_by_source: dict[str, list[PackageDeclaration]] = {}
    for declaration in declarations:
        skip, reason = is_valid_skip(asset_root, declaration)
        if skip:
            results.append(
                {
                    "package_id": declaration.package_id,
                    "source_slot": declaration.source_slot,
                    "status": "SKIPPED",
                }
            )
            continue
        package = asset_root / declaration.package_id
        if package.exists() or package.is_symlink():
            raise FileExistsError(
                f"existing package cannot be reused: {package}: {reason}; preserved"
            )
        pending_by_source.setdefault(declaration.source_slot, []).append(declaration)

    source_config = _source_config(cache_root, repo_root)
    preflight = [
        ScriptMaterializationAdapter(
            repo_root, slot, source_config, panel_purpose
        ).preflight(rows)
        for slot, rows in sorted(pending_by_source.items())
    ]
    report = {
        "schema": LOCAL_REPORT_SCHEMA,
        "mode": "dry-run" if dry_run else "execute",
        "panel_purpose": panel_purpose,
        "asset_root": str(asset_root),
        "selected_package_count": len(declarations),
        "preflight": preflight,
        "results": results,
    }
    if dry_run:
        return report
    blocked = [row for row in preflight if row["status"] != "READY"]
    if blocked:
        raise RuntimeError(f"source resources missing: {blocked}")
    if pending_by_source and not device.startswith("cuda"):
        raise ValueError("formal source materialization requires a CUDA device")
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    if ":" in device:
        env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    run_id = f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    staging_root = asset_root / ".staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=run_id, dir=staging_root) as directory:
            staging = Path(directory)
            for slot, rows in sorted(pending_by_source.items()):
                adapter = ScriptMaterializationAdapter(
                    repo_root, slot, source_config, panel_purpose
                )
                emit(
                    f"[RUN] {slot} {adapter.registration.source_batch} ({len(rows)} packages)"
                )
                source_staging = staging / slot
                source_staging.mkdir()
                adapter.materialize(
                    selected=rows,
                    staging_assets=source_staging,
                    env=env,
                )
                for declaration in rows:
                    package = source_staging / declaration.package_id
                    manifest = load_formal_input_panel_manifest(package)
                    mismatch = _package_mismatch(manifest, declaration)
                    if mismatch is not None:
                        raise RuntimeError(
                            f"generated package {declaration.package_id}: {mismatch}"
                        )
                    loader_validate(package)
                    atomic_commit_package(package, asset_root / declaration.package_id)
                    results.append(
                        {
                            "package_id": declaration.package_id,
                            "source_slot": slot,
                            "status": "MATERIALIZED",
                            "depth_roles": manifest["available_depth_roles"],
                        }
                    )
                shutil.rmtree(source_staging)
                emit(
                    f"[OK] {slot} {adapter.registration.source_batch} ({len(rows)} packages)"
                )
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        raise
    finally:
        _write_json_atomic(asset_root / ".kaco" / f"{run_id}.json", report)
    return report
