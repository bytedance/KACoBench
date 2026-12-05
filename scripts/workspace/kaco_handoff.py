#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build one answer-free solver workspace with a public card, spec and self-check kit.

The single-case Agent driver invokes this entry point for each case, including batch runs.
Only public inputs and the solver library are copied; private case metadata stays in the
repository. The generated card and workspace are checked before handoff.

Usage:
    python scripts/workspace/kaco_handoff.py <case-dir> [--out DIR] [--force]
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import enum
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent

# Direct script execution puts ``scripts/workspace/`` rather than the repository root on
# ``sys.path``. The spec projector imports the shared ``kacobench.case_spec``
# schema, so expose the package before loading any script modules below.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from kacobench import asset_paths
from kacobench.workspace_policy import public_runtime_ignore
from scripts.workspace import card_projection, spec_projection  # noqa: E402
from scripts.workspace import prepare_solver_workspace as psw  # noqa: E402

prepare_workspace = psw.prepare_workspace
FORBIDDEN_NAMES = set(psw.FORBIDDEN_NAMES)
PROXY_INPUT_NAME = psw._policy.PROXY_INPUT_NAME
PROXY_INPUT_FORMAT = psw._policy.PROXY_INPUT_FORMAT


def _proxy_seed(origin_case_dir: Path) -> int:
    """Return a stable author-side proxy seed unrelated to the private formal seed.

    The seed selects a reproducible realization while handoff is being built.  It is deliberately
    not serialized: the materialized tensors are the public artifact, not their generation recipe.
    """
    try:
        case_key = origin_case_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"case folder must live below the repository root: {origin_case_dir}"
        ) from exc
    digest = hashlib.sha256(
        ("kaco-self-check-proxy-v1\0" + case_key).encode("utf-8")
    ).digest()
    # Generator seeds are expected to be positive signed 31-bit integers throughout the current
    # public self-check path.  Keep that range while avoiding zero.
    return int.from_bytes(digest[:8], "big") % (2**31 - 1) + 1


def _case_input_to_cpu(value):
    """Recursively make an L1/L2 case input portable without changing its carrier types."""
    import torch

    if isinstance(value, torch.Tensor):
        moved = value.detach().to(device="cpu", copy=True)
        if value.requires_grad:
            moved.requires_grad_(True)
        return moved
    if isinstance(value, torch.nn.Module):
        raise TypeError("L1/L2 proxy inputs must not contain torch.nn.Module instances")
    if isinstance(value, dict):
        return {key: _case_input_to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_case_input_to_cpu(item) for item in value]
        return type(value)(items)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        replacements = {
            field.name: _case_input_to_cpu(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if field.init
        }
        return dataclasses.replace(value, **replacements)
    if isinstance(value, (torch.dtype, torch.device, enum.Enum)):
        return value
    if isinstance(value, (str, bytes, int, float, complex, bool, type(None), range)):
        return value
    raise TypeError(
        "cannot serialize unsupported proxy-input carrier "
        f"{type(value).__module__}.{type(value).__name__}"
    )


def _should_materialize_proxy(meta: dict) -> bool:
    """Materialize one fixed correctness proxy for every L1/L2 case."""
    return str(meta.get("level", "")).lower() in {"l1", "l2"}


def _install_proxy_input(
    out_dir: Path,
    origin_case_dir: Path,
    meta: dict,
    *,
    device: str,
    int8_quality: bool = True,
) -> tuple[dict | None, dict | None]:
    """Build one fixed final proxy input author-side, install it, and return its CPU case_input.

    The second value is ``None`` except for formal L1, where it carries answer-free descriptors of
    the fixed build view and of the public reference output on this proxy (for the card).
    """
    if not _should_materialize_proxy(meta):
        return None, None

    import torch
    from kacobench import dispatch

    seed = _proxy_seed(origin_case_dir)
    if meta.get("artifact_kind") == "kaco_l1_case":
        from kacobench.evaluation.scoring import (
            effective_l1_int8_relative_l2_limit,
        )
        from kacobench.evaluation.l1.public import (
            int8_reference,
            project_candidate_inputs,
            public_reference,
            tree_relative_l2_error,
        )

        proxy_meta = copy.deepcopy(meta)
        proxy_meta["seed"] = seed
        complete_input = dispatch.build_input(
            proxy_meta, origin_case_dir, device=device
        )
        build_input, runtime_input = project_candidate_inputs(meta, complete_input)
        raw_int8_relative_l2 = effective_int8_relative_l2 = None
        fp_output = public_reference(meta, build_input, runtime_input)
        if int8_quality:
            int8_output = int8_reference(meta, build_input, runtime_input)
            raw_int8_relative_l2 = tree_relative_l2_error(fp_output, int8_output)
            effective_int8_relative_l2 = effective_l1_int8_relative_l2_limit(
                raw_int8_relative_l2
            )
        cpu_build_input = _case_input_to_cpu(build_input)
        cpu_runtime_input = _case_input_to_cpu(runtime_input)
        payload = {
            "format": PROXY_INPUT_FORMAT,
            "protocol": "formal_l1",
            "build_input": cpu_build_input,
            "runtime_input": cpu_runtime_input,
            "int8_reference_relative_l2": raw_int8_relative_l2,
            "int8_quality_limit_relative_l2": effective_int8_relative_l2,
        }
        torch.save(payload, out_dir / PROXY_INPUT_NAME)
        card_view = {
            "build_interface": _describe_proxy_input(cpu_build_input),
            "output_interface": _describe_proxy_value(fp_output),
        }
        return cpu_runtime_input, card_view

    if meta.get("formal_input_panel") is not None:
        from kacobench.inputs.l2.formal_input_panel import (
            load_formal_input_panel_depth,
            load_formal_input_panel_manifest,
            source_meta_for_precision,
        )
        from kacobench.inputs.l2.materialized_l2 import (
            l2_int8_baseline,
            self_check_asset_root,
        )
        from kacobench.evaluation.scoring import INT8_RELATIVE_L2_CAP

        panel = meta["formal_input_panel"]
        declarations = panel.get("source_packages")
        if not isinstance(declarations, list) or not declarations:
            raise ValueError("formal L2 case declares no source packages")
        asset_root = self_check_asset_root(origin_case_dir)
        if not asset_root.is_dir():
            raise FileNotFoundError(
                f"L2 self-check assets are missing at {asset_root}; run "
                "./scripts/prepare_l2_inputs.sh <asset-root> with the same "
                "asset root used for prepare_assets.sh"
            )
        entries: list[dict] = []
        for declaration in declarations:
            package_id = declaration.get("asset_package") or declaration.get(
                "package_id"
            )
            if not isinstance(package_id, str) or not package_id:
                raise ValueError("formal L2 source declaration lacks an asset package")
            package = asset_root / package_id
            manifest = load_formal_input_panel_manifest(package)
            if manifest.get("panel_purpose") != "self_check":
                raise ValueError(
                    f"L2 self-check package has the wrong purpose: {package_id}"
                )
            if manifest.get("available_depth_roles") != ["self_check"]:
                raise ValueError(
                    f"L2 self-check package must contain one input: {package_id}"
                )
            if (
                manifest.get("family"),
                manifest.get("case_id"),
                manifest.get("input_id"),
                manifest.get("source_id"),
            ) != (
                meta.get("family"),
                meta.get("problem_id"),
                meta.get("case_id"),
                declaration.get("source_id"),
            ):
                raise ValueError(
                    f"L2 self-check package identity differs: {package_id}"
                )
            case_input = load_formal_input_panel_depth(
                package,
                depth_role="self_check",
                device="cpu",
            )
            precision = manifest["depths"]["self_check"]["precision_context"]
            source_meta = source_meta_for_precision(meta, precision)
            entries.append(
                {
                    "case_input": _case_input_to_cpu(case_input),
                    "reference_dtype": source_meta.get("reference_dtype", "bf16"),
                    "autocast": copy.deepcopy(precision["autocast"]),
                }
            )
        int8_record = l2_int8_baseline(origin_case_dir)[0] if int8_quality else None
        payload = {
            "format": PROXY_INPUT_FORMAT,
            "protocol": "formal_l2",
            "inputs": entries,
            "int8_quality_reference": None
            if int8_record is None
            else {
                "baseline": "frozen_per_tensor_symmetric_int8",
                "metric": "relative_l2",
                "public_self_check_raw_relative_l2": int8_record[
                    "public_self_check_raw_relative_l2"
                ],
                "tukey_cap_relative_l2": INT8_RELATIVE_L2_CAP,
                "public_self_check_effective_relative_l2": int8_record[
                    "public_self_check_effective_relative_l2"
                ],
            },
        }
        torch.save(payload, out_dir / PROXY_INPUT_NAME)
        return entries[0]["case_input"], None

    raise ValueError("L1/L2 case requires a formal input definition")


def _describe_proxy_value(value):
    """Return an answer-free shape/type descriptor without tensor or scalar realization values."""
    import torch

    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype).removeprefix("torch."),
            "stride": list(value.stride()),
            "device": "input device",
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "kind": "bundle",
            "type": type(value).__name__,
            "fields": {
                field.name: _describe_proxy_value(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "fields": {
                str(key): _describe_proxy_value(item) for key, item in value.items()
            },
        }
    if isinstance(value, (list, tuple)):
        return {
            "kind": type(value).__name__,
            "items": [_describe_proxy_value(item) for item in value],
        }
    if isinstance(value, torch.dtype):
        return {"kind": "dtype"}
    if isinstance(value, torch.device):
        return {"kind": "device"}
    if isinstance(value, enum.Enum):
        return {"kind": type(value).__name__}
    if value is None:
        return {"kind": "none"}
    if isinstance(value, bool):
        return {"kind": "bool"}
    if isinstance(value, int):
        return {"kind": "int"}
    if isinstance(value, float):
        return {"kind": "float"}
    if isinstance(value, str):
        return {"kind": "str"}
    return {"kind": f"{type(value).__module__}.{type(value).__name__}"}


def _describe_proxy_input(case_input: dict | None) -> dict | None:
    if case_input is None:
        return None
    return {str(key): _describe_proxy_value(value) for key, value in case_input.items()}


def _describe_solver_input(meta: dict, case_input: dict | None) -> dict | None:
    """Describe the input passed to ``run`` without exposing tensor values."""
    del meta
    return _describe_proxy_input(case_input)


def _verify_clean(root: Path) -> int:
    """POST-condition gate: assert the produced workspace tree is answer-free.

    Walks `root` with os.walk and tests EVERY basename in BOTH dirnames and filenames, at
    EVERY depth, for membership in the IMPORTED FORBIDDEN_NAMES set
    {torch_ref.py, input.py, meta.json, input.pt, fingerprint.json, __pycache__}. This catches
    forbidden files/dirs anywhere under the generated workspace tree.

    SEMANTICS: this is an ABSENCE assertion over the OUTPUT only. It never requires any
    forbidden file to have existed in the SOURCE, so task_accuracy (L3) cases that legitimately
    lack input.pt / fingerprint.json pass with no false positive. Legit workspace contents
    (card.md, README_SOLVER.md, a later solver-written solution.py, and proxy_input.pt) are NOT in FORBIDDEN_NAMES, so a correct build yields 0.

    Collects ALL offenders (does not short-circuit on the first) so a human sees the full leak
    picture. On any offender it raises SystemExit (non-zero) with a loud multi-line message and
    the success banner is never reached. Returns 0 on success, for the banner.
    """
    offenders: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in (*dirnames, *filenames):
            if name in FORBIDDEN_NAMES:
                offenders.append(str(Path(dirpath) / name))

    if offenders:
        lines = ["FATAL: workspace is NOT clean — refusing to hand off."]
        for off in offenders:
            lines.append(f"  leaked: {off} (forbidden name: {Path(off).name})")
        lines.append("do NOT give this workspace to any agent.")
        raise SystemExit("\n".join(lines))

    return len(offenders)


def _install_spec_and_card(
    out_dir: Path,
    origin_case_dir: Path,
    *,
    materialize_device: str,
    include_quality_guidance: bool = True,
    strict_quality: bool = False,
    l12_quality_constraint: str | float | None = None,
    l3_quality_constraint: float | None = None,
) -> None:
    """Install the projected spec and card, plus fixed public inputs for L1/L2."""
    meta = json.loads((origin_case_dir / "meta.json").read_text(encoding="utf-8"))
    from kacobench.evaluation.scoring import (
        parse_l12_quality_constraint,
        parse_l3_quality_constraint,
        validate_quality_constraints,
    )

    validate_quality_constraints(
        l12_quality_constraint, l3_quality_constraint, strict=strict_quality
    )
    l12_constraint = parse_l12_quality_constraint(
        l12_quality_constraint if l12_quality_constraint is not None else "INT8"
    )
    fixed_l12 = (
        str(meta.get("level", "")).lower() in {"l1", "l2"} and l12_constraint != "INT8"
    )
    quality_override = None
    if fixed_l12:
        quality_override = (
            f"relative_l2 <= {l12_constraint:g} on every input. This fixed limit replaces "
            "the INT8-derived limit and Tukey cap"
        )
    elif (
        str(meta.get("level", "")).lower() == "l3" and l3_quality_constraint is not None
    ):
        l3_quality_constraint = parse_l3_quality_constraint(l3_quality_constraint)
        quality_override = f"relative task-metric error <= {l3_quality_constraint:g}"
    if meta.get("runner") == "octo_action_fidelity_reference":
        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        source = dataset_cache / "octo_bridge_debug_action_fidelity"
        target = out_dir / "octo_selfcheck"
        target.mkdir()
        for name in (
            "self_check_inputs.npz",
            "self_check_references.npz",
        ):
            path = source / name
            if not path.is_file():
                raise FileNotFoundError(
                    f"Octo self-check asset is missing: {path}. Run `make l3-cache` first."
                )
            shutil.copy2(path, target / name)
    if meta.get("runner") == "mattergen_denoiser_reference":
        from kacobench.evaluation.l3.mattergen_denoiser import (
            install_public_build_assets,
        )

        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        install_public_build_assets(out_dir, dataset_cache)
    frozen_text_fixture = (meta.get("eval") or {}).get("self_check_fixture") or {}
    if (
        meta.get("runner") == "frozen_text_generation_reference"
        and frozen_text_fixture
        and not frozen_text_fixture.get("kind")
    ):
        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        target = out_dir / "frozen_text_selfcheck"
        target.mkdir()
        maximum = frozen_text_fixture.get("max_examples")
        if isinstance(maximum, bool) or (
            maximum is not None and (not isinstance(maximum, int) or maximum <= 0)
        ):
            raise ValueError("frozen-text self-check max_examples must be positive")
        combined_file = frozen_text_fixture.get("combined_file")
        if isinstance(combined_file, str) and combined_file:
            path = dataset_cache / combined_file
            if not path.is_file():
                raise FileNotFoundError(
                    f"frozen-text self-check asset is missing: {path}. "
                    "Run `make l3-cache` first."
                )
            rows = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"frozen-text combined fixture is empty: {path}")
            rows = rows[:maximum]
            inputs = [
                {"sample_id": f"gsm8k_proxy_{index:06d}", "question": row["question"]}
                for index, row in enumerate(rows)
            ]
            references = [
                {
                    "sample_id": f"gsm8k_proxy_{index:06d}",
                    "gold_answer": row["gold_answer"],
                }
                for index, row in enumerate(rows)
            ]
            for name, records in (
                ("inputs.jsonl", inputs),
                ("references.jsonl", references),
            ):
                (target / name).write_text(
                    "".join(
                        json.dumps(row, ensure_ascii=False) + "\n" for row in records
                    ),
                    encoding="utf-8",
                )
        else:
            dataset_key = frozen_text_fixture.get("dataset_key")
            if not isinstance(dataset_key, str) or not dataset_key:
                raise ValueError("frozen-text self-check fixture has no dataset_key")
            source = (
                dataset_cache
                / dataset_key
                / frozen_text_fixture.get("source_subdir", "processed")
            )
            source_names = (
                frozen_text_fixture.get("input_file", "inputs.jsonl"),
                frozen_text_fixture.get("reference_file", "references.jsonl"),
            )
            records_by_name = []
            for source_name in source_names:
                path = source / source_name
                if not path.is_file():
                    raise FileNotFoundError(
                        f"frozen-text self-check asset is missing: {path}. "
                        "Run `make l3-cache` first."
                    )
                records = path.read_text(encoding="utf-8").splitlines()
                records_by_name.append(records[:maximum])
            if not records_by_name[0] or len(records_by_name[0]) != len(
                records_by_name[1]
            ):
                raise ValueError(
                    "frozen-text self-check inputs and references are misaligned"
                )
            for target_name, records in zip(
                ("inputs.jsonl", "references.jsonl"), records_by_name, strict=True
            ):
                (target / target_name).write_text(
                    "\n".join(records) + "\n", encoding="utf-8"
                )

        if ((meta.get("eval") or {}).get("text_runtime") or {}).get("metric") == (
            "ifeval_prompt_level_strict_accuracy"
        ):
            from kacobench.evaluation.l3.official_ifeval import REVISION, SOURCE_MEMBERS

            checker_source = dataset_cache / "_sources" / f"ifeval_{REVISION}"
            checker_target = target / "_sources" / f"ifeval_{REVISION}"
            checker_target.mkdir(parents=True)
            for name in SOURCE_MEMBERS:
                path = checker_source / name
                if not path.is_file():
                    raise FileNotFoundError(
                        f"IFEval self-check runtime is missing: {path}. Run `make l3-cache` first."
                    )
                shutil.copy2(path, checker_target / name)
            punkt_source = (
                dataset_cache
                / "_runtime"
                / "nltk_data"
                / "tokenizers"
                / "punkt_tab"
                / "english"
            )
            if not punkt_source.is_dir():
                raise FileNotFoundError(
                    f"IFEval self-check runtime is missing: {punkt_source}. Run `make l3-cache` first."
                )
            shutil.copytree(
                punkt_source,
                target
                / "_runtime"
                / "nltk_data"
                / "tokenizers"
                / "punkt_tab"
                / "english",
            )
    if meta.get("runner") == "frozen_yolox_forward_postprocess":
        from kacobench.evaluation.l3.frozen_yolox_formal import PUBLIC_PROXY_DATASET_KEY

        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        source = dataset_cache / PUBLIC_PROXY_DATASET_KEY
        target = out_dir / "yolox_selfcheck"
        target.mkdir()
        for name in (
            "coco_train2017_proxy_inputs.jsonl",
            "coco_train2017_proxy_references.jsonl",
        ):
            shutil.copy2(source / name, target / name)
        shutil.copytree(source / "images", target / "images")
    if meta.get("runner") == "frozen_segmentation_forward_postprocess":
        from kacobench.evaluation.l3.frozen_segmentation_formal import (
            DATASET_KEY,
            PUBLIC_PROXY_INPUT,
            PUBLIC_PROXY_REFERENCE,
            PUBLIC_PROXY_ROWS,
        )

        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        source = dataset_cache / DATASET_KEY
        target = out_dir / "internimage_selfcheck"
        target.mkdir()
        bindings = (PUBLIC_PROXY_INPUT, PUBLIC_PROXY_REFERENCE)
        for binding in bindings:
            path = source / binding["path"]
            if not path.is_file():
                raise FileNotFoundError(
                    f"InternImage self-check asset is missing: {path}. "
                    "Run `make l3-cache` first."
                )
            shutil.copy2(path, target / path.name)

        inputs = [
            json.loads(line)
            for line in (source / PUBLIC_PROXY_INPUT["path"])
            .read_text(encoding="utf-8")
            .splitlines()[:PUBLIC_PROXY_ROWS]
        ]
        references = [
            json.loads(line)
            for line in (source / PUBLIC_PROXY_REFERENCE["path"])
            .read_text(encoding="utf-8")
            .splitlines()[:PUBLIC_PROXY_ROWS]
        ]
        if len(inputs) != PUBLIC_PROXY_ROWS or len(references) != PUBLIC_PROXY_ROWS:
            raise ValueError(
                "InternImage self-check inputs and references are incomplete"
            )
        for item, reference in zip(inputs, references, strict=True):
            for directory, digest, suffix in (
                ("images", item["image_sha256"], "jpg"),
                ("masks", reference["mask_sha256"], "png"),
            ):
                source_blob = source / directory / digest[:2] / f"{digest}.{suffix}"
                target_blob = target / directory / digest[:2] / f"{digest}.{suffix}"
                target_blob.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_blob, target_blob)
    if meta.get("runner") == "frozen_multimodal_generate":
        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        source = dataset_cache / "synthetic_ocr_6x4_self_check"
        target = out_dir / "deepseek_vl_selfcheck"
        target.mkdir()
        shutil.copy2(source / "inputs.jsonl", target / "inputs.jsonl")
        shutil.copy2(source / "references.jsonl", target / "references.jsonl")
        shutil.copytree(source / "images", target / "images")
    if meta.get("runner") == "frozen_document_generate":
        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        fixture = (meta.get("eval") or {}).get("self_check_fixture") or {}
        dataset_key = fixture.get("dataset_key")
        if not isinstance(dataset_key, str) or not dataset_key:
            raise ValueError("document self-check fixture has no dataset_key")
        source = dataset_cache / dataset_key
        target = out_dir / "deepseek_document_selfcheck"
        target.mkdir()
        from kacobench.evaluation.l3.frozen_document_ocr import (
            rasterize_single_page_pdf,
        )

        # Rasterize with the installed author runtime; the solver receives the
        # same pixels without needing a second Poppler installation.
        rows = [
            json.loads(line)
            for line in (source / "inputs.jsonl").read_text().splitlines()
        ]
        (target / "images").mkdir()
        for index, row in enumerate(rows):
            image = rasterize_single_page_pdf(source / row.pop("pdf_path"), dpi=144)
            row["image_path"] = f"images/{index}.png"
            image.save(target / row["image_path"])
        (target / "inputs.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        shutil.copy2(source / "references.jsonl", target / "references.jsonl")
    if meta.get("runner") == "frozen_video_generate":
        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        fixture = (meta.get("eval") or {}).get("self_check_fixture") or {}
        dataset_key = fixture.get("dataset_key")
        maximum = fixture.get("max_examples")
        proxy_relative = fixture.get("relative_path")
        if not isinstance(dataset_key, str) or not dataset_key:
            raise ValueError("LongVILA self-check fixture has no dataset_key")
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("LongVILA self-check max_examples must be positive")
        if not isinstance(proxy_relative, str) or Path(proxy_relative).parts != (
            "proxy.jsonl",
        ):
            raise ValueError("LongVILA self-check proxy binding is invalid")
        source = dataset_cache / dataset_key
        proxy_path = source / proxy_relative
        if not proxy_path.is_file():
            raise FileNotFoundError(
                f"LongVILA self-check asset is missing: {proxy_path}. "
                "Run `make l3-cache` first."
            )
        rows = [
            json.loads(line)
            for line in proxy_path.read_text(encoding="utf-8").splitlines()[:maximum]
        ]
        if len(rows) != maximum:
            raise ValueError("LongVILA self-check proxy has too few rows")
        target = out_dir / "longvila_selfcheck"
        (target / "videos").mkdir(parents=True)
        installed = []
        for row in rows:
            video = row.get("video")
            relative = video.get("relative_path") if isinstance(video, dict) else None
            relative_path = Path(relative) if isinstance(relative, str) else None
            if (
                relative_path is None
                or len(relative_path.parts) != 2
                or relative_path.parts[0] != "videos"
                or relative_path.suffix != ".mp4"
            ):
                raise ValueError("LongVILA self-check video binding is invalid")
            source_video = source / relative_path
            if not source_video.is_file():
                raise FileNotFoundError(
                    f"LongVILA self-check video is missing: {source_video}. "
                    "Run `make l3-cache` first."
                )
            shutil.copy2(source_video, target / relative_path)
            installed.append(row)
        (target / "proxy.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in installed),
            encoding="utf-8",
        )
    if meta.get("runner") == "frozen_weather_rollout":
        from kacobench.evaluation.l3.prithvi_wxc_formal import (
            install_public_build_assets,
        )

        dataset_cache = asset_paths.dataset_cache(repo_root=REPO_ROOT)
        install_public_build_assets(out_dir, dataset_cache)
    proxy_input, l1_card_view = _install_proxy_input(
        out_dir,
        origin_case_dir,
        meta,
        device=materialize_device,
        int8_quality=not fixed_l12,
    )
    spec = spec_projection.project_meta_to_spec(meta)
    from kacobench.inputs.l3.public_panel import install_panel

    public_quality = install_panel(
        meta,
        asset_paths.dataset_cache(repo_root=REPO_ROOT),
        out_dir,
    )
    if public_quality is not None:
        spec["public_quality"] = public_quality
    public_int8_relative_l2 = None
    public_l1_quality_limit = None
    public_l2_int8_reference = None
    if meta.get("artifact_kind") == "kaco_l1_case" and not fixed_l12:
        import torch
        from kacobench.evaluation.scoring import L1_INT8_RELATIVE_L2_CAP

        proxy_payload = torch.load(
            out_dir / PROXY_INPUT_NAME,
            map_location="cpu",
            weights_only=False,
        )
        public_int8_relative_l2 = float(proxy_payload["int8_reference_relative_l2"])
        public_l1_quality_limit = float(proxy_payload["int8_quality_limit_relative_l2"])
        quality_reference = {
            "baseline": "per_tensor_symmetric_int8",
            "metric": "relative_l2",
            "public_self_check_raw_relative_l2": public_int8_relative_l2,
            "tukey_cap_relative_l2": L1_INT8_RELATIVE_L2_CAP,
            "public_self_check_effective_relative_l2": public_l1_quality_limit,
            "cap_method": "tukey_upper_inner_fence_q3_plus_1.5_iqr",
            "official_rule": "candidate_relative_l2_lte_capped_int8_on_each_private_input",
        }
        if include_quality_guidance:
            spec["quality_reference"] = quality_reference
    elif meta.get("formal_input_panel") is not None and not fixed_l12:
        import torch

        proxy_payload = torch.load(
            out_dir / PROXY_INPUT_NAME,
            map_location="cpu",
            weights_only=False,
        )
        public_l2_int8_reference = proxy_payload.get("int8_quality_reference")
        if not isinstance(public_l2_int8_reference, dict):
            raise ValueError("formal L2 proxy lacks its frozen INT8 quality reference")
        quality_reference = {
            **copy.deepcopy(public_l2_int8_reference),
            "cap_method": "tukey_upper_inner_fence_q3_plus_1.5_iqr",
            "official_rule": "candidate_relative_l2_lte_capped_int8_on_each_private_input",
        }
        if include_quality_guidance:
            spec["quality_reference"] = quality_reference
    # Attach the public INPUT interface (key names + coarse type tags only). This is a pure static
    # lookup on the runner (+ conv operation) — NO torch, NO build_input, NO checkpoint load — so it
    # exposes the case_input dict keys without loading a model. Output shape stays the card's job.
    spec["io"] = spec_projection.derive_input_io(meta)
    if fixed_l12:
        spec.pop("quality_reference", None)
        spec["l12_quality_constraint"] = l12_constraint
        spec["thresholds"] = {"relative_l2": l12_constraint}
    if str(meta.get("level", "")).lower() == "l3" and l3_quality_constraint is not None:
        spec["l3_quality_constraint"] = l3_quality_constraint
        spec.setdefault("thresholds", {})["relative_metric_error"] = (
            l3_quality_constraint
        )
    if strict_quality:
        spec["ablation_quality"] = "strict"
    (out_dir / "spec.json").write_text(
        json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # FAIL-CLOSED card.md sanitization (uses the SAME meta dict loaded above).
    card_path = out_dir / "card.md"
    if card_path.exists():
        sanitized = card_projection.project_card(
            card_path.read_text(encoding="utf-8"),
            meta=meta,
            interface=_describe_solver_input(meta, proxy_input),
            **(l1_card_view or {}),
        )
        if not include_quality_guidance:
            sanitized = sanitized.replace(
                "; the public self-check value is stated below and official grading recomputes it",
                "; the public self-check reports only the gate verdict and official grading recomputes it",
            )
        if include_quality_guidance and public_l1_quality_limit is not None:
            sanitized = sanitized.rstrip() + (
                "\n\n## Quality reference\n\n"
                "Quality is compared only with `relative_l2`. On the fixed public self-check "
                "input, the effective INT8 quality limit is "
                f"`relative_l2 = {public_l1_quality_limit:.12g}`. It is the smaller of the raw frozen "
                "per-tensor symmetric INT8 error and the benchmark-wide L1 Tukey cap. The "
                "official grader recomputes INT8 on each private input and applies the same "
                "cap; private raw errors are not disclosed.\n"
            )
        elif include_quality_guidance and public_l2_int8_reference is not None:
            raw = float(public_l2_int8_reference["public_self_check_raw_relative_l2"])
            cap = float(public_l2_int8_reference["tukey_cap_relative_l2"])
            effective = float(
                public_l2_int8_reference["public_self_check_effective_relative_l2"]
            )
            sanitized = sanitized.rstrip() + (
                "\n\n## Quality reference\n\n"
                "Quality is compared only with `relative_l2`. On the fixed public self-check "
                "input, the frozen per-tensor symmetric INT8 implementation has raw "
                f"`relative_l2 = {raw:.12g}`. The benchmark-wide Tukey upper-inner-fence "
                f"cap is `{cap:.12g}`, so the effective public limit is "
                f"`min(raw, cap) = {effective:.12g}`. The official grader reruns the same "
                "frozen INT8 implementation on each private input and applies the same cap; "
                "private raw errors are not disclosed.\n"
            )
        if strict_quality:
            strict_rule = (
                "dtype-aware output equivalence (FP32 atol=rtol=1e-4; "
                "FP16/BF16 atol=rtol=1e-2)"
                if str(meta.get("level", "")).lower() in {"l1", "l2"}
                else "zero loss on the task's downstream quality metric"
            )
            sanitized = sanitized.rstrip() + (
                "\n\n## Ablation quality override\n\n"
                f"This non-leaderboard run uses {strict_rule}. This rule supersedes the "
                "ordinary quality budget stated above.\n"
            )
        if quality_override is not None:
            sanitized = sanitized.rstrip() + (
                "\n\n## Quality constraint override\n\n"
                f"This non-leaderboard run requires {quality_override}. "
                "Self-check and official grading both use this rule; it supersedes "
                "the ordinary quality budget stated above.\n"
            )
        card_path.write_text(sanitized, encoding="utf-8")
        leaks = card_projection.card_secrets_present(sanitized, meta)
        if leaks:
            raise RuntimeError(f"card.md still leaks {leaks} in {out_dir}")
    if not include_quality_guidance or strict_quality or quality_override is not None:
        readme_path = out_dir / "README_SOLVER.md"
        if readme_path.is_file():
            readme = readme_path.read_text(encoding="utf-8")
            if not include_quality_guidance:
                readme = readme.replace(
                    "and DEVIATION against the public reference.",
                    "and a quality PASS/FAIL verdict. Numerical deviation details are hidden in this ablation.",
                )
            if strict_quality or quality_override is not None:
                readme = readme.replace(
                    "Formal L1 uses `relative_l2` only and compares it with\n"
                    "the frozen INT8 baseline on the same input; other levels follow their selected card.",
                    "This run uses the quality override stated in `card.md`.",
                )
            readme_path.write_text(readme, encoding="utf-8")


def _install_shared_kit(dest_dir: Path) -> None:
    """Copy self_check.py and the public kacobench runtime (see workspace_policy.MAINTAINER_ONLY_DIRS)."""
    shutil.copy2(SCRIPTS_DIR / "self_check.py", dest_dir / "self_check.py")
    shutil.copytree(
        REPO_ROOT / "kacobench",
        dest_dir / "kacobench",
        ignore=public_runtime_ignore,
    )


def _install_selfcheck(
    out_dir: Path,
    origin_case_dir: Path,
    *,
    materialize_device: str,
    include_quality_guidance: bool = True,
    strict_quality: bool = False,
    l12_quality_constraint: str | float | None = None,
    l3_quality_constraint: float | None = None,
) -> None:
    """Install the public spec, card, inputs and self-check kit for one case."""
    _install_spec_and_card(
        out_dir,
        origin_case_dir,
        materialize_device=materialize_device,
        include_quality_guidance=include_quality_guidance,
        strict_quality=strict_quality,
        l12_quality_constraint=l12_quality_constraint,
        l3_quality_constraint=l3_quality_constraint,
    )
    _install_shared_kit(out_dir)


def _print_single_banner(
    out_dir: Path,
    n_clean: int,
    *,
    case_dir: Path,
    task_accuracy: bool,
) -> None:
    """Success banner for single-case mode (printed LAST, on a proven-clean tree)."""
    out = str(out_dir)
    print("================================================================")
    print("  KACoBench SAFE HANDOFF — answer-free workspace verified clean")
    print("================================================================")
    print("  HAND THE AGENT THIS PATH, NOT THE REPO:")
    print(f"    {out}")
    print("")
    if (out_dir / PROXY_INPUT_NAME).is_file():
        print("  GIVE the agent : that path only (including its fixed proxy_input.pt)")
    else:
        print("  GIVE the agent : that path only")
    print("  do NOT GIVE    : this repo, the cases/ tree, or the origin case folder")
    print("                   (they contain torch_ref.py / input.py / meta.json /")
    print("                    input.pt / fingerprint.json — the answers)")
    print("")
    print(
        f"  cleanliness check: PASS — {n_clean} forbidden answer files in the workspace"
    )
    print("                     (scanned recursively for: torch_ref.py, input.py,")
    print("                      meta.json, input.pt, fingerprint.json, __pycache__)")
    print("")
    print("  When the agent has dropped a solution, grade it with:")
    if task_accuracy:
        print(
            f"    uv run --locked kaco grade --case {case_dir} "
            f"--submission {out}/solution.py --device cuda"
        )
        print(
            "  (task_accuracy case: needs a real checkpoint + GPU; a plain CPU self-score will not work)"
        )
    else:
        print(
            f"    uv run --locked kaco grade --case {case_dir} --submission {out}/solution.py"
        )
    print("================================================================")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="kaco_handoff.py",
        description=("Build an answer-free workspace for one benchmark case."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("case", help="path to a case folder containing card.md")
    parser.add_argument(
        "--out",
        default=psw.DEFAULT_OUT,
        help=f"output workspace directory (default: {psw.DEFAULT_OUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing solver workspace at --out",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="device used to generate materialized L1/L2 proxy inputs (default: cpu)",
    )
    parser.add_argument(
        "--suppress-quality-guidance",
        action="store_true",
        help="omit public INT8 error summaries from generated solver-facing card/spec text",
    )
    parser.add_argument(
        "--strict-quality",
        action="store_true",
        help="mark the generated workspace with the non-leaderboard strict quality override",
    )
    from kacobench.evaluation.scoring import (
        add_quality_constraint_arguments,
        validate_quality_constraints,
    )

    add_quality_constraint_arguments(parser)
    args = parser.parse_args()
    try:
        validate_quality_constraints(
            args.l12_quality_constraint,
            args.l3_quality_constraint,
            strict=args.strict_quality,
        )
    except ValueError as exc:
        parser.error(str(exc))

    return _run_single(args)


def _run_single(args: argparse.Namespace) -> int:
    case_dir = Path(args.case).resolve()
    out_target = Path(args.out).resolve()

    # 3. Pre-flight to STDERR before any write.
    print(
        f"kaco_handoff: building clean workspace from {case_dir} -> {out_target}",
        file=sys.stderr,
    )
    if args.force and out_target.exists():
        print(f"kaco_handoff: --force will DELETE {out_target} first", file=sys.stderr)

    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    task_accuracy = meta.get("quality_mode") == "task_accuracy"

    try:
        out_dir = prepare_workspace(
            case_dir, out_target, force=args.force, task_accuracy=task_accuracy
        )
    except SystemExit as exc:
        msg = str(exc.code) if exc.code is not None else ""
        if "already exists" in msg and not args.force:
            print("tip: re-run with --force to overwrite it.", file=sys.stderr)
        raise

    _install_selfcheck(
        out_dir,
        case_dir,
        materialize_device=args.device,
        include_quality_guidance=not args.suppress_quality_guidance,
        strict_quality=args.strict_quality,
        l12_quality_constraint=args.l12_quality_constraint,
        l3_quality_constraint=args.l3_quality_constraint,
    )

    # 5. Cleanliness gate BEFORE the banner. A dirty tree raises SystemExit (non-zero).
    n_clean = _verify_clean(out_dir)

    # 6. Success banner, printed LAST.
    _print_single_banner(
        out_dir,
        n_clean,
        case_dir=case_dir,
        task_accuracy=task_accuracy,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
