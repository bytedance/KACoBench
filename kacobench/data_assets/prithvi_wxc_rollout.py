# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Freeze the official Prithvi-WxC rollout validation slice used by L3.

This module is an authoring boundary.  It records which pinned NetCDF files
and timestamps belong to the benchmark, but it never exposes a raw daily file
to candidate code.  The runtime integration must read the selected tensors in
the trusted evaluator and send only the current unlabeled input over IPC.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import re
from typing import Any

from kacobench.data_assets.recipes import load_recipe
from .manifest import AssetError, sha256_file, write_jsonl
from .self_check_fixtures import inclusive_equidistant_indices


DATASET_KEY = "prithvi_wxc_official_rollout"

_RECIPE = load_recipe("prithvi_wxc")
REPOSITORY = _RECIPE["repository"]
REVISION = _RECIPE["revision"]
CODE_REPOSITORY = "NASA-IMPACT/Prithvi-WxC"
CODE_REVISION = "79dabfcd17abe77e2d5c696707c0164a04f2ec01"
LICENSE_SPDX = "CDLA-Permissive-2.0"
OFFICIAL_CODE_FILES = {
    "validation/config.yaml": {
        "bytes": 2_515,
        "sha256": "db25b5631dc290f68838ea65130c69e2f0f2b79a1874fd42072c1f1ed4e99554",
    },
    "validation/get_assets.py": {
        "bytes": 2_534,
        "sha256": "afc2c4faa1facd89414bad830ac27f6f9edb722e987fcc0b2cd5e324e670febe",
    },
    "validation/validate_prithvi_wxc.py": {
        "bytes": 24_441,
        "sha256": "f4e45ad0025cba05bfe58e9a04cb4795bef25f3e95cdcd3b4e5a48e1c1a892d2",
    },
}
PANEL_SIZE = 8
STEP_HOURS = 6
HORIZONS_HOURS = (6, 24)
VALIDATION_START = datetime(2020, 1, 1, 0, tzinfo=timezone.utc)
VALIDATION_END = datetime(2020, 1, 6, 6, tzinfo=timezone.utc)
FIRST_INITIALIZATION = VALIDATION_START + timedelta(hours=STEP_HOURS)
LAST_INITIALIZATION = VALIDATION_END - timedelta(hours=24)
SURFACE_VARIABLES = (
    "EFLUX",
    "GWETROOT",
    "HFLUX",
    "LAI",
    "LWGAB",
    "LWGEM",
    "LWTUP",
    "PS",
    "QV2M",
    "SLP",
    "SWGNT",
    "SWTNT",
    "T2M",
    "TQI",
    "TQL",
    "TQV",
    "TS",
    "U10M",
    "V10M",
    "Z0M",
)
STATIC_SURFACE_VARIABLES = ("FRACI", "FRLAND", "FROCEAN", "PHIS")
VERTICAL_VARIABLES = ("CLOUD", "H", "OMEGA", "PL", "QI", "QL", "QV", "T", "U", "V")
LEVELS = (
    34.0,
    39.0,
    41.0,
    43.0,
    44.0,
    45.0,
    48.0,
    51.0,
    53.0,
    56.0,
    63.0,
    68.0,
    71.0,
    72.0,
)
GRID = {"latitude": 361, "longitude": 576, "latitude_padding": [0, -1]}
SCALER_FILES = tuple(_RECIPE["scaler_files"])


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def candidate_initializations() -> tuple[datetime, ...]:
    result: list[datetime] = []
    current = FIRST_INITIALIZATION
    while current <= LAST_INITIALIZATION:
        result.append(current)
        current += timedelta(hours=STEP_HOURS)
    if len(result) != 17:
        raise AssetError("Prithvi-WxC candidate initialization universe drifted")
    return tuple(result)


def selected_initializations() -> tuple[datetime, ...]:
    candidates = candidate_initializations()
    indices = inclusive_equidistant_indices(len(candidates), PANEL_SIZE)
    return tuple(candidates[index] for index in indices)


def required_times() -> tuple[datetime, ...]:
    values: set[datetime] = set()
    for initialization in selected_initializations():
        for offset in (-6, 0, 6, 12, 18, 24):
            values.add(initialization + timedelta(hours=offset))
    ordered = tuple(sorted(values))
    if (
        len(ordered) != 22
        or ordered[0] != VALIDATION_START
        or ordered[-1] != VALIDATION_END
    ):
        raise AssetError("Prithvi-WxC required timestamp geometry drifted")
    return ordered


def required_source_paths() -> tuple[str, ...]:
    days = sorted({value.strftime("%Y%m%d") for value in required_times()})
    daily = [f"merra-2/MERRA2_sfc_{day}.nc" for day in days]
    daily += [f"merra-2/MERRA_pres_{day}.nc" for day in days]
    climate: list[str] = []
    for value in required_times():
        day = value.timetuple().tm_yday
        climate.append(
            f"climatology/climate_surface_doy{day:03d}_hour{value.hour:02d}.nc"
        )
        climate.append(
            f"climatology/climate_vertical_doy{day:03d}_hour{value.hour:02d}.nc"
        )
    paths = tuple(sorted((*daily, *climate, *SCALER_FILES)))
    if len(paths) != 60 or len(set(paths)) != len(paths):
        raise AssetError("Prithvi-WxC source-file universe drifted")
    return paths


def _expected_schema(relative: str) -> dict[str, tuple[tuple[int, ...], str]]:
    surface_fields = (*SURFACE_VARIABLES, *STATIC_SURFACE_VARIABLES, "PRECTOT")
    if relative.startswith("merra-2/MERRA2_sfc_"):
        result = {
            field: (
                (361, 576) if field in STATIC_SURFACE_VARIABLES else (8, 361, 576),
                "f4",
            )
            for field in surface_fields
        }
        return {
            **result,
            "lat": ((361,), "f8"),
            "lon": ((576,), "f8"),
            "time": ((8,), "i4"),
        }
    if relative.startswith("merra-2/MERRA_pres_"):
        result = {field: ((8, 14, 361, 576), "f4") for field in VERTICAL_VARIABLES}
        return {
            **result,
            "lat": ((361,), "f8"),
            "lev": ((14,), "f8"),
            "lon": ((576,), "f8"),
            "time": ((8,), "i4"),
        }
    if relative.startswith("climatology/climate_surface_"):
        result = {field: ((361, 576), "f4") for field in surface_fields}
        return {
            **result,
            "lat": ((361,), "f8"),
            "lon": ((576,), "f8"),
            "time": ((), "i4"),
        }
    if relative.startswith("climatology/climate_vertical_"):
        result = {field: ((14, 361, 576), "f4") for field in VERTICAL_VARIABLES}
        return {
            **result,
            "lat": ((361,), "f8"),
            "lev": ((14,), "f8"),
            "lon": ((576,), "f8"),
            "time": ((), "i4"),
        }
    if relative == "climatology/musigma_surface.nc":
        result = {field: ((2,), "f8") for field in surface_fields}
        return {**result, "lat": ((), "f8"), "statistic": ((2,), "string")}
    if relative == "climatology/musigma_vertical.nc":
        result = {field: ((2, 14), "f8") for field in VERTICAL_VARIABLES}
        return {
            **result,
            "lat": ((), "f8"),
            "lev": ((14,), "f8"),
            "statistic": ((2,), "string"),
            "time": ((), "i4"),
        }
    if relative == "climatology/anomaly_variance_surface.nc":
        return {field: ((), "f8") for field in surface_fields}
    if relative == "climatology/anomaly_variance_vertical.nc":
        return {
            **{field: ((14,), "f8") for field in VERTICAL_VARIABLES},
            "lev": ((14,), "f8"),
        }
    raise AssetError(f"no frozen NetCDF schema for {relative}")


def _verify_hdf5_structure(path: Path, relative: str) -> dict[str, Any]:
    """Check the NetCDF schema and daily time coordinate; digest the schema for the manifest."""

    import h5py  # type: ignore[import-not-found]

    with h5py.File(path, "r") as source:
        expected = _expected_schema(relative)
        if set(source.keys()) != set(expected):
            raise AssetError(f"NetCDF dataset universe drifted: {relative}")
        schema_rows: list[str] = []
        for name in sorted(expected):
            dataset = source[name]
            expected_shape, expected_dtype = expected[name]
            if tuple(dataset.shape) != expected_shape:
                raise AssetError(f"NetCDF dataset shape drifted: {relative}:{name}")
            if expected_dtype == "string":
                if h5py.check_string_dtype(dataset.dtype) is None:
                    raise AssetError(
                        f"NetCDF string coordinate drifted: {relative}:{name}"
                    )
                observed_dtype = "string"
            else:
                observed_dtype = f"{dataset.dtype.kind}{dataset.dtype.itemsize}"
                if observed_dtype != expected_dtype:
                    raise AssetError(f"NetCDF dataset dtype drifted: {relative}:{name}")
            schema_rows.append(f"{name}\t{expected_shape}\t{observed_dtype}")
        if relative.startswith("merra-2/"):
            date_text = re.search(r"_(\d{8})\.nc$", relative).group(1)
            day = datetime.strptime(date_text, "%Y%m%d").replace(tzinfo=timezone.utc)
            base_minutes = (
                int(
                    (day - datetime(2020, 1, 1, tzinfo=timezone.utc)).total_seconds()
                    // 60
                )
                if "MERRA2_sfc_" in relative
                else 0
            )
            time_values = source["time"][()].tolist()
            expected_times = [base_minutes + 180 * index for index in range(8)]
            expected_units = (
                "minutes since 2020-01-01"
                if "MERRA2_sfc_" in relative
                else f"minutes since {day:%Y-%m-%d}"
            )
            expected_begin_date = (
                20200101 if "MERRA2_sfc_" in relative else int(date_text)
            )
            units = source["time"].attrs.get("units")
            if isinstance(units, bytes):
                units = units.decode("ascii")
            begin_date = source["time"].attrs.get("begin_date")
            if (
                time_values != expected_times
                or units != expected_units
                or getattr(begin_date, "tolist", lambda: None)()
                != [expected_begin_date]
            ):
                raise AssetError(f"NetCDF daily time coordinate drifted: {relative}")
        return {
            "dataset_count": len(expected),
            "dataset_name_shape_dtype_digest": hashlib.sha256(
                ("\n".join(schema_rows) + "\n").encode("utf-8")
            ).hexdigest(),
        }


def _source_index(
    source_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    files: dict[str, dict[str, Any]] = {}
    schemas: dict[str, dict[str, Any]] = {}
    for relative in required_source_paths():
        path = source_root / relative
        files[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        schemas[relative] = _verify_hdf5_structure(path, relative)
    return files, schemas


def _panel_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    for initialization in selected_initializations():
        sample_id = (
            "wxc_"
            + hashlib.sha256(_iso(initialization).encode("ascii")).hexdigest()[:32]
        )
        inputs.append(
            {
                "sample_id": sample_id,
                "initialization_time": _iso(initialization),
                "history_times": [
                    _iso(initialization - timedelta(hours=6)),
                    _iso(initialization),
                ],
            }
        )
        references.append(
            {
                "sample_id": sample_id,
                "target_times": {
                    "+6h": _iso(initialization + timedelta(hours=6)),
                    "+24h": _iso(initialization + timedelta(hours=24)),
                },
            }
        )
    return inputs, references


def build_asset(source_root: Path, output_root: Path) -> dict[str, Any]:
    files, schemas = _source_index(source_root)
    inputs, references = _panel_rows()
    input_rows, input_sha, input_bytes = write_jsonl(
        output_root / "inputs.jsonl", inputs
    )
    reference_rows, reference_sha, reference_bytes = write_jsonl(
        output_root / "evaluator_only" / "references.jsonl", references
    )
    return {
        "source_files": files,
        "source_schema_preflight": schemas,
        "panel": {
            "input": {
                "relative_path": "inputs.jsonl",
                "rows": input_rows,
                "bytes": input_bytes,
                "sha256": input_sha,
                "contains_targets": False,
            },
            "reference": {
                "relative_path": "evaluator_only/references.jsonl",
                "rows": reference_rows,
                "bytes": reference_bytes,
                "sha256": reference_sha,
                "evaluator_only": True,
            },
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    selected = [_iso(value) for value in selected_initializations()]
    candidates = [_iso(value) for value in candidate_initializations()]
    return {
        "schema_version": 1,
        "artifact_kind": "dataset_asset_manifest",
        "dataset_key": DATASET_KEY,
        "status": "PASS",
        "source": {
            "repository": REPOSITORY,
            "revision": REVISION,
            "license_spdx": LICENSE_SPDX,
            "official_validation_code_repository": CODE_REPOSITORY,
            "official_validation_code_revision": CODE_REVISION,
            "official_validation_code_files": OFFICIAL_CODE_FILES,
            "files": processed["source_files"],
        },
        "selection": {
            "candidate_initializations": candidates,
            "candidate_count": len(candidates),
            "formula": "sort eligible initializations; inclusive nearest-integer equidistant indices over the sequence",
            "indices": list(inclusive_equidistant_indices(len(candidates), PANEL_SIZE)),
            "selected_initializations": selected,
            "selected_count": PANEL_SIZE,
            "required_times": [_iso(value) for value in required_times()],
            "history_hours": [-6, 0],
            "reported_horizons_hours": list(HORIZONS_HOURS),
            "rollout_step_hours": STEP_HOURS,
        },
        "task": {
            "name": "Prithvi-WxC 6h/24h global autoregressive weather rollout",
            "metric": "variable-normalized latitude-weighted RMSE at +6h and +24h",
            "surface_variables": list(SURFACE_VARIABLES),
            "static_surface_variables": list(STATIC_SURFACE_VARIABLES),
            "vertical_variables": list(VERTICAL_VARIABLES),
            "levels": list(LEVELS),
            "grid": GRID,
        },
        "privacy": {
            "candidate_receives_current_unlabeled_tensor_payload_only": True,
            "raw_daily_netcdf_is_never_mounted_to_candidate": True,
            "selected_initialization_timestamps_are_public_by_frozen_decision": True,
            "target_tensors_and_future_batch_materialization_are_evaluator_only": True,
            "manifest_contains_weather_tensor_values": False,
        },
        "processed": {
            "panel": processed["panel"],
            "source_schema_preflight": processed["source_schema_preflight"],
        },
        "runtime_handoff": {
            "implemented_by_this_asset": False,
            "requirement": "trusted evaluator slices pinned NetCDF into current input and hidden target tensors before low-privilege IPC",
        },
        "reproduce": {
            "command": "python scripts/data_assets/build_prithvi_wxc_rollout.py --source-root assets/datasets/_sources/prithvi_wxc_e2f62b3e19890f1a5e225bb123acb4b33df85ef8 --output-root assets/datasets/prithvi_wxc_official_rollout --manifest-output assets/datasets/prithvi_wxc_official_rollout/manifest.json",
            "authoring_dependency": "h5py (metadata-only NetCDF/HDF5 preflight)",
        },
    }
