# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Formal Prithvi-WxC rollout path over the frozen MERRA-2 panel.

The trusted evaluator materializes the official v1.0.0 preprocessing result.
Only current, label-free model inputs cross to the candidate worker.  Future
weather fields and anomaly variances remain evaluator-owned.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import shutil
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from kacobench import asset_paths
from kacobench.evaluation.l3.frozen_io import required_hf_snapshot


FAMILY = "frozen_weather_rollout"
TASK = "MERRA2_global_weather_rollout"
MODEL_ID = "ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M-rollout"
MODEL_REVISION = "53cce4de1e1500dbce42283eae6242e73f60f8a1"
DATA_SOURCE_REVISION = "e2f62b3e19890f1a5e225bb123acb4b33df85ef8"
SOURCE_TAG = "v1.0.0"
SOURCE_REVISION = "79dabfcd17abe77e2d5c696707c0164a04f2ec01"
DATASET_KEY = "prithvi_wxc_official_rollout"
PUBLIC_SELF_CHECK_INITIALIZATION = "2020-01-01T12:00:00Z"
PUBLIC_SELF_CHECK_FILE = "public_merra2_rollout.pt"
PUBLIC_SELF_CHECK_FORMAT = "kaco_prithvi_wxc_public_self_check_v1"
WEIGHT_NAME = "prithvi.wxc.rollout.2300m.v1.pt"
STEPS = 4
CHANNELS = 160
LATITUDES = 360
LONGITUDES = 576
HORIZON_STEPS = (0, 3)
HORIZON_HOURS = (6, 24)
INPUT_KEYS = ("x", "statics", "climates", "input_time", "lead_time")
OUTPUT_SHAPE = (2, CHANNELS, LATITUDES, LONGITUDES)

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


def _install_source_import_path() -> None:
    source = str(asset_paths.source_cache() / "prithvi-wxc-v1.0.0")
    if source not in sys.path:
        sys.path.insert(0, source)


def _verify_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Prithvi-WxC member is missing or empty: {path}")


def _read_jsonl(path: Path, binding: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != int(binding["rows"]):
        raise ValueError(f"frozen Prithvi-WxC row count differs: {path}")
    return rows


def _data_roots(meta: Mapping[str, Any]) -> tuple[Path, Path, dict[str, Any]]:
    data_root = asset_paths.dataset_cache()
    panel = data_root / DATASET_KEY
    source = data_root / "_sources" / f"prithvi_wxc_{DATA_SOURCE_REVISION}"
    return panel, source, meta["eval"]["dataset_asset"]


def load_frozen_weather_examples(
    meta: Mapping[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Read the eight initialization rows before applying an optional cap."""
    del allow_download
    panel, source, processed = _data_roots(meta)
    inputs = _read_jsonl(
        panel / processed["input"]["relative_path"], processed["input"]
    )
    references = _read_jsonl(
        panel / processed["reference"]["relative_path"], processed["reference"]
    )
    selected = processed["selected_initializations"]
    rows: list[dict[str, Any]] = []
    for index, (public, trusted) in enumerate(zip(inputs, references, strict=True)):
        if (
            public.get("sample_id") != trusted.get("sample_id")
            or public.get("initialization_time") != selected[index]
            or type(public.get("history_times")) is not list
            or set((trusted.get("target_times") or {})) != {"+6h", "+24h"}
        ):
            raise ValueError("Prithvi-WxC panel identity/timestamp binding differs")
        rows.append(
            {
                "sample_id": public["sample_id"],
                "initialization_time": public["initialization_time"],
                "history_times": tuple(public["history_times"]),
                "target_times": dict(trusted["target_times"]),
                "source_root": str(source),
            }
        )
    cap = len(rows) if max_examples is None else int(max_examples)
    if type(cap) is not int or isinstance(cap, bool) or not 1 <= cap <= len(rows):
        raise ValueError("Prithvi-WxC max_examples is outside the frozen panel")
    return {TASK: rows[:cap]}


@lru_cache(maxsize=1)
def _dataset(source_text: str):
    _install_source_import_path()
    import PrithviWxC
    from PrithviWxC.dataloaders.merra2_rollout import Merra2RolloutDataset

    if getattr(PrithviWxC, "__version__", None) != "1.0.0":
        raise ValueError(
            "Prithvi-WxC runtime must be the pinned official v1.0.0 package"
        )
    source = Path(source_text)
    return Merra2RolloutDataset(
        time_range=("2020-01-01T00:00:00", "2020-01-06T06:00:00"),
        input_time=-6,
        lead_time=24,
        data_path_surface=source / "merra-2",
        data_path_vertical=source / "merra-2",
        climatology_path_surface=source / "climatology",
        climatology_path_vertical=source / "climatology",
        surface_vars=list(SURFACE_VARIABLES),
        static_surface_vars=list(STATIC_SURFACE_VARIABLES),
        vertical_vars=list(VERTICAL_VARIABLES),
        levels=list(LEVELS),
        roll_longitudes=0,
        positional_encoding="fourier",
    )


@lru_cache(maxsize=2)
def _materialize(source_text: str, initialization_time: str) -> dict[str, Any]:
    import pandas as pd

    _install_source_import_path()
    from PrithviWxC.dataloaders.merra2_rollout import preproc

    raw = _dataset(source_text).get_data(
        pd.Timestamp(initialization_time.replace("Z", ""))
    )
    batch = preproc([raw], {"level": (0, 0), "lat": (0, -1), "lon": (0, 0)})
    expected = {
        "x": (1, 2, CHANNELS, LATITUDES, LONGITUDES),
        "statics": (1, STEPS, 10, LATITUDES, LONGITUDES),
        "climates": (1, STEPS, CHANNELS, LATITUDES, LONGITUDES),
        "ys": (1, STEPS, CHANNELS, LATITUDES, LONGITUDES),
        "input_time": (1,),
        "lead_time": (1, STEPS),
    }
    for key, shape in expected.items():
        value = batch.get(key)
        if tuple(getattr(value, "shape", ())) != shape or not bool(
            value.isfinite().all()
        ):
            raise ValueError(
                f"official Prithvi-WxC processor geometry differs for {key}"
            )
    return batch


def weather_input_tensors(example: Mapping[str, Any], *, device: str) -> dict[str, Any]:
    """Return only current/public tensors, cast to the model dtype."""
    import torch

    batch = _materialize(
        str(example["source_root"]), str(example["initialization_time"])
    )
    return {
        key: batch[key].detach().to(device=device, dtype=torch.float32).contiguous()
        for key in INPUT_KEYS
    }


def public_weather_self_check_example() -> dict[str, Any]:
    """Return one real MERRA-2 row excluded from the eight-row formal panel."""

    data_root = asset_paths.dataset_cache()
    source = data_root / "_sources" / f"prithvi_wxc_{DATA_SOURCE_REVISION}"
    return {
        "sample_id": "public_merra2_20200101_12",
        "initialization_time": PUBLIC_SELF_CHECK_INITIALIZATION,
        "history_times": (
            "2020-01-01T06:00:00Z",
            PUBLIC_SELF_CHECK_INITIALIZATION,
        ),
        "target_times": {
            "+6h": "2020-01-01T18:00:00Z",
            "+24h": "2020-01-02T12:00:00Z",
        },
        "source_root": str(source),
    }


def _trusted_targets(example: Mapping[str, Any]) -> Any:
    import torch

    batch = _materialize(
        str(example["source_root"]), str(example["initialization_time"])
    )
    target = (
        batch["ys"][:, HORIZON_STEPS].squeeze(0).to(dtype=torch.float32).contiguous()
    )
    if tuple(target.shape) != OUTPUT_SHAPE:
        raise ValueError("Prithvi-WxC trusted target geometry differs")
    return target


def _official_scalers(source: Path) -> tuple[Any, Any, Any, Any, Any]:
    _install_source_import_path()
    from PrithviWxC.dataloaders.merra2 import (
        input_scalers,
        output_scalers,
        static_input_scalers,
    )

    climate = source / "climatology"
    input_mu, input_sigma = input_scalers(
        list(SURFACE_VARIABLES),
        list(VERTICAL_VARIABLES),
        list(LEVELS),
        climate / "musigma_surface.nc",
        climate / "musigma_vertical.nc",
    )
    static_mu, static_sigma = static_input_scalers(
        climate / "musigma_surface.nc",
        list(STATIC_SURFACE_VARIABLES),
        unscaled_params=7,
    )
    output_variance = output_scalers(
        list(SURFACE_VARIABLES),
        list(VERTICAL_VARIABLES),
        list(LEVELS),
        climate / "anomaly_variance_surface.nc",
        climate / "anomaly_variance_vertical.nc",
    )
    return input_mu, input_sigma, static_mu, static_sigma, output_variance


def _checkpoint_paths() -> tuple[Path, Path]:
    snapshot = required_hf_snapshot(
        MODEL_ID,
        MODEL_REVISION,
        ValueError("set KACO_CHECKPOINT_CACHE to the prepared checkpoint root"),
    )
    checkpoint, config = snapshot / WEIGHT_NAME, snapshot / "config.yaml"
    if not config.is_file():
        raise ValueError("Prithvi-WxC checkpoint/config member identity differs")
    return checkpoint, config


def _synthetic_weather_inputs(
    input_mu: Any,
    input_sigma: Any,
    static_mu: Any,
    static_sigma: Any,
    *,
    device: str,
) -> dict[str, Any]:
    """Build a fixed public weather-shaped field without opening scored data."""
    import torch

    input_mu = input_mu.reshape(-1).to(device=device, dtype=torch.float32)
    input_sigma = input_sigma.reshape(-1).to(device=device, dtype=torch.float32)
    static_mu = static_mu.reshape(-1).to(device=device, dtype=torch.float32)
    static_sigma = static_sigma.reshape(-1).to(device=device, dtype=torch.float32)
    if input_mu.numel() != CHANNELS or input_sigma.numel() != CHANNELS:
        raise ValueError("Prithvi-WxC input scaler geometry differs")
    if static_mu.numel() != 11 or static_sigma.numel() != 11:
        raise ValueError("Prithvi-WxC static scaler geometry differs")

    latitude_degrees = (
        torch.arange(
            LATITUDES,
            device=device,
            dtype=torch.float32,
        )
        .mul_(0.5)
        .sub_(90.0)
    )
    longitude_degrees = (
        torch.arange(
            LONGITUDES,
            device=device,
            dtype=torch.float32,
        )
        .mul_(0.625)
        .sub_(180.0)
    )
    latitude = latitude_degrees.mul(math.pi / 180).reshape(
        1,
        1,
        1,
        LATITUDES,
        1,
    )
    longitude = longitude_degrees.mul(math.pi / 180).reshape(
        1,
        1,
        1,
        1,
        LONGITUDES,
    )
    spatial = (
        0.45 * torch.sin(latitude)
        + 0.25 * torch.cos(longitude)
        + 0.10 * torch.sin(2 * longitude)
    )

    def field(steps: int, mu: Any, sigma: Any, channel_span: float, time_span: float):
        channels = int(mu.numel())
        value = torch.empty(
            (1, steps, channels, LATITUDES, LONGITUDES),
            device=device,
            dtype=torch.float32,
        )
        value.copy_(spatial)
        value.add_(
            torch.linspace(
                -channel_span,
                channel_span,
                channels,
                device=device,
            ).reshape(1, 1, channels, 1, 1)
        )
        value.add_(
            torch.linspace(
                -time_span,
                time_span,
                steps,
                device=device,
            ).reshape(1, steps, 1, 1, 1)
        )
        value.mul_(sigma.reshape(1, 1, channels, 1, 1))
        value.add_(mu.reshape(1, 1, channels, 1, 1))
        return value

    statics = torch.empty(
        (1, STEPS, 10, LATITUDES, LONGITUDES),
        device=device,
        dtype=torch.float32,
    )
    statics[:, :, 0].copy_(latitude_degrees.reshape(1, 1, LATITUDES, 1))
    statics[:, :, 1].copy_(longitude_degrees.reshape(1, 1, 1, LONGITUDES))
    lead_hours = torch.arange(1, STEPS + 1, device=device, dtype=torch.float32).mul_(6)
    day_of_year = 182 + torch.floor(lead_hours / 24)
    hour_of_day = torch.remainder(lead_hours, 24)
    time_features = torch.stack(
        (
            torch.cos(2 * math.pi * day_of_year / 366),
            torch.sin(2 * math.pi * day_of_year / 366),
            torch.cos(2 * math.pi * hour_of_day / 24),
            torch.sin(2 * math.pi * hour_of_day / 24),
        ),
        dim=1,
    )
    statics[:, :, 2:6].copy_(time_features.reshape(1, STEPS, 4, 1, 1))
    static_surface = statics[:, :, 6:]
    static_surface.copy_(spatial)
    static_surface.add_(
        torch.linspace(-0.12, 0.12, 4, device=device).reshape(1, 1, 4, 1, 1)
    )
    static_surface.mul_(static_sigma[7:].reshape(1, 1, 4, 1, 1))
    static_surface.add_(static_mu[7:].reshape(1, 1, 4, 1, 1))

    return {
        "x": field(2, input_mu, input_sigma, 0.10, 0.04),
        "statics": statics,
        "climates": field(STEPS, input_mu, input_sigma, 0.10, 0.06),
        "input_time": torch.tensor([6.0], device=device, dtype=torch.float32),
        "lead_time": torch.full(
            (1, STEPS),
            6.0,
            device=device,
            dtype=torch.float32,
        ),
    }


def build_frozen_weather_case_input(
    meta: Mapping[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    """Strict-load the exact local checkpoint; this path never downloads."""
    root = Path(root).resolve()
    del allow_download
    import torch
    import yaml

    _install_source_import_path()
    from PrithviWxC.model import PrithviWxC

    private = isinstance(meta.get("eval"), Mapping)
    if private:
        _panel, source, _asset = _data_roots(meta)
    else:
        source = root / "prithvi_selfcheck"
    checkpoint, config_path = _checkpoint_paths()
    _verify_file(checkpoint)
    _verify_file(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["params"]
    input_mu, input_sigma, static_mu, static_sigma, output_variance = _official_scalers(
        source
    )
    module = PrithviWxC(
        in_channels=config["in_channels"],
        input_size_time=config["input_size_time"],
        in_channels_static=config["in_channels_static"],
        input_scalers_mu=input_mu,
        input_scalers_sigma=input_sigma,
        input_scalers_epsilon=0.0,
        static_input_scalers_mu=static_mu,
        static_input_scalers_sigma=static_sigma,
        static_input_scalers_epsilon=0.0,
        output_scalers=torch.sqrt(output_variance),
        n_lats_px=config["n_lats_px"],
        n_lons_px=config["n_lons_px"],
        patch_size_px=tuple(config["patch_size_px"]),
        mask_unit_size_px=tuple(config["mask_unit_size_px"]),
        mask_ratio_inputs=0.0,
        embed_dim=config["embed_dim"],
        n_blocks_encoder=config["n_blocks_encoder"],
        n_blocks_decoder=config["n_blocks_decoder"],
        mlp_multiplier=config["mlp_multiplier"],
        n_heads=config["n_heads"],
        dropout=config["dropout"],
        drop_path=config["drop_path"],
        parameter_dropout=config["parameter_dropout"],
        residual="climate",
        masking_mode=config.get("masking_mode", "both"),
        positional_encoding="fourier",
        decoder_shifting=bool(
            config.get("decoder_shifting", config.get("decoder_shift", True))
        ),
        checkpoint_encoder=[],
        checkpoint_decoder=[],
    )
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state_dict = artifact.get("model_state", artifact)
    module.load_state_dict(state_dict, strict=True)
    module = module.eval().to(device=device, dtype=torch.float32)
    public_tensors = (
        _synthetic_weather_inputs(
            input_mu,
            input_sigma,
            static_mu,
            static_sigma,
            device=device,
        )
        if private
        else load_public_weather_self_check(root, device=device)[0]
    )
    return {
        "module": module,
        "model_kind": "prithvi_wxc_four_step_rollout",
        "_dtype": torch.float32,
        **public_tensors,
    }


def load_frozen_weather_helper(_recipe: Any, *, allow_download: bool = True) -> None:
    del allow_download
    return None


def frozen_weather_rollout_baseline(case_input: Mapping[str, Any]) -> Any:
    """Execute the frozen four-step phase and retain only +6h and +24h."""
    import torch

    x = case_input["x"]
    last = x[:, 1]
    outputs = []
    batch = {
        "x": x,
        "input_time": case_input["input_time"],
        "lead_time": case_input["lead_time"][..., 0],
    }
    module = case_input["module"]
    prior_mask = getattr(module, "mask_ratio_inputs", None)
    try:
        with torch.inference_mode():
            for step in range(STEPS):
                if step > 0 and prior_mask is not None:
                    module.mask_ratio_inputs = 0.0
                batch["static"] = case_input["statics"][:, step]
                batch["climate"] = case_input["climates"][:, step]
                prediction = module(batch)
                if tuple(prediction.shape) != (1, CHANNELS, LATITUDES, LONGITUDES):
                    raise ValueError("Prithvi-WxC model output geometry differs")
                if step in HORIZON_STEPS:
                    outputs.append(prediction[0])
                batch["x"] = torch.cat((last[:, None], prediction[:, None]), dim=1)
                last = prediction
    finally:
        if prior_mask is not None:
            module.mask_ratio_inputs = prior_mask
    return torch.stack(outputs, dim=0)


def make_frozen_weather_baseline_fn(*, case_input: Any, ref_dtype: Any) -> Any:
    del case_input, ref_dtype
    return frozen_weather_rollout_baseline


def validate_weather_forecast(output: Any) -> Any:
    import torch

    if (
        type(output) is not torch.Tensor
        or output.layout is not torch.strided
        or not output.is_floating_point()
        or output.is_complex()
        or tuple(output.shape) != OUTPUT_SHAPE
    ):
        raise ValueError(
            f"Prithvi-WxC carrier must be a dense floating {OUTPUT_SHAPE} tensor"
        )
    clean = output.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(clean).all()) or bool((clean.abs() > 1.0e20).any()):
        raise ValueError(
            "Prithvi-WxC carrier contains NaN/Inf or exceeds the numeric bound"
        )
    return clean


def _anomaly_variance(source_text: str) -> Any:
    _install_source_import_path()
    from PrithviWxC.dataloaders.merra2 import output_scalers

    source = Path(source_text)
    return output_scalers(
        list(SURFACE_VARIABLES),
        list(VERTICAL_VARIABLES),
        list(LEVELS),
        source / "climatology/anomaly_variance_surface.nc",
        source / "climatology/anomaly_variance_vertical.nc",
    ).to(dtype=__import__("torch").float32)


def _normalized_latitude_rmse(prediction: Any, target: Any, variance: Any) -> Any:
    """Per-horizon, per-variable official latitude RMSE divided by sigma."""
    import torch

    latitudes = torch.linspace(-90.0, 90.0, LATITUDES + 1, dtype=torch.float64)[:-1]
    weights = torch.cos(torch.deg2rad(latitudes)).clamp_min(0.0).to(torch.float32)
    error = (prediction - target).square()
    numerator = (error * weights.reshape(1, 1, LATITUDES, 1)).sum(dim=(2, 3))
    denominator = weights.sum() * LONGITUDES
    rmse = torch.sqrt(numerator / denominator)
    return rmse / torch.sqrt(variance.reshape(1, CHANNELS))


def trusted_weather_score(
    examples: Sequence[Mapping[str, Any]], forecasts: Sequence[Any]
) -> dict[str, Any]:
    if len(examples) != len(forecasts) or not examples:
        raise ValueError("Prithvi-WxC scoring requires aligned non-empty rows")
    variance = _anomaly_variance(str(examples[0]["source_root"]))
    targets = [_trusted_targets(example) for example in examples]
    return score_weather_forecasts(forecasts, targets, variance)


def score_weather_forecasts(
    forecasts: Sequence[Any],
    targets: Sequence[Any],
    variance: Any,
) -> dict[str, Any]:
    """Apply the formal weather metric to already materialized targets."""

    if len(forecasts) != len(targets) or not forecasts:
        raise ValueError("Prithvi-WxC scoring requires aligned non-empty rows")
    if tuple(variance.shape) != (CHANNELS,) or not bool((variance > 0).all()):
        raise ValueError("Prithvi-WxC anomaly variance differs")
    components = {6: [], 24: []}
    for raw, target in zip(forecasts, targets, strict=True):
        prediction = validate_weather_forecast(raw)
        target = validate_weather_forecast(target)
        normalized = _normalized_latitude_rmse(prediction, target, variance)
        for index, horizon in enumerate(HORIZON_HOURS):
            components[horizon].append(float(normalized[index].mean().item()))
    horizon_means = {
        f"{horizon}h": math.fsum(values) / len(values)
        for horizon, values in components.items()
    }
    mean = math.fsum(horizon_means.values()) / len(horizon_means)
    return {
        "metric": "variable_normalized_latitude_weighted_RMSE_at_6h_and_24h",
        "normalized_rmse": mean,
        "components": horizon_means,
        "score": mean,
        "count": len(forecasts),
    }


def materialize_public_weather_self_check() -> dict[str, Any]:
    """Materialize the one public MERRA-2 row before entering the Agent workspace."""

    example = public_weather_self_check_example()
    return {
        "format": PUBLIC_SELF_CHECK_FORMAT,
        "initialization_time": PUBLIC_SELF_CHECK_INITIALIZATION,
        "inputs": weather_input_tensors(example, device="cpu"),
        "target": _trusted_targets(example),
        "variance": _anomaly_variance(str(example["source_root"])),
    }


@lru_cache(maxsize=1)
def _load_public_weather_self_check(path_text: str) -> dict[str, Any]:
    import torch

    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(
            f"Prithvi-WxC public self-check fixture is missing: {path}. "
            "Rebuild the solver workspace."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        type(payload) is not dict
        or payload.get("format") != PUBLIC_SELF_CHECK_FORMAT
        or payload.get("initialization_time") != PUBLIC_SELF_CHECK_INITIALIZATION
    ):
        raise ValueError("Prithvi-WxC public self-check fixture identity differs")
    inputs = payload.get("inputs")
    target = payload.get("target")
    variance = payload.get("variance")
    expected = {
        "x": (1, 2, CHANNELS, LATITUDES, LONGITUDES),
        "statics": (1, STEPS, 10, LATITUDES, LONGITUDES),
        "climates": (1, STEPS, CHANNELS, LATITUDES, LONGITUDES),
        "input_time": (1,),
        "lead_time": (1, STEPS),
    }
    if type(inputs) is not dict:
        raise ValueError("Prithvi-WxC public self-check inputs are missing")
    for key, shape in expected.items():
        value = inputs.get(key)
        if (
            type(value) is not torch.Tensor
            or tuple(value.shape) != shape
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"Prithvi-WxC public self-check input differs: {key}")
    validate_weather_forecast(target)
    if (
        type(variance) is not torch.Tensor
        or tuple(variance.shape) != (CHANNELS,)
        or not bool(torch.isfinite(variance).all())
        or not bool((variance > 0).all())
    ):
        raise ValueError("Prithvi-WxC public self-check variance differs")
    return payload


def install_public_build_assets(root: str | Path, dataset_cache: str | Path) -> None:
    """Stage the public scalers and public rollout used by handoff and the worker."""
    import torch

    source = (
        Path(dataset_cache)
        / "_sources"
        / f"prithvi_wxc_{DATA_SOURCE_REVISION}"
        / "climatology"
    )
    target = Path(root) / "prithvi_selfcheck"
    climate_target = target / "climatology"
    climate_target.mkdir(parents=True, exist_ok=True)
    for name in (
        "musigma_surface.nc",
        "musigma_vertical.nc",
        "anomaly_variance_surface.nc",
        "anomaly_variance_vertical.nc",
    ):
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Prithvi-WxC self-check scaler is missing: {path}. Run `make l3-cache` first."
            )
        shutil.copyfile(path, climate_target / name)
    torch.save(materialize_public_weather_self_check(), target / PUBLIC_SELF_CHECK_FILE)


def load_public_weather_self_check(
    root: str | Path,
    *,
    device: str,
) -> tuple[dict[str, Any], Any, Any]:
    """Load only the staged public row; the protected formal panel remains inaccessible."""

    import torch

    path = Path(root).resolve() / "prithvi_selfcheck" / PUBLIC_SELF_CHECK_FILE
    payload = _load_public_weather_self_check(str(path))
    inputs = {
        key: payload["inputs"][key]
        .to(
            device=device,
            dtype=torch.float32,
        )
        .contiguous()
        for key in INPUT_KEYS
    }
    return inputs, payload["target"], payload["variance"]


def eval_frozen_weather_accuracy(
    forward_fn: Any,
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    helper: Any,
    normalization_by_task: Mapping[str, str],
    case_input: Mapping[str, Any],
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    del helper, normalization_by_task
    if set(by_task) != {TASK} or not by_task[TASK]:
        raise ValueError(f"Prithvi-WxC formal route accepts only non-empty {TASK}")
    forecasts = []
    for example in by_task[TASK]:
        ci = dict(case_input)
        ci.update(weather_input_tensors(example, device=device))
        forecasts.append(forward_fn(ci))
    result = trusted_weather_score(by_task[TASK], forecasts)
    return float(result["score"]), [{"task": TASK, "acc": result["score"], **result}]


def isolated_frozen_weather_accuracy(
    proxy: Any,
    examples: Sequence[Mapping[str, Any]],
    *,
    device: str,
) -> tuple[float, list[dict[str, Any]]]:
    forecasts = [
        proxy.run_accuracy(
            family=FAMILY,
            case_input_tensors=weather_input_tensors(example, device=device),
            rows=[
                {"horizons": list(HORIZON_HOURS), "output_shape": list(OUTPUT_SHAPE)}
            ],
        )
        for example in examples
    ]
    result = trusted_weather_score(examples, forecasts)
    return float(result["score"]), [{"task": TASK, "acc": result["score"], **result}]


def prepare_frozen_weather_timing(
    *,
    scored_by_task,
    helper,
    case_input,
    params,
    ref_dtype,
    baseline_fn,
    device,
    timed_input_seed=None,
    n_prompts=None,
):
    del helper, params, ref_dtype, baseline_fn, timed_input_seed, n_prompts  # fmt: skip
    examples = scored_by_task.get(TASK) or []
    if not examples:
        raise ValueError("Prithvi-WxC timing requires a frozen example")

    def input_for(index: int):
        ci = dict(case_input)
        ci.update(
            weather_input_tensors(examples[int(index) % len(examples)], device=device)
        )
        return ci

    return (lambda fn: lambda ci: fn(ci)), input_for, "autoregressive_rollout"


__all__ = [
    "FAMILY",
    "TASK",
    "INPUT_KEYS",
    "OUTPUT_SHAPE",
    "build_frozen_weather_case_input",
    "load_frozen_weather_helper",
    "load_frozen_weather_examples",
    "weather_input_tensors",
    "frozen_weather_rollout_baseline",
    "make_frozen_weather_baseline_fn",
    "validate_weather_forecast",
    "trusted_weather_score",
    "eval_frozen_weather_accuracy",
    "isolated_frozen_weather_accuracy",
    "prepare_frozen_weather_timing",
]
