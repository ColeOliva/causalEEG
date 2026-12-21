"""Configuration loader for configs/default.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .causal_filter import FilterConfig
from .constants import EEG_INDICES


@dataclass(frozen=True)
class EpochConfig:
    tmin_sec: float = -0.2
    tmax_sec: float = 0.8
    baseline_sec: tuple[float, float] = (-0.2, 0.0)


@dataclass(frozen=True)
class PipelineConfig:
    bids_root: Path
    sample_rate_hz: float
    target_sample_rate_hz: float
    filter: FilterConfig
    epoch: EpochConfig
    roi_channels: tuple[str, ...]
    cv_splits: int
    random_seed: int
    chunk_size_samples: int
    replay_speed: float


def load_config(path: str | Path = "configs/default.yaml") -> PipelineConfig:
    """Load and validate pipeline configuration from YAML."""
    cfg_path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    ds = raw["dataset"]
    pp = raw["preprocessing"]
    ep = raw["epoching"]
    ft = raw["features"]
    va = raw["validation"]
    st = raw["streaming"]

    filter_cfg = FilterConfig(
        sample_rate_hz=float(ds["sample_rate_hz"]),
        bandpass_low_hz=float(pp["bandpass_low_hz"]),
        bandpass_high_hz=float(pp["bandpass_high_hz"]),
        bandpass_order=int(pp["bandpass_order"]),
        notch_freq_hz=float(pp["notch_freq_hz"]),
        notch_q=float(pp["notch_q"]),
        apply_car=bool(pp["apply_car"]),
        car_channel_indices=EEG_INDICES,
        artifact_threshold_uv=float(pp["artifact_threshold_uv"]),
    )
    epoch_cfg = EpochConfig(
        tmin_sec=float(ep["tmin_sec"]),
        tmax_sec=float(ep["tmax_sec"]),
        baseline_sec=(float(ep["baseline_sec"][0]), float(ep["baseline_sec"][1])),
    )
    return PipelineConfig(
        bids_root=Path(ds["bids_root"]),
        sample_rate_hz=float(ds["sample_rate_hz"]),
        target_sample_rate_hz=float(pp["target_sample_rate_hz"]),
        filter=filter_cfg,
        epoch=epoch_cfg,
        roi_channels=tuple(ft["roi_channels"]),
        cv_splits=int(va["n_splits"]),
        random_seed=int(va["random_seed"]),
        chunk_size_samples=int(st["chunk_size_samples"]),
        replay_speed=float(st["replay_speed"]),
    )
