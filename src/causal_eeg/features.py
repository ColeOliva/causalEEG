"""Spatial ERP + Welch PSD feature extraction with anti-leakage guards.

Preserves spatial P300 topography by extracting per-channel features on midline /
parietal-occipital ROIs (``Pz``, ``CPz``, ``Cz``, ``Fz``, ``Oz``) rather than
averaging across all 29 EEG channels. Strictly forbids metadata/timing columns
from entering any model feature matrix.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .constants import ALL_CHANNELS, FORBIDDEN_FEATURE_COLUMNS, ROI_CHANNELS

DEFAULT_ERP_WINDOWS_SEC: dict[str, tuple[float, float]] = {
    "n1": (0.08, 0.14),
    "p2": (0.15, 0.25),
    "p3": (0.25, 0.50),
}

DEFAULT_BANDPOWER_HZ: dict[str, tuple[float, float]] = {
    "theta": (4.0, 7.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
}


def assert_no_forbidden_features(feature_names: Iterable[str]) -> None:
    """Raise ValueError if any forbidden metadata/timing column appears in features."""
    names = list(feature_names)
    lowered = {name.lower(): name for name in names}
    hits = sorted(
        lowered[f.lower()] for f in FORBIDDEN_FEATURE_COLUMNS if f.lower() in lowered
    )
    if hits:
        raise ValueError(
            f"Data leakage detected: forbidden metadata/timing columns in feature matrix: {hits}"
        )


def assert_disjoint_subject_splits(
    groups: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Verify zero subject overlap between train and validation/test indices in every fold."""
    grp = np.asarray(groups)
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_subjects = set(np.unique(grp[train_idx]).tolist())
        val_subjects = set(np.unique(grp[val_idx]).tolist())
        overlap = train_subjects.intersection(val_subjects)
        if overlap:
            raise ValueError(
                f"Subject leakage detected in fold {fold_idx}: overlapping subjects {sorted(overlap)}"
            )


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate_hz: float = 250.0
    tmin_sec: float = -0.2
    roi_channels: tuple[str, ...] = ROI_CHANNELS
    channel_names: tuple[str, ...] = ALL_CHANNELS
    erp_windows_sec: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_ERP_WINDOWS_SEC)
    )
    bandpower_hz: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_BANDPOWER_HZ)
    )
    psd_tmin_sec: float = 0.0
    eps: float = 1e-12


class SpatialERPFeatureExtractor:
    """Extract channel-specific ERP window statistics and Hann-windowed Welch bandpower."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        name_to_idx = {name: i for i, name in enumerate(self.config.channel_names)}
        missing = [ch for ch in self.config.roi_channels if ch not in name_to_idx]
        if missing:
            raise ValueError(f"ROI channels not found in channel_names: {missing}")
        self._roi_indices = [name_to_idx[ch] for ch in self.config.roi_channels]
        self._feature_names = self._build_feature_names()
        assert_no_forbidden_features(self._feature_names)

    def _build_feature_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for ch in self.config.roi_channels:
            for win_name in self.config.erp_windows_sec:
                names.append(f"erp_{ch}_{win_name}_mean")
                names.append(f"erp_{ch}_{win_name}_std")
                names.append(f"erp_{ch}_{win_name}_slope")
            for band_name in self.config.bandpower_hz:
                names.append(f"welch_{ch}_{band_name}_logpow")
        # Compact P300 parietal-vs-frontal contrast preserves spatial topography explicitly.
        if "Pz" in self.config.roi_channels and "Fz" in self.config.roi_channels and "p3" in self.config.erp_windows_sec:
            names.append("erp_Pz_minus_Fz_p3_mean")
        return tuple(names)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    def _window_slice(self, start_sec: float, end_sec: float, n_samples: int) -> slice:
        fs = self.config.sample_rate_hz
        start_idx = max(0, int(round((start_sec - self.config.tmin_sec) * fs)))
        end_idx = min(n_samples, int(round((end_sec - self.config.tmin_sec) * fs)))
        if end_idx <= start_idx:
            raise ValueError(
                f"Window [{start_sec}, {end_sec}] s is empty for n_samples={n_samples}, "
                f"fs={fs}, tmin={self.config.tmin_sec}."
            )
        return slice(start_idx, end_idx)

    def transform_epoch(self, epoch_uv: np.ndarray) -> np.ndarray:
        """Extract a 1D float64 feature vector from one epoch of shape (n_samples, n_channels)."""
        arr = np.asarray(epoch_uv, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D epoch (n_samples, n_channels), got shape {arr.shape}")
        return self.transform_batch(arr[None, :, :])[0]

    def transform_batch(self, epochs_uv: np.ndarray) -> np.ndarray:
        """Extract features for a batch of shape (n_epochs, n_samples, n_channels)."""
        arr = np.asarray(epochs_uv, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(
                f"Expected 3D batch (n_epochs, n_samples, n_channels), got shape {arr.shape}"
            )
        n_epochs, n_samples, _ = arr.shape
        roi_data = arr[:, :, self._roi_indices]  # (n_epochs, n_samples, n_roi)
        n_roi = roi_data.shape[2]

        cols: list[np.ndarray] = []
        erp_slices = {
            name: self._window_slice(w[0], w[1], n_samples)
            for name, w in self.config.erp_windows_sec.items()
        }

        psd_start = max(0, int(round((self.config.psd_tmin_sec - self.config.tmin_sec) * self.config.sample_rate_hz)))
        post_data = roi_data[:, psd_start:, :]
        nperseg = min(post_data.shape[1], 128)
        if nperseg < 8:
            raise ValueError(f"Post-stimulus segment too short for Welch PSD: {post_data.shape[1]} samples")
        freqs, psd = signal.welch(
            post_data,
            fs=self.config.sample_rate_hz,
            window="hann",
            nperseg=nperseg,
            axis=1,
        )

        # Precompute channel-mean P3 values for Pz - Fz contrast.
        p3_means_by_ch: dict[str, np.ndarray] = {}

        for roi_pos, ch_name in enumerate(self.config.roi_channels):
            for win_name, sl in erp_slices.items():
                seg = roi_data[:, sl, roi_pos]
                mean_val = seg.mean(axis=1)
                std_val = seg.std(axis=1)
                # Normalized linear slope (uV / window).
                x = np.linspace(-0.5, 0.5, seg.shape[1], dtype=np.float64)
                denom = float(np.dot(x, x))
                centered = seg - mean_val[:, None]
                slope_val = (centered @ x) / denom if denom > 0 else np.zeros(n_epochs)
                cols.extend([mean_val, std_val, slope_val])
                if win_name == "p3":
                    p3_means_by_ch[ch_name] = mean_val

            for low_hz, high_hz in self.config.bandpower_hz.values():
                freq_mask = (freqs >= low_hz) & (freqs <= high_hz)
                if not np.any(freq_mask):
                    raise ValueError(
                        f"No Welch frequency bins in [{low_hz}, {high_hz}] Hz for nperseg={nperseg}"
                    )
                band_power = np.trapezoid(psd[:, freq_mask, roi_pos], freqs[freq_mask], axis=1)
                cols.append(np.log10(np.maximum(band_power, self.config.eps)))

        if "Pz" in p3_means_by_ch and "Fz" in p3_means_by_ch:
            cols.append(p3_means_by_ch["Pz"] - p3_means_by_ch["Fz"])

        features = np.column_stack(cols)
        assert features.shape == (n_epochs, n_roi * (len(erp_slices) * 3 + len(self.config.bandpower_hz)) + int("Pz" in p3_means_by_ch and "Fz" in p3_means_by_ch))
        return features
