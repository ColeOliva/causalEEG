"""Strictly causal stateful SOS preprocessing for multi-channel EEG streams.

All online filtering uses ``scipy.signal.sosfilt`` with persistent filter state ``zi``
scaled on the first observed sample per channel to suppress step transients.
Zero-phase ``sosfiltfilt`` is exposed ONLY via ``process_batch_noncausal`` for the
offline-vs-causal ablation study.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .constants import EEG_INDICES


@dataclass(frozen=True)
class FilterConfig:
    sample_rate_hz: float = 500.0
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    bandpass_order: int = 4
    notch_freq_hz: float = 60.0
    notch_q: float = 30.0
    apply_car: bool = True
    car_channel_indices: tuple[int, ...] | None = EEG_INDICES
    artifact_threshold_uv: float = 150.0


@dataclass(frozen=True)
class FilterChunkResult:
    """Output of a single causal chunk step."""

    data: np.ndarray  # shape (n_samples, n_channels), units in uV
    artifact_mask: np.ndarray  # bool array, shape (n_samples,), True if sample exceeds threshold


class CausalPreprocessor:
    """Vectorized stateful cascaded-SOS bandpass + notch + causal CAR + artifact gate."""

    def __init__(self, config: FilterConfig | None = None) -> None:
        self.config = config or FilterConfig()
        self._bp_sos = signal.butter(
            self.config.bandpass_order,
            [self.config.bandpass_low_hz, self.config.bandpass_high_hz],
            btype="bandpass",
            fs=self.config.sample_rate_hz,
            output="sos",
        )
        b_notch, a_notch = signal.iirnotch(
            self.config.notch_freq_hz,
            self.config.notch_q,
            fs=self.config.sample_rate_hz,
        )
        self._notch_sos = signal.tf2sos(b_notch, a_notch)
        self._bp_zi_unit = signal.sosfilt_zi(self._bp_sos)  # (n_sections, 2)
        self._notch_zi_unit = signal.sosfilt_zi(self._notch_sos)  # (n_sections, 2)

        self._bp_zi: np.ndarray | None = None
        self._notch_zi: np.ndarray | None = None
        self._n_channels: int | None = None

    def reset(self) -> None:
        """Reset all stateful filter buffers."""
        self._bp_zi = None
        self._notch_zi = None
        self._n_channels = None

    def _ensure_state(self, first_sample: np.ndarray) -> None:
        n_channels = first_sample.shape[0]
        if self._bp_zi is not None and self._n_channels == n_channels:
            return
        if self._bp_zi is not None and self._n_channels != n_channels:
            raise ValueError(
                f"Expected {self._n_channels} channels, got {n_channels}. Call reset() first."
            )
        # Scale steady-state unit-step zi by each channel's initial sample to avoid DC transients.
        x0 = first_sample.reshape(1, 1, n_channels)
        self._bp_zi = self._bp_zi_unit[:, :, None] * x0
        # Output of a DC-blocking bandpass at steady state is ~0, so initialize notch state at 0.
        self._notch_zi = np.zeros((*self._notch_zi_unit.shape, n_channels), dtype=np.float64)
        self._n_channels = n_channels

    def _apply_car(self, data: np.ndarray) -> np.ndarray:
        if not self.config.apply_car:
            return data
        out = data.copy()
        idx = self.config.car_channel_indices
        if idx is None:
            out -= out.mean(axis=1, keepdims=True)
        else:
            valid = [i for i in idx if i < out.shape[1]]
            if valid:
                out[:, valid] -= out[:, valid].mean(axis=1, keepdims=True)
        return out

    def process_chunk(self, chunk_uv: np.ndarray) -> FilterChunkResult:
        """Filter a contiguous chunk of shape (n_samples, n_channels) strictly causally."""
        arr = np.asarray(chunk_uv, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_channels), got shape {arr.shape}")
        if arr.shape[0] == 0:
            return FilterChunkResult(
                data=np.empty_like(arr),
                artifact_mask=np.zeros(0, dtype=bool),
            )

        self._ensure_state(arr[0])
        assert self._bp_zi is not None and self._notch_zi is not None

        bp, self._bp_zi = signal.sosfilt(self._bp_sos, arr, axis=0, zi=self._bp_zi)
        notched, self._notch_zi = signal.sosfilt(self._notch_sos, bp, axis=0, zi=self._notch_zi)
        referenced = self._apply_car(notched)
        artifact_mask = np.max(np.abs(referenced), axis=1) > self.config.artifact_threshold_uv
        return FilterChunkResult(data=referenced, artifact_mask=artifact_mask)

    def process_batch_noncausal(self, data_uv: np.ndarray) -> FilterChunkResult:
        """Zero-phase offline baseline (sosfiltfilt). Use ONLY for causal-vs-offline ablation."""
        arr = np.asarray(data_uv, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_channels), got shape {arr.shape}")
        bp = signal.sosfiltfilt(self._bp_sos, arr, axis=0)
        notched = signal.sosfiltfilt(self._notch_sos, bp, axis=0)
        referenced = self._apply_car(notched)
        artifact_mask = np.max(np.abs(referenced), axis=1) > self.config.artifact_threshold_uv
        return FilterChunkResult(data=referenced, artifact_mask=artifact_mask)
