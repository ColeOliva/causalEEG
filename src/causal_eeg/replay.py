"""BIDS streaming replay interface + synthetic stream generator for tests/CI."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import ALL_CHANNELS, SAMPLE_RATE_HZ
from .epoch_buffer import StreamEvent


@dataclass(frozen=True)
class StreamChunk:
    """One chunked EEG packet emitted by a replay source."""

    data_uv: np.ndarray  # shape (n_samples, n_channels), explicitly in microvolts (uV)
    start_sample_idx: int
    events: tuple[StreamEvent, ...] = ()


def iter_synthetic_chunks(
    n_samples: int = 2500,
    n_channels: int = len(ALL_CHANNELS),
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    chunk_size: int = 25,
    seed: int = 42,
) -> Iterator[StreamChunk]:
    """Generate a reproducible synthetic EEG + 60 Hz line-noise stream in microvolts (uV)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    alpha = 12.0 * np.sin(2.0 * np.pi * 10.0 * t)[:, None]
    line_noise = 8.0 * np.sin(2.0 * np.pi * 60.0 * t)[:, None]
    dc_offsets = rng.uniform(-50.0, 50.0, size=(1, n_channels))
    noise = rng.normal(0.0, 5.0, size=(n_samples, n_channels))
    signal_uv = dc_offsets + alpha + line_noise + noise

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        yield StreamChunk(data_uv=signal_uv[start:end], start_sample_idx=start)


def iter_bids_chunks(
    set_path: Path,
    events_tsv_path: Path,
    chunk_size: int = 25,
) -> Iterator[StreamChunk]:
    """Yield fixed-size microvolt chunks from an OpenNeuro ds007056 EEGLAB ``.set`` recording.

    TODO (Phase 1):
      - Load with ``mne.io.read_raw_eeglab(set_path, preload=True)`` (convert V -> uV via * 1e6).
      - Verify channel order matches ``constants.ALL_CHANNELS`` (29 EEG + 3 EOG).
      - Parse ``events_tsv_path`` using ``constants.EVENT_CODE_TO_LABEL``; ignore non-stimulus codes.
      - Yield ``StreamChunk`` packets with exact sample indices for ``EpochRingBuffer``.
    """
    raise NotImplementedError("Implement iter_bids_chunks in Phase 1 (see HANDOFF.md).")
