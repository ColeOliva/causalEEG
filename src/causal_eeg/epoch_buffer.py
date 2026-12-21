"""Ring-buffer contract for strictly causal event-locked epoch extraction (Phase 1 TODO)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamEvent:
    """A single stimulus trigger occurring at an absolute sample index."""

    sample_idx: int
    event_code: str
    label: int  # 1 = Rare_Target, 0 = Frequent_NonTarget


@dataclass(frozen=True)
class Epoch:
    """Extracted, baseline-corrected epoch ready for feature extraction or ONNX inference."""

    event: StreamEvent
    data_uv: np.ndarray  # shape (n_epoch_samples, n_channels)
    has_artifact: bool


class EpochRingBuffer:
    """Collects causal samples and emits [tmin, tmax] epochs only once tmax arrives.

    TODO (Phase 1):
      - Maintain a fixed-capacity circular buffer covering >= (tmax - tmin) + slack.
      - Track pending ``StreamEvent`` triggers; emit an ``Epoch`` once
        ``current_sample_idx >= event.sample_idx + post_samples``.
      - Apply baseline subtraction strictly using ``baseline_sec`` (e.g., [-0.2, 0.0] s).
      - Propagate ``has_artifact = True`` if any sample in the epoch window triggered the
        artifact gate.
      - Add offline-vs-streaming epoch parity tests (atol=1e-6).
    """

    def __init__(
        self,
        n_channels: int,
        sample_rate_hz: float = 500.0,
        tmin_sec: float = -0.2,
        tmax_sec: float = 0.8,
        baseline_sec: tuple[float, float] = (-0.2, 0.0),
    ) -> None:
        self.n_channels = n_channels
        self.sample_rate_hz = sample_rate_hz
        self.tmin_sec = tmin_sec
        self.tmax_sec = tmax_sec
        self.baseline_sec = baseline_sec

    def push_chunk(
        self,
        data_uv: np.ndarray,
        artifact_mask: np.ndarray,
        start_sample_idx: int,
        events: list[StreamEvent] | None = None,
    ) -> list[Epoch]:
        """Push a filtered chunk and return any epochs whose post-stimulus window completed."""
        raise NotImplementedError("Implement EpochRingBuffer in Phase 1 (see HANDOFF.md).")
