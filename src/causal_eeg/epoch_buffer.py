"""Strictly causal ring-buffer for event-locked EEG epoch extraction."""

from __future__ import annotations

from collections import deque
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
    data_uv: np.ndarray  # shape (n_output_samples, n_channels), units in uV
    has_artifact: bool


class EpochRingBuffer:
    """Collects causal samples and emits [tmin, tmax) epochs only once tmax arrives.

    Uses a fixed-capacity circular buffer of native-rate samples and tracks pending
    ``StreamEvent`` triggers in FIFO order. An epoch covering
    ``[event.sample_idx - pre_samples, event.sample_idx + post_samples)`` is emitted
    on the first ``push_chunk`` call whose end sample index is
    ``>= event.sample_idx + post_samples``.

    Baseline subtraction uses strictly the ``baseline_sec`` sub-window (which must lie
    inside ``[tmin_sec, tmax_sec)``) computed at the native sample rate before optional
    integer-factor decimation. ``has_artifact`` is OR-reduced across the full native-rate
    epoch window so transient artifacts are never dropped by decimation.
    """

    def __init__(
        self,
        n_channels: int,
        sample_rate_hz: float = 500.0,
        tmin_sec: float = -0.2,
        tmax_sec: float = 0.8,
        baseline_sec: tuple[float, float] = (-0.2, 0.0),
        target_sample_rate_hz: float | None = None,
        capacity_samples: int | None = None,
    ) -> None:
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")
        if sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        if tmax_sec <= tmin_sec:
            raise ValueError(f"tmax_sec ({tmax_sec}) must be > tmin_sec ({tmin_sec})")

        b_start, b_end = baseline_sec
        if b_end <= b_start:
            raise ValueError(f"baseline_sec end ({b_end}) must be > start ({b_start})")
        if b_start < tmin_sec - 1e-12 or b_end > tmax_sec + 1e-12:
            raise ValueError(
                f"baseline_sec {baseline_sec} must lie within [{tmin_sec}, {tmax_sec}]"
            )

        self.n_channels = n_channels
        self.sample_rate_hz = float(sample_rate_hz)
        self.tmin_sec = float(tmin_sec)
        self.tmax_sec = float(tmax_sec)
        self.baseline_sec = (float(b_start), float(b_end))

        # Integer sample offsets relative to event.sample_idx (half-open [tmin, tmax)).
        self.pre_samples = int(round(-self.tmin_sec * self.sample_rate_hz))
        self.post_samples = int(round(self.tmax_sec * self.sample_rate_hz))
        self.n_epoch_samples = self.pre_samples + self.post_samples
        if self.n_epoch_samples <= 0:
            raise ValueError("Epoch length must be at least 1 sample.")

        # Baseline slice indices inside the extracted native-rate epoch.
        self.baseline_start_idx = int(round((self.baseline_sec[0] - self.tmin_sec) * self.sample_rate_hz))
        self.baseline_end_idx = int(round((self.baseline_sec[1] - self.tmin_sec) * self.sample_rate_hz))
        if self.baseline_end_idx <= self.baseline_start_idx:
            raise ValueError("Baseline window must cover at least 1 sample.")

        # Optional integer-factor decimation after baseline subtraction.
        if target_sample_rate_hz is None or np.isclose(target_sample_rate_hz, self.sample_rate_hz):
            self.target_sample_rate_hz = self.sample_rate_hz
            self.decimation_factor = 1
        else:
            ratio = self.sample_rate_hz / float(target_sample_rate_hz)
            factor = int(round(ratio))
            if factor < 1 or not np.isclose(ratio, factor, rtol=0.0, atol=1e-9):
                raise ValueError(
                    f"sample_rate_hz ({self.sample_rate_hz}) must be an integer multiple of "
                    f"target_sample_rate_hz ({target_sample_rate_hz})"
                )
            self.decimation_factor = factor
            self.target_sample_rate_hz = self.sample_rate_hz / factor

        min_capacity = max(self.n_epoch_samples * 2, 1)
        if capacity_samples is None:
            self.capacity = max(min_capacity, 2048)
        else:
            if capacity_samples < min_capacity:
                raise ValueError(
                    f"capacity_samples ({capacity_samples}) must be >= {min_capacity}"
                )
            self.capacity = int(capacity_samples)

        self._ring_data = np.zeros((self.capacity, self.n_channels), dtype=np.float64)
        self._ring_artifact = np.zeros(self.capacity, dtype=bool)
        self._pending: deque[StreamEvent] = deque()

        self._first_sample_idx: int | None = None
        self._next_sample_idx: int | None = None
        self.n_emitted: int = 0
        self.n_dropped_incomplete: int = 0
        self.n_artifacts: int = 0

    def reset(self) -> None:
        """Clear all buffered samples, pending events, and counters."""
        self._ring_data.fill(0.0)
        self._ring_artifact.fill(False)
        self._pending.clear()
        self._first_sample_idx = None
        self._next_sample_idx = None
        self.n_emitted = 0
        self.n_dropped_incomplete = 0
        self.n_artifacts = 0

    @property
    def n_pending(self) -> int:
        return len(self._pending)

    @property
    def n_output_samples(self) -> int:
        return len(range(0, self.n_epoch_samples, self.decimation_factor))

    def _read_window(self, abs_start: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Copy a contiguous [abs_start, abs_start + length) window out of the ring."""
        ring_start = abs_start % self.capacity
        first_part = min(length, self.capacity - ring_start)
        second_part = length - first_part

        if second_part == 0:
            data = self._ring_data[ring_start : ring_start + first_part].copy()
            mask = self._ring_artifact[ring_start : ring_start + first_part].copy()
        else:
            data = np.empty((length, self.n_channels), dtype=np.float64)
            data[:first_part] = self._ring_data[ring_start:]
            data[first_part:] = self._ring_data[:second_part]

            mask = np.empty(length, dtype=bool)
            mask[:first_part] = self._ring_artifact[ring_start:]
            mask[first_part:] = self._ring_artifact[:second_part]

        return data, mask

    def _write_slice(
        self,
        data_uv: np.ndarray,
        artifact_mask: np.ndarray,
        start_idx: int,
    ) -> None:
        n = data_uv.shape[0]
        ring_start = start_idx % self.capacity
        first_part = min(n, self.capacity - ring_start)
        second_part = n - first_part

        self._ring_data[ring_start : ring_start + first_part] = data_uv[:first_part]
        self._ring_artifact[ring_start : ring_start + first_part] = artifact_mask[:first_part]
        if second_part > 0:
            self._ring_data[:second_part] = data_uv[first_part:]
            self._ring_artifact[:second_part] = artifact_mask[first_part:]

    def _extract_ready_epochs(self, current_end_idx: int) -> list[Epoch]:
        assert self._first_sample_idx is not None
        oldest_available = max(self._first_sample_idx, current_end_idx - self.capacity)
        emitted: list[Epoch] = []

        while self._pending:
            event = self._pending[0]
            epoch_start = event.sample_idx - self.pre_samples
            epoch_end = event.sample_idx + self.post_samples

            if epoch_start < oldest_available:
                # Pre-stimulus samples are either before stream start or evicted.
                self._pending.popleft()
                self.n_dropped_incomplete += 1
                continue

            if current_end_idx < epoch_end:
                break

            self._pending.popleft()
            epoch_data, epoch_mask = self._read_window(epoch_start, self.n_epoch_samples)

            baseline_mean = epoch_data[self.baseline_start_idx : self.baseline_end_idx].mean(
                axis=0, keepdims=True
            )
            corrected = epoch_data - baseline_mean
            has_artifact = bool(epoch_mask.any())

            if self.decimation_factor > 1:
                corrected = corrected[:: self.decimation_factor].copy()

            self.n_emitted += 1
            if has_artifact:
                self.n_artifacts += 1
            emitted.append(Epoch(event=event, data_uv=corrected, has_artifact=has_artifact))

        return emitted

    def _enqueue_events(self, events: list[StreamEvent], chunk_end_idx: int) -> None:
        if not events:
            return
        # Ensure FIFO ordering by sample index even if caller passes unsorted events.
        for event in sorted(events, key=lambda e: e.sample_idx):
            if event.sample_idx >= chunk_end_idx:
                raise ValueError(
                    f"Event sample_idx {event.sample_idx} is beyond chunk end {chunk_end_idx}."
                )
            if self._pending and event.sample_idx < self._pending[-1].sample_idx:
                # Keep deque sorted if an earlier event slipped in inside the same window.
                inserted = sorted((*self._pending, event), key=lambda e: e.sample_idx)
                self._pending = deque(inserted)
            else:
                self._pending.append(event)

    def push_chunk(
        self,
        data_uv: np.ndarray,
        artifact_mask: np.ndarray,
        start_sample_idx: int,
        events: list[StreamEvent] | None = None,
    ) -> list[Epoch]:
        """Push a filtered chunk and return any epochs whose post-stimulus window completed."""
        arr = np.asarray(data_uv, dtype=np.float64)
        mask = np.asarray(artifact_mask, dtype=bool)
        if arr.ndim != 2 or arr.shape[1] != self.n_channels:
            raise ValueError(
                f"Expected data_uv shape (n_samples, {self.n_channels}), got {arr.shape}"
            )
        if mask.ndim != 1 or mask.shape[0] != arr.shape[0]:
            raise ValueError(
                f"Expected artifact_mask shape ({arr.shape[0]},), got {mask.shape}"
            )

        n_samples = arr.shape[0]
        if n_samples == 0:
            if events:
                raise ValueError("Cannot attach events to an empty chunk.")
            return []

        if self._next_sample_idx is None:
            self._first_sample_idx = int(start_sample_idx)
            self._next_sample_idx = int(start_sample_idx)
        elif start_sample_idx != self._next_sample_idx:
            raise ValueError(
                f"Non-contiguous chunk: expected start_sample_idx={self._next_sample_idx}, "
                f"got {start_sample_idx}. Call reset() to start a new stream."
            )

        sorted_events = sorted(events, key=lambda e: e.sample_idx) if events else []
        for ev in sorted_events:
            if ev.sample_idx < start_sample_idx or ev.sample_idx >= start_sample_idx + n_samples:
                raise ValueError(
                    f"Event sample_idx {ev.sample_idx} outside chunk "
                    f"[{start_sample_idx}, {start_sample_idx + n_samples})."
                )

        # Sub-step chunks larger than n_epoch_samples so pending epochs are emitted before
        # any ring-buffer wraparound can overwrite their samples.
        step = max(1, min(self.n_epoch_samples, self.capacity - self.n_epoch_samples))
        emitted: list[Epoch] = []
        ev_ptr = 0

        for offset in range(0, n_samples, step):
            end_offset = min(offset + step, n_samples)
            sub_start = start_sample_idx + offset
            sub_end = start_sample_idx + end_offset

            sub_events: list[StreamEvent] = []
            while ev_ptr < len(sorted_events) and sorted_events[ev_ptr].sample_idx < sub_end:
                sub_events.append(sorted_events[ev_ptr])
                ev_ptr += 1

            self._write_slice(arr[offset:end_offset], mask[offset:end_offset], sub_start)
            self._enqueue_events(sub_events, sub_end)
            self._next_sample_idx = sub_end
            emitted.extend(self._extract_ready_epochs(sub_end))

        return emitted


def slice_epochs_offline(
    data_uv: np.ndarray,
    artifact_mask: np.ndarray,
    events: list[StreamEvent],
    sample_rate_hz: float = 500.0,
    tmin_sec: float = -0.2,
    tmax_sec: float = 0.8,
    baseline_sec: tuple[float, float] = (-0.2, 0.0),
    target_sample_rate_hz: float | None = None,
) -> list[Epoch]:
    """Reference offline epoch slicer used to verify EpochRingBuffer parity."""
    arr = np.asarray(data_uv, dtype=np.float64)
    mask = np.asarray(artifact_mask, dtype=bool)
    pre_samples = int(round(-tmin_sec * sample_rate_hz))
    post_samples = int(round(tmax_sec * sample_rate_hz))
    b_start = int(round((baseline_sec[0] - tmin_sec) * sample_rate_hz))
    b_end = int(round((baseline_sec[1] - tmin_sec) * sample_rate_hz))

    decim = 1
    if target_sample_rate_hz is not None and not np.isclose(target_sample_rate_hz, sample_rate_hz):
        decim = int(round(sample_rate_hz / float(target_sample_rate_hz)))

    epochs: list[Epoch] = []
    for event in sorted(events, key=lambda e: e.sample_idx):
        start = event.sample_idx - pre_samples
        end = event.sample_idx + post_samples
        if start < 0 or end > arr.shape[0]:
            continue
        window = arr[start:end].copy()
        window -= window[b_start:b_end].mean(axis=0, keepdims=True)
        has_artifact = bool(mask[start:end].any())
        if decim > 1:
            window = window[::decim].copy()
        epochs.append(Epoch(event=event, data_uv=window, has_artifact=has_artifact))
    return epochs
