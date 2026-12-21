"""BIDS streaming replay reader + synthetic stream generators for tests/CI/demo."""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import (
    ALL_CHANNELS,
    EEG_CHANNELS,
    EVENT_CODE_TO_LABEL,
    IGNORED_EVENT_CODES,
    SAMPLE_RATE_HZ,
)
from .epoch_buffer import StreamEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamChunk:
    """One chunked EEG packet emitted by a replay source."""

    data_uv: np.ndarray  # shape (n_samples, n_channels), explicitly in microvolts (uV)
    start_sample_idx: int
    events: tuple[StreamEvent, ...] = ()


@dataclass(frozen=True)
class BidsSubjectFiles:
    """File paths for one OpenNeuro ds007056 VisualOddball subject recording."""

    subject_id: str
    set_path: Path
    events_tsv_path: Path
    channels_tsv_path: Path | None = None


def parse_events_tsv(
    events_tsv_path: Path,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> tuple[list[StreamEvent], dict[str, int]]:
    """Parse a BIDS ``*_events.tsv`` file into sorted stimulus ``StreamEvent`` objects.

    Returns ``(events, stats)`` where ``stats`` tracks ignored and unknown event counts
    explicitly instead of silently dropping rows.
    """
    events: list[StreamEvent] = []
    stats: dict[str, int] = {"total_rows": 0, "kept": 0, "ignored_known": 0, "unknown": 0}

    with Path(events_tsv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "value" not in reader.fieldnames:
            raise ValueError(
                f"Expected 'value' column in {events_tsv_path}, got {reader.fieldnames}"
            )
        has_sample = "sample" in reader.fieldnames
        has_onset = "onset" in reader.fieldnames
        if not has_sample and not has_onset:
            raise ValueError(
                f"Expected 'sample' or 'onset' column in {events_tsv_path}, got {reader.fieldnames}"
            )

        for row in reader:
            stats["total_rows"] += 1
            raw_code = (row.get("value") or "").strip()
            if raw_code in IGNORED_EVENT_CODES:
                stats["ignored_known"] += 1
                continue
            label = EVENT_CODE_TO_LABEL.get(raw_code)
            if label is None:
                stats["unknown"] += 1
                logger.warning("Unknown event code %r in %s; skipping row.", raw_code, events_tsv_path)
                continue

            if has_sample and (row.get("sample") or "").strip() not in ("", "n/a"):
                # EEGLAB/BIDS 'sample' is 1-based in some exports; prefer integer conversion of
                # onset * fs when present, else fall back to sample index directly.
                sample_val = float(row["sample"])
                if has_onset and (row.get("onset") or "").strip() not in ("", "n/a"):
                    sample_idx = int(round(float(row["onset"]) * sample_rate_hz))
                else:
                    sample_idx = int(round(sample_val))
            elif has_onset and (row.get("onset") or "").strip() not in ("", "n/a"):
                sample_idx = int(round(float(row["onset"]) * sample_rate_hz))
            else:
                stats["unknown"] += 1
                logger.warning("Row missing usable onset/sample in %s; skipping.", events_tsv_path)
                continue

            if sample_idx < 0:
                stats["unknown"] += 1
                logger.warning("Negative sample_idx %d in %s; skipping.", sample_idx, events_tsv_path)
                continue

            events.append(StreamEvent(sample_idx=sample_idx, event_code=raw_code, label=label))
            stats["kept"] += 1

    events.sort(key=lambda e: e.sample_idx)
    return events, stats


def discover_bids_subjects(
    bids_root: str | Path,
    task: str = "VisualOddball",
) -> list[BidsSubjectFiles]:
    """Discover all complete ``sub-*`` EEGLAB recordings under a ds007056 BIDS root."""
    root = Path(bids_root)
    if not root.exists():
        raise FileNotFoundError(f"BIDS root does not exist: {root}")

    subjects: list[BidsSubjectFiles] = []
    for sub_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("sub-")):
        eeg_dir = sub_dir / "eeg"
        if not eeg_dir.is_dir():
            logger.warning("Skipping %s: missing eeg/ directory.", sub_dir.name)
            continue
        set_path = eeg_dir / f"{sub_dir.name}_task-{task}_eeg.set"
        events_path = eeg_dir / f"{sub_dir.name}_task-{task}_events.tsv"
        channels_path = eeg_dir / f"{sub_dir.name}_task-{task}_channels.tsv"
        if not set_path.exists() or not events_path.exists():
            logger.warning(
                "Skipping %s: missing %s or %s.",
                sub_dir.name,
                set_path.name,
                events_path.name,
            )
            continue
        subjects.append(
            BidsSubjectFiles(
                subject_id=sub_dir.name,
                set_path=set_path,
                events_tsv_path=events_path,
                channels_tsv_path=channels_path if channels_path.exists() else None,
            )
        )
    return subjects


def reorder_channels(
    data: np.ndarray,
    actual_channels: Sequence[str],
    expected_channels: Sequence[str] = ALL_CHANNELS,
) -> np.ndarray:
    """Reorder a ``(n_samples, n_channels)`` array to match ``expected_channels`` exactly."""
    actual_index = {name.strip(): idx for idx, name in enumerate(actual_channels)}
    missing = [ch for ch in expected_channels if ch not in actual_index]
    if missing:
        raise ValueError(
            f"Recording is missing required channels: {missing}. "
            f"Found: {list(actual_channels)}"
        )
    order = [actual_index[ch] for ch in expected_channels]
    return np.ascontiguousarray(data[:, order])


def _load_eeglab_uv(
    set_path: Path,
    expected_channels: Sequence[str] = ALL_CHANNELS,
) -> tuple[np.ndarray, float]:
    """Load an EEGLAB ``.set`` recording and return ``(data_uv, sample_rate_hz)``."""
    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "Reading EEGLAB .set files requires the 'data' extra: pip install -e '.[data]'"
        ) from exc

    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    # MNE stores EEG/EOG internally in Volts (V); convert explicitly to microvolts (uV).
    data_v = raw.get_data()  # (n_channels, n_samples)
    data_uv = (data_v.T * 1e6).astype(np.float64, copy=False)
    data_uv = reorder_channels(data_uv, raw.ch_names, expected_channels=expected_channels)
    return data_uv, sfreq


class BidsStreamReader:
    """Streams an OpenNeuro ds007056 ``.set`` recording as fixed-size microvolt chunks."""

    def __init__(
        self,
        set_path: str | Path,
        events_tsv_path: str | Path,
        expected_channels: Sequence[str] = ALL_CHANNELS,
        expected_sample_rate_hz: float | None = SAMPLE_RATE_HZ,
    ) -> None:
        self.set_path = Path(set_path)
        self.events_tsv_path = Path(events_tsv_path)
        self.expected_channels = tuple(expected_channels)

        self.data_uv, self.sample_rate_hz = _load_eeglab_uv(
            self.set_path, expected_channels=self.expected_channels
        )
        if expected_sample_rate_hz is not None and not np.isclose(
            self.sample_rate_hz, expected_sample_rate_hz
        ):
            raise ValueError(
                f"Expected sample rate {expected_sample_rate_hz} Hz in {self.set_path}, "
                f"got {self.sample_rate_hz} Hz."
            )

        self.events, self.event_stats = parse_events_tsv(
            self.events_tsv_path, sample_rate_hz=self.sample_rate_hz
        )
        # Drop any event whose sample index lies past the end of the loaded recording.
        n_samples = self.data_uv.shape[0]
        valid_events = [e for e in self.events if 0 <= e.sample_idx < n_samples]
        if len(valid_events) != len(self.events):
            logger.warning(
                "Dropped %d out-of-range events in %s (n_samples=%d).",
                len(self.events) - len(valid_events),
                self.events_tsv_path,
                n_samples,
            )
        self.events = valid_events

    @property
    def n_samples(self) -> int:
        return int(self.data_uv.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.data_uv.shape[1])

    def iter_chunks(self, chunk_size: int = 25) -> Iterator[StreamChunk]:
        """Yield contiguous ``StreamChunk`` packets of at most ``chunk_size`` samples."""
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        ev_ptr = 0
        n_events = len(self.events)
        for start in range(0, self.n_samples, chunk_size):
            end = min(start + chunk_size, self.n_samples)
            chunk_events: list[StreamEvent] = []
            while ev_ptr < n_events and self.events[ev_ptr].sample_idx < end:
                chunk_events.append(self.events[ev_ptr])
                ev_ptr += 1
            yield StreamChunk(
                data_uv=np.ascontiguousarray(self.data_uv[start:end]),
                start_sample_idx=start,
                events=tuple(chunk_events),
            )


def iter_bids_chunks(
    set_path: Path,
    events_tsv_path: Path,
    chunk_size: int = 25,
) -> Iterator[StreamChunk]:
    """Yield fixed-size microvolt chunks from an OpenNeuro ds007056 EEGLAB ``.set`` recording."""
    reader = BidsStreamReader(set_path=set_path, events_tsv_path=events_tsv_path)
    yield from reader.iter_chunks(chunk_size=chunk_size)


def make_synthetic_p300_recording(
    n_trials: int = 60,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    target_prob: float = 0.2,
    subject_id: int = 0,
    seed: int = 42,
    include_artifacts: bool = True,
) -> tuple[np.ndarray, list[StreamEvent]]:
    """Generate a synthetic 32-ch Visual Oddball recording with spatial P300 topography.

    Used strictly for CI tests, local smoke tests, and demo fallback when ``ds007056``
    is not downloaded locally. Models parietal-maximal P300 (~350 ms) on ``Pz``/``CPz``/``Cz``
    plus frontal ``Fz``, occipital alpha, 60 Hz line noise, DC offsets, and optional blinks.
    """
    rng = np.random.default_rng(seed + subject_id * 1009)
    n_channels = len(ALL_CHANNELS)
    isi_samples = rng.integers(
        int(1.2 * sample_rate_hz), int(1.6 * sample_rate_hz), size=n_trials
    )
    lead_in = int(1.0 * sample_rate_hz)
    tail = int(1.2 * sample_rate_hz)

    events: list[StreamEvent] = []
    cursor = lead_in
    n_targets = max(1, int(round(n_trials * target_prob)))
    labels = np.zeros(n_trials, dtype=int)
    labels[:n_targets] = 1
    rng.shuffle(labels)

    for i in range(n_trials):
        label = int(labels[i])
        code = "11" if label == 1 else "12"
        events.append(StreamEvent(sample_idx=int(cursor), event_code=code, label=label))
        cursor += int(isi_samples[i])

    n_samples = cursor + tail
    t = np.arange(n_samples, dtype=np.float64) / sample_rate_hz

    # Background EEG: 1/f-ish slow drift + occipital-weighted alpha + 60 Hz line + DC offsets.
    alpha_amp = rng.uniform(4.0, 9.0, size=(1, n_channels))
    alpha = alpha_amp * np.sin(2.0 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi))[:, None]
    theta = 4.0 * np.sin(2.0 * np.pi * 5.5 * t + rng.uniform(0, 2 * np.pi))[:, None]
    line_noise = 8.0 * np.sin(2.0 * np.pi * 60.0 * t)[:, None]
    dc_offsets = rng.uniform(-40.0, 40.0, size=(1, n_channels))
    noise = rng.normal(0.0, 6.0, size=(n_samples, n_channels))
    data_uv = dc_offsets + alpha + theta + line_noise + noise

    # Spatial P300 topography (strongest at Pz/CPz/P3/P4, weaker at Cz, minimal at Fz/FP1).
    p300_weights = np.zeros(n_channels, dtype=np.float64)
    topo = {
        "Pz": 1.0,
        "CPz": 0.9,
        "P3": 0.75,
        "P4": 0.75,
        "Cz": 0.65,
        "PO3": 0.6,
        "PO4": 0.6,
        "Oz": 0.4,
        "C3": 0.4,
        "C4": 0.4,
        "Fz": 0.2,
    }
    for ch_idx, ch_name in enumerate(EEG_CHANNELS):
        p300_weights[ch_idx] = topo.get(ch_name, 0.05)

    # Subject-level variability in latency and amplitude.
    p3_latency_sec = rng.uniform(0.32, 0.39)
    p3_width_sec = rng.uniform(0.06, 0.085)
    p3_amp_uv = rng.uniform(7.5, 11.5)
    n1_amp_uv = rng.uniform(2.5, 4.5)

    resp_len = int(0.8 * sample_rate_hz)
    t_resp = np.arange(resp_len, dtype=np.float64) / sample_rate_hz
    n1_wave = -n1_amp_uv * np.exp(-0.5 * ((t_resp - 0.11) / 0.022) ** 2)
    p2_wave = 3.0 * np.exp(-0.5 * ((t_resp - 0.20) / 0.03) ** 2)
    p3_wave = p3_amp_uv * np.exp(-0.5 * ((t_resp - p3_latency_sec) / p3_width_sec) ** 2)
    n1_weights = np.array(
        [0.8 if ch in ("Oz", "O1", "O2", "PO7", "PO8", "P7", "P8") else 0.15 for ch in EEG_CHANNELS]
        + [0.0, 0.0, 0.0],
        dtype=np.float64,
    )

    for ev in events:
        end = min(ev.sample_idx + resp_len, n_samples)
        seg_len = end - ev.sample_idx
        data_uv[ev.sample_idx : end] += (n1_wave[:seg_len] + p2_wave[:seg_len])[:, None] * n1_weights
        if ev.label == 1:
            trial_jitter = rng.uniform(0.8, 1.2)
            data_uv[ev.sample_idx : end] += (
                trial_jitter * p3_wave[:seg_len, None] * p300_weights[None, :]
            )

    # Inject occasional ocular blink artifacts primarily in EOG + frontal channels.
    if include_artifacts and n_trials >= 20:
        blink_indices = rng.choice(n_trials, size=max(1, n_trials // 20), replace=False)
        blink_len = int(0.18 * sample_rate_hz)
        t_blink = np.arange(blink_len, dtype=np.float64) / sample_rate_hz
        blink_wave = 280.0 * np.sin(np.pi * t_blink / t_blink[-1]) ** 2
        for trial_i in blink_indices:
            start = events[int(trial_i)].sample_idx + int(0.15 * sample_rate_hz)
            end = min(start + blink_len, n_samples)
            seg = blink_wave[: end - start]
            # Strongest in VEOG L (last channel) and frontal EEG.
            data_uv[start:end, -1] += seg
            data_uv[start:end, 0] += 0.45 * seg  # FP1
            data_uv[start:end, 16] += 0.45 * seg  # FP2

    return data_uv, events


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


def iter_synthetic_p300_chunks(
    n_trials: int = 60,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    chunk_size: int = 25,
    subject_id: int = 0,
    seed: int = 42,
    include_artifacts: bool = True,
) -> Iterator[StreamChunk]:
    """Yield ``StreamChunk`` packets from ``make_synthetic_p300_recording``."""
    data_uv, events = make_synthetic_p300_recording(
        n_trials=n_trials,
        sample_rate_hz=sample_rate_hz,
        subject_id=subject_id,
        seed=seed,
        include_artifacts=include_artifacts,
    )
    ev_ptr = 0
    n_events = len(events)
    n_samples = data_uv.shape[0]
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        chunk_events: list[StreamEvent] = []
        while ev_ptr < n_events and events[ev_ptr].sample_idx < end:
            chunk_events.append(events[ev_ptr])
            ev_ptr += 1
        yield StreamChunk(
            data_uv=np.ascontiguousarray(data_uv[start:end]),
            start_sample_idx=start,
            events=tuple(chunk_events),
        )
