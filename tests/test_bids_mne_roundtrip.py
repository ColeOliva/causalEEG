"""MNE-backed BidsStreamReader verification (V -> uV conversion & channel reordering)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from causal_eeg.constants import ALL_CHANNELS, SAMPLE_RATE_HZ
from causal_eeg.replay import BidsStreamReader


def test_bids_stream_reader_converts_volts_to_uv_and_reorders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mne = pytest.importorskip("mne")

    n_samples = 1000
    n_channels = len(ALL_CHANNELS)
    rng = np.random.default_rng(17)
    data_uv_expected = rng.normal(0.0, 25.0, size=(n_samples, n_channels))
    # MNE stores EEG/EOG internally in Volts (V).
    reversed_names = list(reversed(ALL_CHANNELS))
    data_v_reversed = (data_uv_expected[:, ::-1].T) * 1e-6

    ch_types = ["eog" if "EOG" in ch else "eeg" for ch in reversed_names]
    info = mne.create_info(ch_names=reversed_names, sfreq=SAMPLE_RATE_HZ, ch_types=ch_types)
    raw = mne.io.RawArray(data_v_reversed, info, verbose="ERROR")

    set_path = tmp_path / "sub-0001_task-VisualOddball_eeg.set"
    set_path.write_bytes(b"placeholder")
    events_path = tmp_path / "sub-0001_task-VisualOddball_events.tsv"
    events_path.write_text(
        "onset\tduration\tvalue\tsample\n"
        "0.500\t0.0\t11\t250\n"
        "1.000\t0.0\t201\t500\n"
        "1.200\t0.0\t12\t600\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(mne.io, "read_raw_eeglab", lambda *args, **kwargs: raw)

    reader = BidsStreamReader(set_path=set_path, events_tsv_path=events_path)
    chunks = list(reader.iter_chunks(chunk_size=128))
    reassembled = np.vstack([c.data_uv for c in chunks])
    events = [ev for c in chunks for ev in c.events]

    assert reader.n_samples == n_samples
    assert reader.n_channels == n_channels
    np.testing.assert_allclose(reassembled, data_uv_expected, rtol=1e-12, atol=1e-10)
    assert [(e.sample_idx, e.event_code, e.label) for e in events] == [
        (250, "11", 1),
        (600, "12", 0),
    ]
