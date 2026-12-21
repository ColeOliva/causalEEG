"""Unit tests for BIDS event parsing, channel reordering, and synthetic stream generators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from causal_eeg.constants import ALL_CHANNELS
from causal_eeg.replay import (
    iter_synthetic_p300_chunks,
    make_synthetic_p300_recording,
    parse_events_tsv,
    reorder_channels,
)


def test_parse_events_tsv_filters_non_stimulus_codes(tmp_path: Path) -> None:
    tsv = tmp_path / "sub-0001_task-VisualOddball_events.tsv"
    tsv.write_text(
        "\n".join(
            [
                "onset\tduration\tvalue\tsample",
                "0.000\t0.0\tboundary\t0",
                "1.000\t0.0\t12\t500",
                "1.500\t0.0\t201\t750",
                "2.400\t0.0\t33\t1200",
                "2.900\t0.0\t202\t1450",
                "3.000\t0.0\t1\t1500",
                "3.500\t0.0\t221\t1750",
                "4.200\t0.0\t999\t2100",
                "5.000\t0.0\t55\t2500",
            ]
        ),
        encoding="utf-8",
    )

    events, stats = parse_events_tsv(tsv, sample_rate_hz=500.0)
    assert [(e.sample_idx, e.event_code, e.label) for e in events] == [
        (500, "12", 0),
        (1200, "33", 1),
        (2500, "55", 1),
    ]
    assert stats == {"total_rows": 9, "kept": 3, "ignored_known": 5, "unknown": 1}


def test_reorder_channels_permutes_and_validates() -> None:
    data = np.arange(5 * len(ALL_CHANNELS), dtype=np.float64).reshape(5, len(ALL_CHANNELS))
    permuted_names = list(reversed(ALL_CHANNELS))
    permuted_data = data[:, ::-1]

    restored = reorder_channels(permuted_data, permuted_names, expected_channels=ALL_CHANNELS)
    np.testing.assert_array_equal(restored, data)

    with pytest.raises(ValueError, match="missing required channels"):
        reorder_channels(permuted_data[:, :-1], permuted_names[:-1], expected_channels=ALL_CHANNELS)


def test_synthetic_p300_chunks_roundtrip() -> None:
    full_data, full_events = make_synthetic_p300_recording(n_trials=20, seed=5)
    chunks = list(iter_synthetic_p300_chunks(n_trials=20, seed=5, chunk_size=37))

    reassembled = np.vstack([c.data_uv for c in chunks])
    events = [ev for c in chunks for ev in c.events]

    np.testing.assert_array_equal(reassembled, full_data)
    assert events == full_events
    assert any(ev.label == 1 for ev in events)
    assert any(ev.label == 0 for ev in events)
