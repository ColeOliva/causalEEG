"""Contract tests for strictly causal DSP and ds007056 hygiene invariants."""

from __future__ import annotations

import numpy as np
import pytest

from causal_eeg import (
    ALL_CHANNELS,
    EEG_CHANNELS,
    EOG_CHANNELS,
    EVENT_CODE_TO_LABEL,
    FORBIDDEN_FEATURE_COLUMNS,
    FREQUENT_NONTARGET_CODES,
    RARE_TARGET_CODES,
    CausalPreprocessor,
    FilterConfig,
)
from causal_eeg.constants import EEG_INDICES, EOG_INDICES
from causal_eeg.replay import iter_synthetic_chunks


def _collect_full_stream(n_samples: int = 1000, seed: int = 7) -> np.ndarray:
    return np.vstack([chunk.data_uv for chunk in iter_synthetic_chunks(n_samples=n_samples, chunk_size=n_samples, seed=seed)])


@pytest.mark.parametrize("chunk_size", [1, 7, 13, 25, 64, 250])
def test_causal_chunk_size_invariance(chunk_size: int) -> None:
    """Streaming chunk-by-chunk must match single-pass causal filtering to machine precision."""
    raw = _collect_full_stream(n_samples=600)
    cfg = FilterConfig(sample_rate_hz=500.0, apply_car=True)

    single_pass = CausalPreprocessor(cfg).process_chunk(raw)

    streamed_proc = CausalPreprocessor(cfg)
    chunks = [raw[i : i + chunk_size] for i in range(0, len(raw), chunk_size)]
    outputs = [streamed_proc.process_chunk(c) for c in chunks]
    streamed_data = np.vstack([o.data for o in outputs])
    streamed_mask = np.concatenate([o.artifact_mask for o in outputs])

    np.testing.assert_allclose(streamed_data, single_pass.data, rtol=0.0, atol=1e-10)
    np.testing.assert_array_equal(streamed_mask, single_pass.artifact_mask)


def test_reset_restores_exact_determinism() -> None:
    raw = _collect_full_stream(n_samples=400, seed=19)
    proc = CausalPreprocessor()
    first = proc.process_chunk(raw)
    proc.reset()
    second = proc.process_chunk(raw)
    np.testing.assert_array_equal(first.data, second.data)
    np.testing.assert_array_equal(first.artifact_mask, second.artifact_mask)


def test_car_zeroes_eeg_mean_and_excludes_eog() -> None:
    raw = _collect_full_stream(n_samples=300, seed=3)
    cfg = FilterConfig(apply_car=True, car_channel_indices=EEG_INDICES)
    cfg_no_car = FilterConfig(apply_car=False)

    with_car = CausalPreprocessor(cfg).process_chunk(raw).data
    without_car = CausalPreprocessor(cfg_no_car).process_chunk(raw).data

    eeg_mean = with_car[:, list(EEG_INDICES)].mean(axis=1)
    np.testing.assert_allclose(eeg_mean, 0.0, atol=1e-10)
    np.testing.assert_allclose(
        with_car[:, list(EOG_INDICES)],
        without_car[:, list(EOG_INDICES)],
        atol=1e-12,
    )


def test_artifact_gate_flags_spike() -> None:
    raw = np.zeros((250, len(ALL_CHANNELS)), dtype=np.float64)
    # Use a sustained 500 uV pulse so energy stays inside the 0.5-40 Hz passband.
    raw[100:125, 0] = 500.0
    res = CausalPreprocessor(FilterConfig(artifact_threshold_uv=150.0, apply_car=False)).process_chunk(raw)
    assert not res.artifact_mask[:100].any()
    assert res.artifact_mask[100:].any()


def test_dataset_constants_hygiene() -> None:
    assert len(EEG_CHANNELS) == 29
    assert len(EOG_CHANNELS) == 3
    assert len(ALL_CHANNELS) == 32
    assert RARE_TARGET_CODES.isdisjoint(FREQUENT_NONTARGET_CODES)
    assert set(EVENT_CODE_TO_LABEL.values()) == {0, 1}
    assert {"trial_index", "onset_sec", "duration_sec", "sample", "isi_sec"}.issubset(
        FORBIDDEN_FEATURE_COLUMNS
    )
