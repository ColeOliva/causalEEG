"""Unit and parity tests for EpochRingBuffer (strict causality & offline parity)."""

from __future__ import annotations

import numpy as np
import pytest

from causal_eeg import ALL_CHANNELS, CausalPreprocessor, FilterConfig
from causal_eeg.epoch_buffer import EpochRingBuffer, StreamEvent, slice_epochs_offline
from causal_eeg.replay import make_synthetic_p300_recording


@pytest.mark.parametrize("chunk_size", [1, 7, 13, 25, 64, 250, 2000])
def test_streaming_epoch_parity_with_offline_causal(chunk_size: int) -> None:
    """Streaming filter + ring buffer epochs must match offline causal slicing."""
    raw, events = make_synthetic_p300_recording(n_trials=12, seed=101, include_artifacts=True)
    cfg = FilterConfig(sample_rate_hz=500.0, apply_car=True, artifact_threshold_uv=150.0)

    offline_res = CausalPreprocessor(cfg).process_chunk(raw)
    offline_epochs = slice_epochs_offline(
        offline_res.data,
        offline_res.artifact_mask,
        events,
        sample_rate_hz=500.0,
        tmin_sec=-0.2,
        tmax_sec=0.8,
        baseline_sec=(-0.2, 0.0),
        target_sample_rate_hz=250.0,
    )

    proc = CausalPreprocessor(cfg)
    ring = EpochRingBuffer(
        n_channels=len(ALL_CHANNELS),
        sample_rate_hz=500.0,
        tmin_sec=-0.2,
        tmax_sec=0.8,
        baseline_sec=(-0.2, 0.0),
        target_sample_rate_hz=250.0,
    )

    ev_ptr = 0
    streamed_epochs = []
    for start in range(0, len(raw), chunk_size):
        end = min(start + chunk_size, len(raw))
        chunk_events = []
        while ev_ptr < len(events) and events[ev_ptr].sample_idx < end:
            chunk_events.append(events[ev_ptr])
            ev_ptr += 1
        res = proc.process_chunk(raw[start:end])
        streamed_epochs.extend(ring.push_chunk(res.data, res.artifact_mask, start, chunk_events))

    assert len(streamed_epochs) == len(offline_epochs) == 12
    assert ring.n_pending == 0
    assert ring.n_emitted == 12
    for s_ep, o_ep in zip(streamed_epochs, offline_epochs, strict=True):
        assert s_ep.event == o_ep.event
        assert s_ep.has_artifact == o_ep.has_artifact
        assert s_ep.data_uv.shape == (250, len(ALL_CHANNELS))
        np.testing.assert_allclose(s_ep.data_uv, o_ep.data_uv, rtol=0.0, atol=1e-10)


def test_epoch_not_emitted_before_tmax_arrives() -> None:
    """Epoch must remain pending until event.sample_idx + post_samples has arrived."""
    ring = EpochRingBuffer(n_channels=4, sample_rate_hz=500.0, tmin_sec=-0.2, tmax_sec=0.8)
    data = np.zeros((499, 4), dtype=np.float64)
    mask = np.zeros(499, dtype=bool)
    event = StreamEvent(sample_idx=100, event_code="11", label=1)

    # Samples [0, 499) end at 499 < 100 + 400 = 500 -> must NOT emit yet.
    emitted = ring.push_chunk(data, mask, start_sample_idx=0, events=[event])
    assert emitted == []
    assert ring.n_pending == 1

    # Push the single final sample (index 499, end = 500) -> emits immediately.
    emitted = ring.push_chunk(np.zeros((1, 4)), np.zeros(1, dtype=bool), start_sample_idx=499)
    assert len(emitted) == 1
    assert emitted[0].event == event
    assert ring.n_pending == 0


def test_baseline_never_uses_post_stimulus_samples() -> None:
    """Mutating post-stimulus samples must not alter baseline subtraction or pre-stim values."""
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 10.0, size=(600, 3))
    mutated = base.copy()
    mutated[100:, :] += 999.0  # mutate t >= 0.0 s drastically

    event = StreamEvent(sample_idx=100, event_code="11", label=1)
    mask = np.zeros(600, dtype=bool)

    ep_base = EpochRingBuffer(n_channels=3, sample_rate_hz=500.0).push_chunk(
        base, mask, start_sample_idx=0, events=[event]
    )[0]
    ep_mut = EpochRingBuffer(n_channels=3, sample_rate_hz=500.0).push_chunk(
        mutated, mask, start_sample_idx=0, events=[event]
    )[0]

    # Pre-stimulus samples [0:100] must be bit-for-bit identical and zero-mean.
    np.testing.assert_allclose(ep_base.data_uv[:100].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_array_equal(ep_base.data_uv[:100], ep_mut.data_uv[:100])
    # Post-stimulus difference must equal exactly the +999 uV perturbation.
    np.testing.assert_allclose(ep_mut.data_uv[100:] - ep_base.data_uv[100:], 999.0, atol=1e-12)


def test_artifact_flag_preserved_across_decimation() -> None:
    """A single native-rate artifact sample on an odd index must still flag the decimated epoch."""
    ring = EpochRingBuffer(
        n_channels=2,
        sample_rate_hz=500.0,
        tmin_sec=-0.2,
        tmax_sec=0.8,
        target_sample_rate_hz=250.0,
    )
    data = np.zeros((600, 2), dtype=np.float64)
    mask = np.zeros(600, dtype=bool)
    mask[101] = True  # odd index dropped by [::2] decimation!
    event = StreamEvent(sample_idx=100, event_code="12", label=0)

    ep = ring.push_chunk(data, mask, start_sample_idx=0, events=[event])[0]
    assert ep.data_uv.shape == (250, 2)
    assert ep.has_artifact is True


def test_incomplete_prestimulus_event_is_dropped_and_counted() -> None:
    ring = EpochRingBuffer(n_channels=2, sample_rate_hz=500.0, tmin_sec=-0.2, tmax_sec=0.8)
    early_event = StreamEvent(sample_idx=50, event_code="11", label=1)  # needs sample -50!
    valid_event = StreamEvent(sample_idx=150, event_code="12", label=0)

    emitted = ring.push_chunk(
        np.zeros((600, 2)),
        np.zeros(600, dtype=bool),
        start_sample_idx=0,
        events=[early_event, valid_event],
    )
    assert len(emitted) == 1
    assert emitted[0].event == valid_event
    assert ring.n_dropped_incomplete == 1
    assert ring.n_emitted == 1


def test_non_contiguous_chunk_raises() -> None:
    ring = EpochRingBuffer(n_channels=2)
    ring.push_chunk(np.zeros((10, 2)), np.zeros(10, dtype=bool), start_sample_idx=0)
    with pytest.raises(ValueError, match="Non-contiguous chunk"):
        ring.push_chunk(np.zeros((10, 2)), np.zeros(10, dtype=bool), start_sample_idx=12)
