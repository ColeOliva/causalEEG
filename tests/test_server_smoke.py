"""Smoke test for StreamSession DSP + epoch + ERP accumulator logic (no FastAPI required)."""

from __future__ import annotations

from causal_eeg.config import load_config
from causal_eeg.replay import iter_synthetic_p300_chunks
from causal_eeg.server import StreamSession


def test_stream_session_emits_chunks_and_epochs() -> None:
    cfg = load_config("configs/default.yaml")
    session = StreamSession(cfg)
    chunks = list(iter_synthetic_p300_chunks(n_trials=12, chunk_size=25, seed=11))

    chunk_msgs = []
    epoch_msgs = []
    for chunk in chunks:
        for msg in session.step_chunk(chunk):
            if msg["type"] == "chunk":
                chunk_msgs.append(msg)
            elif msg["type"] == "epoch":
                epoch_msgs.append(msg)

    assert len(chunk_msgs) == len(chunks)
    assert len(epoch_msgs) == 12
    assert all(0.0 <= m["prob_rare_target"] <= 1.0 for m in epoch_msgs)
    erp = epoch_msgs[-1]["erp"]
    assert erp["n_target"] + erp["n_nontarget"] > 0
    assert set(erp["channels"]) == {"Pz", "Cz", "Fz"}
    telemetry = chunk_msgs[-1]["telemetry"]
    assert telemetry["emitted_epochs"] == 12
    assert telemetry["filter_ms"]["p95"] >= 0.0


def test_fastapi_app_registers_routes() -> None:
    import pytest

    pytest.importorskip("fastapi")
    from causal_eeg.server import create_app

    app = create_app()
    paths = {route.path for route in app.routes}
    assert "/api/health" in paths
    assert "/api/benchmarks" in paths
    assert "/ws/stream" in paths

