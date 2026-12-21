"""FastAPI WebSocket streaming server for live CausalEEG replay & telemetry.

Streams OpenNeuro ds007056 ``.set`` recordings (if available locally under
``data/raw/ds007056`` or via ``CAUSAL_EEG_SET_PATH``) or falls back cleanly to
the deterministic synthetic Visual Oddball P300 stream for zero-setup demos.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .causal_filter import CausalPreprocessor, FilterConfig
from .config import PipelineConfig, load_config
from .constants import ALL_CHANNELS, EEG_INDICES
from .eegnet import epochs_to_eegnet_tensor, sigmoid
from .epoch_buffer import Epoch, EpochRingBuffer
from .features import FeatureConfig, SpatialERPFeatureExtractor
from .replay import (
    BidsStreamReader,
    StreamChunk,
    discover_bids_subjects,
    iter_synthetic_p300_chunks,
)

logger = logging.getLogger(__name__)

TRACE_CHANNELS: tuple[str, ...] = ("Pz", "CPz", "Cz", "Fz", "Oz", "VEOG L")
TRACE_INDICES: tuple[int, ...] = tuple(ALL_CHANNELS.index(ch) for ch in TRACE_CHANNELS)
ERP_CHANNELS: tuple[str, ...] = ("Pz", "Cz", "Fz")
ERP_INDICES: tuple[int, ...] = tuple(ALL_CHANNELS.index(ch) for ch in ERP_CHANNELS)


class RollingLatencyTracker:
    """Fixed-window percentile tracker for per-stage pipeline timing."""

    def __init__(self, maxlen: int = 512) -> None:
        self._filter_ms: deque[float] = deque(maxlen=maxlen)
        self._epoch_ms: deque[float] = deque(maxlen=maxlen)
        self._infer_ms: deque[float] = deque(maxlen=maxlen)
        self.dropped_frames: int = 0

    def record(self, filter_ms: float, epoch_ms: float, infer_ms: float | None = None) -> None:
        self._filter_ms.append(filter_ms)
        self._epoch_ms.append(epoch_ms)
        if infer_ms is not None:
            self._infer_ms.append(infer_ms)

    @staticmethod
    def _stats(buf: deque[float]) -> dict[str, float]:
        if not buf:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        arr = np.asarray(buf, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "filter_ms": self._stats(self._filter_ms),
            "epoch_ms": self._stats(self._epoch_ms),
            "infer_ms": self._stats(self._infer_ms),
            "dropped_frames": self.dropped_frames,
        }


@dataclass
class RunningERPAccumulator:
    """Incremental grand-average ERP waveform tracker for Pz, Cz, and Fz."""

    n_samples: int
    n_channels: int = len(ERP_CHANNELS)
    n_target: int = 0
    n_nontarget: int = 0
    target_sum: np.ndarray = field(init=False)
    nontarget_sum: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.target_sum = np.zeros((self.n_samples, self.n_channels), dtype=np.float64)
        self.nontarget_sum = np.zeros((self.n_samples, self.n_channels), dtype=np.float64)

    def update(self, epoch: Epoch) -> None:
        if epoch.has_artifact:
            return
        erp_slice = epoch.data_uv[:, list(ERP_INDICES)]
        if epoch.event.label == 1:
            self.target_sum += erp_slice
            self.n_target += 1
        else:
            self.nontarget_sum += erp_slice
            self.n_nontarget += 1

    def snapshot(self) -> dict[str, Any]:
        t_avg = (self.target_sum / self.n_target) if self.n_target > 0 else self.target_sum
        nt_avg = (self.nontarget_sum / self.n_nontarget) if self.n_nontarget > 0 else self.nontarget_sum
        return {
            "channels": list(ERP_CHANNELS),
            "n_target": self.n_target,
            "n_nontarget": self.n_nontarget,
            "target": {ch: np.round(t_avg[:, i], 3).tolist() for i, ch in enumerate(ERP_CHANNELS)},
            "nontarget": {ch: np.round(nt_avg[:, i], 3).tolist() for i, ch in enumerate(ERP_CHANNELS)},
        }


class LiveDecoder:
    """Loads ONNX EEGNet, ERP+Welch LR artifact, or falls back to a clearly-labeled demo scorer."""

    def __init__(self, artifacts_dir: Path, cfg: PipelineConfig) -> None:
        self.decoder_name = "p300_spatial_heuristic_demo"
        self._ort_session = None
        self._norm_mean: np.ndarray | None = None
        self._norm_std: np.ndarray | None = None
        self._lr_model = None
        self._extractor = SpatialERPFeatureExtractor(
            FeatureConfig(
                sample_rate_hz=cfg.target_sample_rate_hz,
                tmin_sec=cfg.epoch.tmin_sec,
                roi_channels=cfg.roi_channels,
                channel_names=ALL_CHANNELS,
            )
        )
        self._pz_idx = ALL_CHANNELS.index("Pz")
        self._fz_idx = ALL_CHANNELS.index("Fz")
        self._p3_slice = slice(
            round((0.25 - cfg.epoch.tmin_sec) * cfg.target_sample_rate_hz),
            round((0.50 - cfg.epoch.tmin_sec) * cfg.target_sample_rate_hz),
        )

        onnx_path = artifacts_dir / "eegnet.onnx"
        meta_path = artifacts_dir / "eegnet_meta.json"
        if onnx_path.exists():
            try:
                import onnxruntime as ort

                self._ort_session = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"]
                )
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    self._norm_mean = np.asarray(meta["norm_mean"], dtype=np.float32).reshape(1, 1, -1)
                    self._norm_std = np.maximum(
                        np.asarray(meta["norm_std"], dtype=np.float32).reshape(1, 1, -1), 1e-6
                    )
                self.decoder_name = "onnx_eegnet"
                logger.info("Loaded ONNX EEGNet decoder from %s", onnx_path)
                return
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Failed to load ONNX decoder (%s); trying LR fallback.", exc)

        lr_path = artifacts_dir / "erp_welch_lr.joblib"
        if lr_path.exists():
            try:
                import joblib

                bundle = joblib.load(lr_path)
                self._lr_model = bundle["model"]
                self.decoder_name = "erp_welch_lr"
                logger.info("Loaded ERP+Welch LR decoder from %s", lr_path)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Failed to load LR decoder (%s); using demo scorer.", exc)

    def predict_prob(self, epoch: Epoch) -> float:
        if self._ort_session is not None:
            eeg = epoch.data_uv[None, :, list(EEG_INDICES)].astype(np.float32)
            if self._norm_mean is not None and self._norm_std is not None:
                eeg = (eeg - self._norm_mean) / self._norm_std
            tensor = epochs_to_eegnet_tensor(eeg)
            logit = self._ort_session.run(["logit"], {"eeg_epoch": tensor})[0]
            return float(sigmoid(logit)[0])

        if self._lr_model is not None:
            feat = self._extractor.transform_epoch(epoch.data_uv)[None, :]
            return float(self._lr_model.predict_proba(feat)[0, 1])

        # Demo-only fallback when no trained model artifact is present:
        # parietal-minus-frontal P300 amplitude mapped smoothly through a sigmoid.
        pz_p3 = float(epoch.data_uv[self._p3_slice, self._pz_idx].mean())
        fz_p3 = float(epoch.data_uv[self._p3_slice, self._fz_idx].mean())
        score = (pz_p3 - 0.5 * fz_p3 - 2.5) / 2.2
        return float(sigmoid(np.array([score]))[0])


class StreamSession:
    """Self-contained stateful streaming session for one WebSocket connection or unit test."""

    def __init__(self, cfg: PipelineConfig, artifacts_dir: Path | None = None) -> None:
        self.cfg = cfg
        self.artifacts_dir = artifacts_dir or Path("artifacts")
        self.decoder = LiveDecoder(self.artifacts_dir, cfg)
        self.preprocessor = CausalPreprocessor(
            FilterConfig(
                sample_rate_hz=cfg.sample_rate_hz,
                bandpass_low_hz=cfg.filter.bandpass_low_hz,
                bandpass_high_hz=cfg.filter.bandpass_high_hz,
                bandpass_order=cfg.filter.bandpass_order,
                notch_freq_hz=cfg.filter.notch_freq_hz,
                notch_q=cfg.filter.notch_q,
                apply_car=cfg.filter.apply_car,
                car_channel_indices=EEG_INDICES,
                artifact_threshold_uv=cfg.filter.artifact_threshold_uv,
            )
        )
        self.ring = EpochRingBuffer(
            n_channels=len(ALL_CHANNELS),
            sample_rate_hz=cfg.sample_rate_hz,
            tmin_sec=cfg.epoch.tmin_sec,
            tmax_sec=cfg.epoch.tmax_sec,
            baseline_sec=cfg.epoch.baseline_sec,
            target_sample_rate_hz=cfg.target_sample_rate_hz,
        )
        self.latency = RollingLatencyTracker()
        self.erp = RunningERPAccumulator(n_samples=self.ring.n_output_samples)
        self.times_ms = np.round(
            (np.arange(self.ring.n_output_samples) / cfg.target_sample_rate_hz + cfg.epoch.tmin_sec)
            * 1000.0,
            1,
        ).tolist()
        self.data_source_name = "synthetic_demo"
        self.chunk_source: list[StreamChunk] = []

    def reset(self) -> None:
        self.preprocessor.reset()
        self.ring.reset()
        self.latency = RollingLatencyTracker()
        self.erp = RunningERPAccumulator(n_samples=self.ring.n_output_samples)

    def load_stream_chunks(self) -> tuple[str, list[StreamChunk]]:
        env_set = os.environ.get("CAUSAL_EEG_SET_PATH")
        env_events = os.environ.get("CAUSAL_EEG_EVENTS_PATH")
        if env_set and env_events and Path(env_set).exists() and Path(env_events).exists():
            reader = BidsStreamReader(env_set, env_events, expected_sample_rate_hz=self.cfg.sample_rate_hz)
            self.data_source_name = f"openneuro_ds007056:{Path(env_set).name}"
            return self.data_source_name, list(reader.iter_chunks(self.cfg.chunk_size_samples))

        if self.cfg.bids_root.exists():
            try:
                subjects = discover_bids_subjects(self.cfg.bids_root)
                if subjects:
                    sub = subjects[0]
                    reader = BidsStreamReader(
                        sub.set_path, sub.events_tsv_path, expected_sample_rate_hz=self.cfg.sample_rate_hz
                    )
                    self.data_source_name = f"openneuro_ds007056:{sub.subject_id}"
                    return self.data_source_name, list(reader.iter_chunks(self.cfg.chunk_size_samples))
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.warning("Could not load BIDS stream from %s (%s); using synthetic demo.", self.cfg.bids_root, exc)

        self.data_source_name = "synthetic_demo"
        chunks = list(
            iter_synthetic_p300_chunks(
                n_trials=80,
                sample_rate_hz=self.cfg.sample_rate_hz,
                chunk_size=self.cfg.chunk_size_samples,
                seed=self.cfg.random_seed,
            )
        )
        return self.data_source_name, chunks

    def step_chunk(self, chunk: StreamChunk) -> list[dict[str, Any]]:
        """Process one chunk strictly causally and return serialized JSON payloads."""
        t0 = time.perf_counter()
        filtered = self.preprocessor.process_chunk(chunk.data_uv)
        t1 = time.perf_counter()
        epochs = self.ring.push_chunk(
            filtered.data,
            filtered.artifact_mask,
            chunk.start_sample_idx,
            list(chunk.events),
        )
        t2 = time.perf_counter()

        filter_ms = (t1 - t0) * 1000.0
        epoch_ms = (t2 - t1) * 1000.0

        epoch_messages: list[dict[str, Any]] = []
        last_infer_ms: float | None = None
        for ep in epochs:
            ti0 = time.perf_counter()
            prob = self.decoder.predict_prob(ep)
            ti1 = time.perf_counter()
            infer_ms = (ti1 - ti0) * 1000.0
            last_infer_ms = infer_ms
            self.erp.update(ep)
            epoch_messages.append(
                {
                    "type": "epoch",
                    "sample_idx": ep.event.sample_idx,
                    "event_code": ep.event.event_code,
                    "label": ep.event.label,
                    "prob_rare_target": round(prob, 4),
                    "has_artifact": ep.has_artifact,
                    "decoder": self.decoder.decoder_name,
                    "infer_ms": round(infer_ms, 4),
                    "times_ms": self.times_ms,
                    "erp": self.erp.snapshot(),
                }
            )

        self.latency.record(filter_ms, epoch_ms, last_infer_ms)

        # Downsample display traces 2x (500 -> 250 Hz) to keep WebSocket payload lightweight.
        display_data = filtered.data[::2, list(TRACE_INDICES)]
        chunk_msg: dict[str, Any] = {
            "type": "chunk",
            "start_sample_idx": chunk.start_sample_idx,
            "sample_rate_hz": self.cfg.sample_rate_hz / 2.0,
            "channels": list(TRACE_CHANNELS),
            "samples": np.round(display_data, 2).tolist(),
            "artifact_in_chunk": bool(filtered.artifact_mask.any()),
            "events": [
                {"sample_idx": ev.sample_idx, "event_code": ev.event_code, "label": ev.label}
                for ev in chunk.events
            ],
            "telemetry": {
                **self.latency.snapshot(),
                "emitted_epochs": self.ring.n_emitted,
                "artifacts_flagged": self.ring.n_artifacts,
                "decoder": self.decoder.decoder_name,
                "data_source": self.data_source_name,
            },
        }
        return [chunk_msg, *epoch_messages]


def create_app(
    config_path: str | Path = "configs/default.yaml",
    artifacts_dir: str | Path = "artifacts",
    benchmarks_path: str | Path = "benchmarks/results.json",
    static_dir: str | Path = "web/dist",
):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles

    cfg = load_config(config_path)
    art_dir = Path(artifacts_dir)
    bench_file = Path(benchmarks_path)
    web_dist = Path(static_dir)

    app = FastAPI(title="CausalEEG Streaming API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        decoder = LiveDecoder(art_dir, cfg)
        has_bids = cfg.bids_root.exists() and any(cfg.bids_root.glob("sub-*"))
        return {
            "status": "ok",
            "decoder": decoder.decoder_name,
            "data_source": "openneuro_ds007056" if has_bids else "synthetic_demo",
            "sample_rate_hz": cfg.sample_rate_hz,
            "target_sample_rate_hz": cfg.target_sample_rate_hz,
            "chunk_size_samples": cfg.chunk_size_samples,
        }

    @app.get("/api/benchmarks")
    def benchmarks() -> dict[str, Any]:
        if not bench_file.exists():
            return {"available": False, "data": None}
        return {
            "available": True,
            "data": json.loads(bench_file.read_text(encoding="utf-8")),
        }

    @app.websocket("/ws/stream")
    async def stream_ws(ws: WebSocket) -> None:
        await ws.accept()
        session = StreamSession(cfg, artifacts_dir=art_dir)
        source_name, chunks = session.load_stream_chunks()
        playing = True
        speed = 1.0  # 0.0 means max speed
        idx = 0

        await ws.send_json(
            {
                "type": "hello",
                "data_source": source_name,
                "decoder": session.decoder.decoder_name,
                "total_chunks": len(chunks),
                "sample_rate_hz": cfg.sample_rate_hz,
                "chunk_duration_ms": cfg.chunk_size_samples / cfg.sample_rate_hz * 1000.0,
                "channels": list(TRACE_CHANNELS),
            }
        )

        async def _recv_controls() -> None:
            nonlocal playing, speed, idx
            try:
                while True:
                    msg = await ws.receive_json()
                    action = msg.get("action")
                    if action == "play":
                        playing = True
                    elif action == "pause":
                        playing = False
                    elif action == "reset":
                        session.reset()
                        idx = 0
                        playing = True
                        await ws.send_json({"type": "reset_ack"})
                    if "speed" in msg:
                        speed = max(0.0, float(msg["speed"]))
            except (WebSocketDisconnect, RuntimeError):
                return

        ctrl_task = asyncio.create_task(_recv_controls())
        chunk_period_sec = cfg.chunk_size_samples / cfg.sample_rate_hz
        try:
            while True:
                if playing and idx < len(chunks):
                    t_start = time.perf_counter()
                    messages = session.step_chunk(chunks[idx])
                    idx += 1
                    for payload in messages:
                        await ws.send_json(payload)
                    if idx >= len(chunks):
                        await ws.send_json({"type": "stream_end", "total_epochs": session.ring.n_emitted})
                        playing = False

                    if speed > 0.0:
                        target = chunk_period_sec / speed
                        elapsed = time.perf_counter() - t_start
                        if elapsed > target * 1.5:
                            session.latency.dropped_frames += 1
                        await asyncio.sleep(max(0.001, target - elapsed))
                    else:
                        await asyncio.sleep(0)
                else:
                    await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            pass
        finally:
            ctrl_task.cancel()

    if web_dist.exists():
        app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")

    return app


app = None


def _get_app():
    global app
    if app is None:
        app = create_app()
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(_get_app(), host="0.0.0.0", port=8000)
