# CausalEEG

Real-time, strictly causal P300 EEG decoding engine that streams 29-channel OpenNeuro BIDS recordings (`ds007056` v1.1.1, Visual Oddball) through stateful cascaded SOS filtering, artifact gating, ring-buffer epoching, and ONNX Runtime inference — with offline-vs-streaming parity tests and live latency profiling.

> **New here (or picking up as an agent)?** Read [HANDOFF.md](HANDOFF.md) first for the full dataset contract, design pitfalls to avoid, phased plan, and definition of done.

## Planned Architecture

```text
OpenNeuro ds007056 (29 EEG + 3 EOG, 500 Hz, CC0)
   │
   ▼  chunked replay @ 1x / 4x / max-speed (WebSocket)
[1. Stateful Causal DSP — src/causal_eeg/causal_filter.py]
   • Cascaded SOS bandpass (0.5–40 Hz) + 60 Hz notch (sosfilt + zi)
   • Causal common-average reference (EEG only; EOG excluded)
   • Amplitude artifact gate + ring-buffer epoch extractor ([-0.2 s, +0.8 s])
   │
   ▼  strictly causal, zero future-sample leakage
[2. Decoder Benchmarks — exported to ONNX]
   • Baseline 1: Spatial ERP (Pz/Cz/Fz) + Welch bandpower + Logistic Regression
   • Baseline 2: xDAWN + Riemannian Tangent Space + Logistic Regression
   • Model 3:    Compact EEGNet (PyTorch → ONNX Runtime)
   • 5-fold subject-wise GroupKFold (286 subjects, ~59k trials)
   │
   ▼  probabilities + per-stage latency spans (filter, epoch, infer)
[3. Thin Live Web UI (Phase 3)]
   • FastAPI WebSocket server + React/TypeScript/Canvas traces, ERP & p50/p95/p99 latency
```

## Quickstart (Core DSP Scaffold)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Optional extras install incrementally per phase: `.[data]`, `.[ml]`, `.[dl]`, `.[api]`.

## Status

- [x] Repo scaffold, frozen `ds007056` contract (`configs/default.yaml`, `src/causal_eeg/constants.py`)
- [x] Stateful causal SOS filter + CAR + artifact gate (`src/causal_eeg/causal_filter.py`) with chunk-invariance tests
- [ ] Phase 1: BIDS `.set` replay reader + ring-buffer epoch extractor + offline/online epoch parity tests
- [ ] Phase 2: Spatial decoder suite (`LR`, `xDAWN+Riemannian`, `EEGNet`), causal vs. `sosfiltfilt` ablation, ONNX export
- [ ] Phase 3: FastAPI WebSocket streamer + React/Canvas live UI + Docker one-command demo + README benchmarks
