# CausalEEG

Real-time, strictly causal P300 EEG decoding engine that streams 29-channel OpenNeuro BIDS recordings (`ds007056` v1.1.1, Visual Oddball) through stateful cascaded SOS filtering, artifact gating, ring-buffer epoching, and ONNX Runtime inference — with offline-vs-streaming parity tests and live latency profiling.

> **New here (or picking up as an agent)?** Read [HANDOFF.md](HANDOFF.md) first for the full dataset contract, design pitfalls to avoid, phased plan, and definition of done.

## Architecture

```text
OpenNeuro ds007056 (29 EEG + 3 EOG, 500 Hz, CC0)
   │
   ▼  chunked replay @ 1x / 4x / max-speed (WebSocket)
[1. Stateful Causal DSP — causal_filter.py + epoch_buffer.py]
   • Cascaded SOS bandpass (0.5–40 Hz) + 60 Hz notch (sosfilt + x0-scaled zi)
   • Causal common-average reference (EEG only; EOG excluded)
   • Amplitude artifact gate + ring-buffer epoch extractor ([-0.2 s, +0.8 s))
   │
   ▼  250 Hz decimated, strictly causal (zero future-sample leakage)
[2. Decoder Suite — features.py + eegnet.py + train.py]
   • Baseline 1: Spatial ERP (Pz/CPz/Cz/Fz/Oz) + Welch bandpower + Logistic Regression
   • Baseline 2: xDAWN + Riemannian Tangent Space + Logistic Regression (pyriemann)
   • Model 3:    Compact EEGNet (PyTorch → ONNX Runtime)
   • 5-fold subject-wise GroupKFold + causal vs. sosfiltfilt ablation
   │
   ▼  probabilities + per-stage latency spans (filter, epoch, infer)
[3. Live Web UI — server.py + web/]
   • FastAPI WebSocket server + React/TypeScript/Canvas traces, ERP & p50/p95/p99 latency
```

## Quickstart

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

Optional extras install per workflow: `.[data]`, `.[ml]`, `.[dl]`, `.[api]`.

### Run the Benchmark Suite

```bash
# 1) Smoke test on synthetic 32-ch Visual Oddball stream (no dataset required)
python -m causal_eeg.train --synthetic --n-subjects 10 --trials-per-subject 80

# 2) Full benchmark on local OpenNeuro ds007056 (placed under data/raw/ds007056/)
python -m causal_eeg.train --data-root data/raw/ds007056
```

### Run the Live Web Demo

```bash
# Build frontend once (served automatically by FastAPI from web/dist/)
npm --prefix web install
npm --prefix web run build

# Start streaming server (uses ds007056 if present, else synthetic_demo)
python -m causal_eeg.server
# Open http://localhost:8000
```

Or via Docker:

```bash
docker compose up --build
```

## Verified Smoke Results (`synthetic_smoke` only)

> **Note:** The numbers below are from a **synthetic smoke run** (10 synthetic subjects, 760 post-artifact trials) to verify end-to-end training, ablation, ONNX export, and streaming latency — **not** real OpenNeuro `ds007056` accuracy. Replace `benchmarks/results.json` and this table after running on `ds007056`.

See [benchmarks/BENCHMARK.md](benchmarks/BENCHMARK.md) for full details:

- **PyTorch vs. ONNX Runtime parity (`eegnet.onnx`, 8.7 KB):** `max_abs_diff = 7.15e-07`, `mean_abs_diff = 1.56e-07`
- **Per-stage CPU streaming latency @ 50 ms chunks (`25` samples @ 500 Hz):**
  - Filter `p50 / p95 / p99`: `0.189 / 0.226 / 0.378 ms`
  - Epoch `p50 / p95 / p99`: `0.011 / 0.022 / 0.080 ms`
  - ONNX Infer `p50 / p95 / p99`: `0.415 / 0.477 / 1.040 ms`

## Status

- [x] Repo scaffold, frozen `ds007056` contract (`configs/default.yaml`, `src/causal_eeg/constants.py`)
- [x] Stateful causal SOS filter + CAR + artifact gate (`src/causal_eeg/causal_filter.py`) with chunk-invariance tests
- [x] Phase 1: BIDS `.set` replay reader (`src/causal_eeg/replay.py`), `EpochRingBuffer` (`src/causal_eeg/epoch_buffer.py`), MNE `V → µV` roundtrip test, offline/online epoch parity (`atol=1e-10`)
- [x] Phase 2: Spatial ERP+Welch extractor & anti-leakage guards (`src/causal_eeg/features.py`), compact `EEGNet` + ONNX export/parity (`max_abs_diff = 7.15e-07`), 5-fold `GroupKFold` / causal-vs-noncausal ablation / latency runner (`src/causal_eeg/train.py`)
- [x] Phase 3: FastAPI WebSocket server (`src/causal_eeg/server.py`, verified live HTTP + WS + ONNX inference), React/TypeScript/Canvas UI (`web/`, built cleanly), `Dockerfile` + `docker-compose.yml`
- [ ] Run Phase 2 benchmark on real OpenNeuro `ds007056` (copy/link local dataset into `data/raw/ds007056/`) and replace `synthetic_smoke` numbers above
- [ ] Verify `docker compose up --build` on a machine with Docker installed
