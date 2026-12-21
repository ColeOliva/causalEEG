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

## Real OpenNeuro `ds007056` Benchmarks (First 40 Subjects: 39 Loaded, 1 Corrupt)

Measured on real OpenNeuro `ds007056` v1.1.1 recordings (`sub-1006` skipped & logged due to a truncated `.set` file: `OSError: could not read bytes`). **6,017** clean causal trials (`1,201` `Rare_Target`, `4,816` `Frequent_NonTarget`) under strict 5-fold subject-wise `GroupKFold` (zero subject overlap, zero metadata leakage). Full report: [benchmarks/BENCHMARK.md](benchmarks/BENCHMARK.md).

| Model | Causal BalAcc | Causal ROC-AUC | Causal PR-AUC | Brier | Non-Causal BalAcc (`sosfiltfilt`) | Δ (Non-Causal − Causal) |
| --- | --- | --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.6391 ± 0.0117 | 0.6920 ± 0.0142 | 0.3902 ± 0.0207 | 0.2193 ± 0.0038 | 0.7085 | **+0.0694** |
| `xdawn_riemann_lr` | 0.6912 ± 0.0127 | 0.7627 ± 0.0085 | 0.5087 ± 0.0113 | 0.1880 ± 0.0125 | 0.6989 | **+0.0076** |
| `eegnet` (→ 8.7 KB ONNX) | **0.7066 ± 0.0176** | **0.7752 ± 0.0132** | **0.5255 ± 0.0184** | 0.1925 ± 0.0092 | 0.7101 | **+0.0035** |

_Note: Non-causal `sosfiltfilt` ablation retained `4,958` trials (vs. `6,017` causal) under the same `150 µV` artifact threshold due to wider bidirectional filter ringing._

**Key takeaway:** Fixed ERP-window features (`erp_welch_lr`) lose **6.9 pp** Balanced Accuracy (`0.7085 → 0.6391`) and **8.0 pp** ROC-AUC (`0.7715 → 0.6920`) when switching from offline zero-phase `sosfiltfilt` to strictly causal `sosfilt`, while spatial-temporal decoders (`xdawn_riemann_lr`, `eegnet`) largely absorb the causal phase delay (`+0.0076` / `+0.0035` delta).

- **PyTorch vs. ONNX Runtime parity (`eegnet.onnx`):** `max_abs_diff = 3.58e-07`, `mean_abs_diff = 9.92e-08`
- **CPU streaming latency @ 50 ms chunks (`25` samples @ 500 Hz, `p50 / p95 / p99`):**
  - Filter: `0.190 / 0.275 / 0.781 ms`
  - Epoch: `0.011 / 0.022 / 0.086 ms`
  - ONNX Infer: `0.436 / 0.730 / 1.046 ms`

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
# Quick subset run (as reported above)
python -m causal_eeg.train --data-root data/raw/ds007056 --max-subjects 40

# Full 286-subject cohort (single disk pass per subject for causal + ablation)
python -m causal_eeg.train --data-root data/raw/ds007056

# Synthetic smoke test (no raw dataset required)
python -m causal_eeg.train --synthetic --n-subjects 10 --trials-per-subject 80
```

### Run the Live Web Demo

```bash
# Build frontend once (served automatically by FastAPI from web/dist/)
npm --prefix web install
npm --prefix web run build

# Start streaming server (replays data/raw/ds007056/sub-1001 if present, else synthetic_demo)
python -m causal_eeg.server
# Open http://localhost:8000
```

Or via Docker:

```bash
docker compose up --build
```

## Status

- [x] Repo scaffold, frozen `ds007056` contract (`configs/default.yaml`, `src/causal_eeg/constants.py`)
- [x] Local dataset organized under `data/raw/ds007056/` (286 subjects, 7.83 GB) + updated [data/MANIFEST.md](data/MANIFEST.md)
- [x] Phase 1: BIDS `.set` replay reader, `EpochRingBuffer`, MNE `V → µV` roundtrip test, offline/online epoch parity (`atol=1e-10`)
- [x] Phase 2: Spatial ERP+Welch, xDAWN+Riemannian, compact `EEGNet` → ONNX export (`max_abs_diff = 3.58e-07`), real `ds007056` 39-subject 5-fold `GroupKFold` benchmark + causal-vs-`sosfiltfilt` ablation + latency profiling
- [x] Phase 3: FastAPI WebSocket server + React/TypeScript/Canvas live UI (`web/`, built cleanly) + `Dockerfile` / `docker-compose.yml`
- [ ] Scale benchmark to all 286 subjects (and optionally add paired-clean-trial ablation)
- [ ] Verify `docker compose up --build` on a host with Docker installed
