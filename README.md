# CausalEEG

**Live brainwave decoding without peeking into the future.** CausalEEG streams noisy 29-channel EEG recordings in real time, removes power-line hum and eye blinks using only *past* data, and runs a tiny **8.7 KB** neural network to predict whether a person just saw a rare target image vs. a boring repeat — all inside a live web dashboard.

![CausalEEG Live Dashboard — OpenNeuro ds007056 sub-1001 with ONNX EEGNet](docs/dashboard.png)

_Live replay of OpenNeuro `ds007056` `sub-1001` (`210` epochs, `8` blink artifacts flagged on `VEOG L`, `N_TARGET=39 · N_FREQUENT=163`) using the committed 284-subject RTX 5070-trained `onnx_eegnet` decoder (`artifacts/eegnet.onnx`, 8.7 KB) over FastAPI WebSockets + HTML5 `<canvas>`. Note: HUD latency reflects `MAX`-speed burst replay alongside live WebSocket JSON serialization and UI rendering (`infer p50 = 2.468 ms`); isolated CPU benchmark inference below is `0.115 ms p50 / 0.148 ms p95`._

## What Is This? (In Plain English)

In the classic "Visual Oddball" task, volunteers wear an EEG cap and watch images flash on a screen: ~80% are **boring repeats**, ~20% are **rare targets**. About **0.3 seconds** after spotting a target, the brain produces a tiny *"aha!"* blip (the **P300**), buried under eye blinks, muscle noise, and 60 Hz wall-outlet hum.

- **The catch with most EEG scripts:** They clean recordings *after* the fact, peeking at **future** brainwaves to smooth earlier ones — which wouldn't work in a live brain-computer interface.
- **What CausalEEG does instead:** It replays recordings chunk-by-chunk as if they're happening live, filtering each slice strictly from what has already arrived, flagging blinks (shaded orange above), waiting 0.8 s after each flash, and scoring `P(Rare_Target)` on **people the model has never seen before**.
- **Why this matters from an engineering standpoint:**
  - **Streaming correctness:** Chunk-by-chunk filtering matches single-pass offline causal math to `1e-10` regardless of chunk size (`1`–`250` samples) with zero future-sample leakage.
  - **Tiny, fast inference:** PyTorch `EEGNet` compiles to an **8.7 KB** ONNX model (`0.12 ms` median / `0.15 ms` p95 isolated CPU inference).
  - **Honest evaluation:** Benchmarked across **284/286 real subjects (`32,853` paired trials)** with strict subject-disjoint splits — showing traditional hand-crafted features lose **4.1 percentage points** under real-time constraints, while the neural net loses only **0.9 points**.
  - **Automated guardrails:** 43 `pytest` tests + `ruff` lint checking leakage, channel ordering, units (`V → µV`), epoch parity, and PyTorch–ONNX numerical equivalence.

_Want the deep engineering & neuroscience details? Jump to [Architecture](#architecture), [Benchmarks](#full-openneuro-ds007056-v111-benchmarks-284--286-subjects-32853-paired-trials), or [HANDOFF.md](HANDOFF.md)._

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
   • Model 3:    Compact EEGNet (PyTorch CUDA → ONNX Runtime)
   • 5-fold subject-wise GroupKFold + paired causal vs. sosfiltfilt ablation
   │
   ▼  probabilities + per-stage latency spans (filter, epoch, infer)
[3. Live Web UI — server.py + web/]
   • FastAPI WebSocket server + React/TypeScript/Canvas traces, ERP & p50/p95/p99 latency
```

## Full OpenNeuro `ds007056` v1.1.1 Benchmarks (284 / 286 Subjects, 32,853 Paired Trials)

Evaluated under **strict 5-fold subject-wise `GroupKFold`** (zero subject overlap, zero metadata leakage) with **paired clean trials** (`32,853` epochs passing the `150 µV` artifact gate in *both* causal and non-causal pipelines; `6,461` `Rare_Target`, `26,392` `Frequent_NonTarget`). `EEGNet` trained on an **NVIDIA GeForce RTX 5070 Laptop GPU** (`torch 2.11.0+cu128`, Blackwell `sm_120`). Full report: [benchmarks/BENCHMARK.md](benchmarks/BENCHMARK.md).

| Model | Causal BalAcc | Causal ROC-AUC | Causal PR-AUC | Brier | ECE* | Non-Causal BalAcc (`sosfiltfilt`) | Δ (Non-Causal − Causal) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.6609 ± 0.0082 | 0.7152 ± 0.0097 | 0.3903 ± 0.0199 | 0.2132 ± 0.0030 | 0.2576 ± 0.0065 | 0.7018 | **+0.0409** |
| `xdawn_riemann_lr` | 0.7149 ± 0.0111 | 0.7868 ± 0.0107 | 0.5301 ± 0.0168 | 0.1840 ± 0.0093 | 0.2228 ± 0.0127 | 0.7306 | **+0.0156** |
| `eegnet` (→ 8.7 KB ONNX) | **0.7488 ± 0.0111** | **0.8273 ± 0.0130** | **0.5984 ± 0.0264** | **0.1656 ± 0.0067** | **0.2068 ± 0.0082** | 0.7583 | **+0.0094** |

_Context: **74.9% balanced accuracy** is from a **single flash** on a brand-new unseen person (random guessing = 50%). Production BCIs typically average multiple flashes together to exceed 95%._

_\*All three decoders use class-balanced weighting (`class_weight="balanced"` / `pos_weight=n_neg/n_pos`) to optimize discrimination under the ~4:1 oddball imbalance; post-hoc Platt or temperature scaling can be applied if calibrated base-rate probabilities are needed for deployment thresholds._

**Key findings:**
- **Learned spatial-temporal filtering absorbs causal phase delay:** Fixed ERP-window features (`erp_welch_lr`) lose **4.1 pp** Balanced Accuracy (`0.7018 → 0.6609`) and **5.4 pp** ROC-AUC (`0.7693 → 0.7152`) under strictly causal `sosfilt`, whereas `xdawn_riemann_lr` loses **1.6 pp** and `eegnet` loses only **0.9 pp** (`0.7583 → 0.7488`).
- **Two skipped subjects logged explicitly** (zero silent drops):
  - `sub-1006`: truncated `.set` file (`OSError: could not read bytes`).
  - `sub-1083`: non-standard electrode montage (missing 14 required channels, contains `FC5`/`FC1`/`T7`/`T8`/`Mastoid L/R`).
- **PyTorch (CUDA) vs. ONNX Runtime (CPU) parity (`eegnet.onnx`, 8.7 KB):** `max_abs_diff = 5.01e-04`, `mean_abs_diff = 1.73e-04` for the logged RTX 5070 TF32 run (vs. CPU FP32 ORT); `export_eegnet_to_onnx()` now exports and verifies CPU FP32 vs. CPU FP32 directly (CI parity test enforces `< 1e-4` and achieves `~7e-7`).
- **CPU streaming latency (`p50 / p95 / p99`, ms):**

| Chunk (samples / ms) | Filter | Epoch | ONNX Infer |
| --- | --- | --- | --- |
| 5 / 10.0 ms | 0.051 / 0.069 / 0.094 | 0.003 / 0.005 / 0.008 | 0.126 / 0.634 / 1.305 |
| 13 / 26.0 ms | 0.074 / 0.081 / 0.108 | 0.004 / 0.005 / 0.031 | 0.124 / 0.159 / 0.221 |
| 25 / 50.0 ms | 0.082 / 0.093 / 0.138 | 0.005 / 0.007 / 0.032 | 0.115 / 0.148 / 0.185 |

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
# Full 286-subject cohort (single disk pass per subject for causal + paired ablation)
python -m causal_eeg.train --data-root data/raw/ds007056 --eegnet-epochs 15 --eegnet-batch-size 256

# Quick subset run
python -m causal_eeg.train --data-root data/raw/ds007056 --max-subjects 40

# Synthetic smoke test (no raw dataset required)
python -m causal_eeg.train --synthetic --n-subjects 10 --trials-per-subject 80
```

### Run the Live Web Demo

#### Option A — Directly on Host (No Docker Required)

```bash
# Build frontend once (served automatically by FastAPI from web/dist/)
npm --prefix web install
npm --prefix web run build

# Start streaming server (replays data/raw/ds007056/sub-1001 if present, else synthetic_demo)
# Windows:     .venv\Scripts\python.exe -m causal_eeg.server
# Linux/macOS: .venv/bin/python -m causal_eeg.server
# Open http://localhost:8000
```

> **Tip:** Click **MAX** in the top bar to quickly populate the running grand-average ERP plot (`Pz` / `Cz` / `Fz`) and rolling `p50 / p95 / p99` latency table, or **1x / 4x** for paced real-time replay.

#### Option B — Docker Compose

```bash
docker compose up --build
# Open http://localhost:8000
```

## Status

- [x] Repo scaffold, frozen `ds007056` contract (`configs/default.yaml`, `src/causal_eeg/constants.py`)
- [x] Local dataset organized under `data/raw/ds007056/` (286 subjects, 7.83 GB) + updated [data/MANIFEST.md](data/MANIFEST.md)
- [x] Phase 1: BIDS `.set` replay reader, `EpochRingBuffer`, MNE `V → µV` roundtrip test, offline/online epoch parity (`atol=1e-10`)
- [x] Phase 2: Full **284/286-subject (32,853 paired trials)** 5-fold `GroupKFold` benchmark on RTX 5070 CUDA, paired causal vs. `sosfiltfilt` ablation, ECE/Brier calibration, ONNX export & streaming latency profiling
- [x] Phase 3: FastAPI WebSocket server + React/TypeScript/Canvas live UI (`web/`, verified live on `sub-1001` with `0` console/network errors) + screenshot ([docs/dashboard.png](docs/dashboard.png)) + `Dockerfile` / `docker-compose.yml`
