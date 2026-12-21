# Agent Handoff Brief — CausalEEG

This file is self-contained. You do **not** have access to any prior repositories; everything needed to build and verify this project is documented here and in `configs/default.yaml`.

## Goal

Build a finished, resume-worthy **real-time, strictly causal P300 EEG decoding engine** on OpenNeuro `ds007056` v1.1.1 with:
1. Streaming BIDS replay + strictly causal stateful preprocessing (`sosfilt` with `zi`).
2. Cross-subject decoder benchmarks (`5-fold GroupKFold` by subject) comparing **3 decoders**, plus a **causal vs. non-causal (`sosfiltfilt`) ablation**.
3. ONNX Runtime export with numerical parity + measured per-stage latency (`p50/p95/p99 ms`).
4. A thin FastAPI WebSocket server + React/TypeScript/Canvas live demo UI and single-command `docker compose up` (using 1 small bundled/public sample subject so anyone can run it without downloading all 286 subjects).

## Dataset Contract: OpenNeuro `ds007056` v1.1.1

- **Name:** PURSUE P300 Visual Oddball (Couperus, Bukach, & Reed)
- **License:** CC0 (public domain)
- **DOI:** `doi:10.18112/openneuro.ds007056.v1.1.1`
- **Format:** BIDS 1.8.0, EEGLAB `.set` recordings (`sub-XXXX/eeg/sub-XXXX_task-VisualOddball_eeg.set` + `_events.tsv` + `_channels.tsv` + `_eeg.json`)
- **Acquisition:** BrainVision actiCHamp, Easy Cap Classic, **500 Hz**, **60 Hz** power line, ground `AFz`, reference `common`, ~400 s continuous recordings
- **Subjects & scale:** ~286 subjects with events, ~59,149 stimulus trials (`47,317` `Frequent_NonTarget`, `11,832` `Rare_Target`, ~4:1 imbalance; ~168 non-target / ~42 target per subject)
- **Channels (32 total, exact order in `src/causal_eeg/constants.py`):**
  - **29 EEG:** `FP1`, `Fz`, `F3`, `F7`, `FC3`, `C3`, `C5`, `TP9`, `CPz`, `Pz`, `P3`, `P7`, `PO3`, `PO7`, `O1`, `Oz`, `FP2`, `F4`, `F8`, `FC4`, `Cz`, `C4`, `C6`, `TP10`, `P4`, `P8`, `PO4`, `PO8`, `O2`
  - **3 EOG (exclude from CAR & decoder input unless used for artifact gating):** `HEOG R`, `HEOG L`, `VEOG L`
- **Event codes (`value` column in `*_events.tsv`):**
  - **`Rare_Target` (label `1`):** `11`, `22`, `33`, `44`, `55`
  - **`Frequent_NonTarget` (label `0`):** `12`, `13`, `14`, `15`, `21`, `23`, `24`, `25`, `31`, `32`, `34`, `35`, `41`, `42`, `43`, `45`, `51`, `52`, `53`, `54`
  - **Ignore / non-stimulus:** `boundary`, `201` (CorrectResponse), `202` (IncorrectResponse), `1`, `221` (Unknown)
- **Data location:** Put downloaded BIDS files under `data/raw/ds007056/` (gitignored). Users can download from OpenNeuro (`openneuro-py` or public S3 bucket `s3://openneuro.org/ds007056`). Do **not** commit raw `.set` files into Git.

## Critical Pitfalls to Avoid (Learned from Earlier Prototypes)

1. **Metadata / timing feature leakage:** Never pass `trial_index`, `onset_sec`, `duration_sec`, `sample`, `isi_sec`, `subject`, `task`, `run`, `event_code`, `label`, or `label_binary` into any model. Enforce this with `FORBIDDEN_FEATURE_COLUMNS` in `src/causal_eeg/constants.py` and an automated pytest test.
2. **Global channel averaging destroys P300:** Do **not** average all 29 EEG channels into 1 trace. Keep channel/spatial features (especially midline/parietal `Pz`, `CPz`, `Cz`, `Fz`, `Oz` for ERP+Welch, and full 29-channel matrices for Riemannian and EEGNet).
3. **Zero-phase leakage in real-time claims:** Offline `sosfiltfilt` peeks into the future and cannot run sample-by-sample. Keep `CausalPreprocessor.process_chunk()` strictly causal (`scipy.signal.sosfilt` with persistent `zi`). Use `process_batch_noncausal()` **only** in the explicit offline-vs-causal ablation table.
4. **Filter state initialization transient:** When initializing `sosfilt_zi(sos)` for causal filtering, scale `zi` by each channel's first sample (`zi * x0[ch]`), **not** raw unit-step `zi`. (Already handled correctly in `src/causal_eeg/causal_filter.py`.)
5. **Silent exception swallowing:** Log failed recordings explicitly with subject ID and error reason — never `except Exception: skipped += 1` silently.
6. **Stubbed pipeline stages / dead duplicate modules:** Keep one canonical implementation per module. Don't create parallel `*_optimized.py` or `*_v2.py` files that aren't wired into the live path.
7. **Units consistency:** Verify MNE loads `.set` values in Volts (`V`) vs microvolts (`µV`) when configuring `artifact_threshold_uv` (`150 µV` default in `configs/default.yaml`). Convert explicitly at the replay boundary (`µV` internally, documented everywhere).

## What Is Already Built

- `configs/default.yaml` — Frozen parameters (channels, events, 500 Hz → 250 Hz, 0.5–40 Hz bandpass, 60 Hz notch, `[-0.2, 0.8]` s epoch, 5-fold `GroupKFold`).
- `src/causal_eeg/constants.py` — Exact channel lists, ROI channels, event-code maps, `FORBIDDEN_FEATURE_COLUMNS`.
- `src/causal_eeg/config.py` — Typed YAML config loader.
- `src/causal_eeg/causal_filter.py` — Working stateful `CausalPreprocessor` (SOS bandpass + 60 Hz notch + optional causal CAR on EEG channels only + amplitude artifact gate) + `process_batch_noncausal()` for ablation.
- `src/causal_eeg/epoch_buffer.py` — Minimal ring-buffer skeleton for event-locked epoch extraction (`TODO` Phase 1).
- `src/causal_eeg/replay.py` — Synthetic chunk generator (for CI/tests without raw data) + BIDS replay interface (`TODO` Phase 1).
- `tests/test_causal_invariants.py` — Passing unit tests for chunk-size invariance, state reset, CAR exclusion of EOG, artifact gating, and constants hygiene.
- `.github/workflows/ci.yml` — Runs `ruff check src tests` and `pytest` on push/PR.

## Implementation Plan

### Phase 1 — Data Replay, Epoch Ring Buffer & Parity Tests
- Implement `BidsStreamReader` in `src/causal_eeg/replay.py` using `mne.io.read_raw_eeglab` + `*_events.tsv`, emitting `(chunk_uv, start_sample, events_in_chunk)` packets in `float32`/`float64` (strictly converted to `µV`).
- Implement `EpochRingBuffer` in `src/causal_eeg/epoch_buffer.py` to emit `[-0.2, +0.8] s` epochs once `+0.8 s` of causal samples have arrived (with baseline subtraction using `[-0.2, 0.0] s` only, optional integer-factor 2x decimation after anti-aliased filtering, and artifact flag from either EEG or EOG channels).
- Add tests: streaming epoch values match offline causal slicing (`atol=1e-6`), baseline window never touches post-stimulus samples, unknown/response event codes are ignored.
- Also save a small single-subject slice (or deterministic synthetic demo stream if redistributing is undesired; note `ds007056` is CC0 so a short compressed demo snippet is legally permissible if size is small, e.g., < 5 MB).

### Phase 2 — Spatial Decoders, Ablation & ONNX Export
- Build `src/causal_eeg/features.py` (channel-specific ERP windows + Welch PSD on `Pz`, `CPz`, `Cz`, `Fz`, `Oz` — no `rfft` without windowing, no forbidden metadata columns).
- Build `src/causal_eeg/train.py` with strict 5-fold subject-wise `GroupKFold` comparing:
  1. `LogisticRegression` (balanced) on spatial ERP + Welch features.
  2. `xDAWN` + `pyriemann` Tangent Space + `LogisticRegression`.
  3. Compact `EEGNet` (PyTorch) exported to ONNX via `torch.onnx.export`.
- Run and record in `benchmarks/results.json` + Markdown table:
  - `balanced_accuracy`, `roc_auc`, `pr_auc`, `brier_score` (mean ± std across 5 folds, **per-fold** and pooled).
  - **Causal (`sosfilt`) vs. non-causal (`sosfiltfilt`) ablation** across the same folds.
  - **PyTorch vs. ONNX Runtime numerical parity** (`max_abs_diff < 1e-4`).
  - **Per-stage streaming latency** (`p50`, `p95`, `p99` ms for filter, epoch, inference) across chunk sizes (10 ms, 25 ms, 50 ms).

### Phase 3 — WebSocket Service, Thin Live UI & Docker
- Build `src/causal_eeg/server.py` (FastAPI WebSocket broadcasting downsampled traces, detected stimulus events, decoded `P(Rare_Target)` + ground-truth label during replay, running ERP average for `Pz`/`Cz`/`Fz`, and per-stage latency histograms).
- Build minimal `web/` (React + TypeScript + Vite + HTML5 `<canvas>` — keep it focused: scrolling traces, live ERP overlay, probability gauge, latency HUD, play/pause/speed controls).
- Add `Dockerfile` + `docker-compose.yml` so reviewers can run the replay demo in one command.
- Update `README.md` with measured benchmark table, GIF/screenshot, and architecture overview.

## Explicit Non-Goals for v1 (Keep Scope Tight)
- No hardware serial / live amplifier drivers.
- No 3D brain mesh rendering or EDF export.
- No multi-dataset abstraction beyond `ds007056`.
- Don't commit raw `ds007056` bulk data or large model checkpoints.

## Definition of Done
1. Green GitHub Actions CI covering DSP invariants, leakage/GroupKFold checks, epoch parity, and ONNX parity.
2. Reproducible benchmark table in `README.md` with honest numbers (including causal vs. non-causal delta).
3. One-command `docker compose up` demo with live traces, predictions, and latency readout.
