# CausalEEG Benchmark Report (synthetic_smoke)

- **Subjects loaded / failed:** 10 / 0
- **Trials (post-artifact gate):** 760 (Rare_Target: 152, Frequent: 608)
- **Validation:** 5-fold subject-wise `GroupKFold`

## Decoder Comparison (Strictly Causal `sosfilt`)

| Model | Balanced Acc | ROC-AUC | PR-AUC | Brier |
| --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.9534 ± 0.0492 | 0.9947 ± 0.0079 | 0.9860 ± 0.0190 | 0.0195 ± 0.0155 |
| `xdawn_riemann_lr` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0006 ± 0.0003 |
| `eegnet` | 0.9672 ± 0.0096 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0828 ± 0.0142 |

## Causal (`sosfilt`) vs. Non-Causal (`sosfiltfilt`) Ablation

| Model | Causal BalAcc | Non-Causal BalAcc | Δ (Non-Causal - Causal) | Causal ROC-AUC | Non-Causal ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.9534 | 0.9931 | +0.0397 | 0.9947 | 1.0000 |
| `xdawn_riemann_lr` | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 |
| `eegnet` | 0.9672 | 0.9663 | -0.0008 | 1.0000 | 1.0000 |

## PyTorch vs. ONNX Runtime Parity

- `max_abs_diff`: `7.15e-07`
- `mean_abs_diff`: `1.56e-07`

## Per-Stage Streaming Latency (ms)

| Chunk (samples / ms) | Filter p50 / p95 / p99 | Epoch p50 / p95 / p99 | ONNX Infer p50 / p95 / p99 |
| --- | --- | --- | --- |
| 5 / 10.0 ms | 0.167 / 0.191 / 0.314 | 0.010 / 0.012 / 0.028 | 0.419 / 0.468 / 13.915 |
| 13 / 26.0 ms | 0.174 / 0.208 / 0.327 | 0.011 / 0.015 / 0.074 | 0.423 / 0.525 / 1.732 |
| 25 / 50.0 ms | 0.189 / 0.226 / 0.378 | 0.011 / 0.022 / 0.080 | 0.415 / 0.477 / 1.040 |
