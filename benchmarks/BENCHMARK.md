# CausalEEG Benchmark Report (openneuro_ds007056)

- **Subjects loaded / failed:** 39 / 1
- **Trials (post-artifact gate):** 6017 (Rare_Target: 1201, Frequent: 4816)
- **Validation:** 5-fold subject-wise `GroupKFold`

## Decoder Comparison (Strictly Causal `sosfilt`)

| Model | Balanced Acc | ROC-AUC | PR-AUC | Brier |
| --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.6391 ± 0.0117 | 0.6920 ± 0.0142 | 0.3902 ± 0.0207 | 0.2193 ± 0.0038 |
| `xdawn_riemann_lr` | 0.6912 ± 0.0127 | 0.7627 ± 0.0085 | 0.5087 ± 0.0113 | 0.1880 ± 0.0125 |
| `eegnet` | 0.7066 ± 0.0176 | 0.7752 ± 0.0132 | 0.5255 ± 0.0184 | 0.1925 ± 0.0092 |

## Causal (`sosfilt`) vs. Non-Causal (`sosfiltfilt`) Ablation

| Model | Causal BalAcc | Non-Causal BalAcc | Δ (Non-Causal - Causal) | Causal ROC-AUC | Non-Causal ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.6391 | 0.7085 | +0.0694 | 0.6920 | 0.7715 |
| `xdawn_riemann_lr` | 0.6912 | 0.6989 | +0.0076 | 0.7627 | 0.7756 |
| `eegnet` | 0.7066 | 0.7101 | +0.0035 | 0.7752 | 0.7865 |

## PyTorch vs. ONNX Runtime Parity

- `max_abs_diff`: `3.58e-07`
- `mean_abs_diff`: `9.92e-08`

## Per-Stage Streaming Latency (ms)

| Chunk (samples / ms) | Filter p50 / p95 / p99 | Epoch p50 / p95 / p99 | ONNX Infer p50 / p95 / p99 |
| --- | --- | --- | --- |
| 5 / 10.0 ms | 0.110 / 0.180 / 0.255 | 0.007 / 0.011 / 0.022 | 0.325 / 0.680 / 0.829 |
| 13 / 26.0 ms | 0.178 / 0.246 / 0.638 | 0.011 / 0.017 / 0.092 | 0.447 / 0.634 / 1.011 |
| 25 / 50.0 ms | 0.190 / 0.275 / 0.781 | 0.011 / 0.022 / 0.086 | 0.436 / 0.730 / 1.046 |

## Skipped / Failed Subjects

- `sub-1006`: could not read bytes
