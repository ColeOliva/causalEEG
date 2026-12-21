# CausalEEG Benchmark Report (openneuro_ds007056)

- **Subjects loaded / failed:** 284 / 2
- **Trials (post-artifact gate):** 32853 (Rare_Target: 6461, Frequent: 26392)
- **Validation:** 5-fold subject-wise `GroupKFold`

## Decoder Comparison (Strictly Causal `sosfilt`)

| Model | Balanced Acc | ROC-AUC | PR-AUC | Brier | ECE |
| --- | --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.6609 ± 0.0082 | 0.7152 ± 0.0097 | 0.3903 ± 0.0199 | 0.2132 ± 0.0030 | 0.2576 ± 0.0065 |
| `xdawn_riemann_lr` | 0.7149 ± 0.0111 | 0.7868 ± 0.0107 | 0.5301 ± 0.0168 | 0.1840 ± 0.0093 | 0.2228 ± 0.0127 |
| `eegnet` | 0.7488 ± 0.0111 | 0.8273 ± 0.0130 | 0.5984 ± 0.0264 | 0.1656 ± 0.0067 | 0.2068 ± 0.0082 |

## Causal (`sosfilt`) vs. Non-Causal (`sosfiltfilt`) Ablation

_Trial counts post-artifact gate: causal=32853, non-causal=32853._

| Model | Causal BalAcc | Non-Causal BalAcc | Δ (Non-Causal - Causal) | Causal ROC-AUC | Non-Causal ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| `erp_welch_lr` | 0.6609 | 0.7018 | +0.0409 | 0.7152 | 0.7693 |
| `xdawn_riemann_lr` | 0.7149 | 0.7306 | +0.0156 | 0.7868 | 0.8065 |
| `eegnet` | 0.7488 | 0.7583 | +0.0094 | 0.8273 | 0.8373 |

## PyTorch vs. ONNX Runtime Parity

- `max_abs_diff`: `5.01e-04`
- `mean_abs_diff`: `1.73e-04`

## Per-Stage Streaming Latency (ms)

| Chunk (samples / ms) | Filter p50 / p95 / p99 | Epoch p50 / p95 / p99 | ONNX Infer p50 / p95 / p99 |
| --- | --- | --- | --- |
| 5 / 10.0 ms | 0.051 / 0.069 / 0.094 | 0.003 / 0.005 / 0.008 | 0.126 / 0.634 / 1.305 |
| 13 / 26.0 ms | 0.074 / 0.081 / 0.108 | 0.004 / 0.005 / 0.031 | 0.124 / 0.159 / 0.221 |
| 25 / 50.0 ms | 0.082 / 0.093 / 0.138 | 0.005 / 0.007 / 0.032 | 0.115 / 0.148 / 0.185 |

## Skipped / Failed Subjects

- `sub-1006`: could not read bytes
- `sub-1083`: Recording is missing required channels: ['FC3', 'C5', 'TP9', 'CPz', 'Pz', 'PO3', 'PO7', 'Oz', 'FC4', 'Cz', 'C6', 'TP10', 'PO4', 'PO8']. Found: ['FP1', 'Fz', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'PZ', 'P3', 'P7', 'O1', 'O2', 'P4', 'P8', 'CP6', 'CP2', 'CZ', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'FP2', 'Mastoid R', 'Mastoid L', 'HEOG R', 'HEOG L', 'VEOG L']
