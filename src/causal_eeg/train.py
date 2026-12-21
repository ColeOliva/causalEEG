"""Phase 2 benchmark runner: 5-fold subject-wise GroupKFold, causal vs. non-causal ablation,
ONNX Runtime parity check, and per-stage streaming latency profiling.

Usage:
    # Real OpenNeuro ds007056 benchmark:
    python -m causal_eeg.train --data-root data/raw/ds007056 --max-subjects 50

    # Quick synthetic smoke test (labeled clearly as synthetic_smoke in output JSON):
    python -m causal_eeg.train --synthetic --n-subjects 10 --trials-per-subject 80
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .causal_filter import CausalPreprocessor, FilterConfig
from .config import PipelineConfig, load_config
from .constants import ALL_CHANNELS, EEG_INDICES
from .eegnet import (
    EEGNetConfig,
    build_eegnet,
    epochs_to_eegnet_tensor,
    export_eegnet_to_onnx,
    sigmoid,
)
from .epoch_buffer import EpochRingBuffer, slice_epochs_offline
from .features import FeatureConfig, SpatialERPFeatureExtractor, assert_disjoint_subject_splits
from .replay import BidsStreamReader, discover_bids_subjects, make_synthetic_p300_recording

logger = logging.getLogger(__name__)


@dataclass
class EpochDataset:
    epochs_uv: np.ndarray  # (n_trials, n_samples, n_channels)
    labels: np.ndarray  # (n_trials,) int in {0, 1}
    subjects: np.ndarray  # (n_trials,) str subject IDs
    artifacts: np.ndarray  # (n_trials,) bool
    n_subjects_loaded: int
    n_subjects_failed: int
    failed_subjects: list[dict[str, str]]
    mode: str  # "causal" or "noncausal"
    dataset_name: str


def _extract_subject_epochs(
    raw_uv: np.ndarray,
    events: list,
    cfg: PipelineConfig,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proc = CausalPreprocessor(cfg.filter)
    if mode == "causal":
        filtered = proc.process_chunk(raw_uv)
    elif mode == "noncausal":
        filtered = proc.process_batch_noncausal(raw_uv)
    else:
        raise ValueError(f"Unknown filter mode: {mode!r}")

    epochs = slice_epochs_offline(
        filtered.data,
        filtered.artifact_mask,
        events,
        sample_rate_hz=cfg.sample_rate_hz,
        tmin_sec=cfg.epoch.tmin_sec,
        tmax_sec=cfg.epoch.tmax_sec,
        baseline_sec=cfg.epoch.baseline_sec,
        target_sample_rate_hz=cfg.target_sample_rate_hz,
    )
    if not epochs:
        return (
            np.empty((0, 0, raw_uv.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=bool),
        )
    X = np.stack([ep.data_uv for ep in epochs], axis=0).astype(np.float32)
    y = np.array([ep.event.label for ep in epochs], dtype=np.int64)
    art = np.array([ep.has_artifact for ep in epochs], dtype=bool)
    return X, y, art


def _finalize_dataset(
    X_parts: list[np.ndarray],
    y_parts: list[np.ndarray],
    s_parts: list[np.ndarray],
    a_parts: list[np.ndarray],
    loaded: int,
    failed: list[dict[str, str]],
    mode: str,
    dataset_name: str,
    drop_artifacts: bool,
) -> EpochDataset:
    if not X_parts:
        raise RuntimeError(f"No epochs loaded from {dataset_name} (failed={len(failed)}).")

    epochs_uv = np.concatenate(X_parts, axis=0)
    labels = np.concatenate(y_parts, axis=0)
    subjects_arr = np.concatenate(s_parts, axis=0)
    artifacts = np.concatenate(a_parts, axis=0)

    if drop_artifacts:
        keep = ~artifacts
        epochs_uv = epochs_uv[keep]
        labels = labels[keep]
        subjects_arr = subjects_arr[keep]
        artifacts = artifacts[keep]

    return EpochDataset(
        epochs_uv=epochs_uv,
        labels=labels,
        subjects=subjects_arr,
        artifacts=artifacts,
        n_subjects_loaded=loaded,
        n_subjects_failed=len(failed),
        failed_subjects=failed,
        mode=mode,
        dataset_name=dataset_name,
    )


def load_datasets(
    cfg: PipelineConfig,
    modes: tuple[str, ...] = ("causal",),
    data_root: Path | None = None,
    max_subjects: int | None = None,
    synthetic: bool = False,
    n_synthetic_subjects: int = 10,
    trials_per_subject: int = 80,
    drop_artifacts: bool = True,
) -> dict[str, EpochDataset]:
    """Load one or more filter modes in a single disk pass per subject."""
    buffers: dict[str, dict[str, list[np.ndarray]]] = {
        m: {"X": [], "y": [], "s": [], "a": []} for m in modes
    }
    failed: list[dict[str, str]] = []
    loaded = 0

    if synthetic:
        dataset_name = "synthetic_smoke"
        for sub_idx in range(n_synthetic_subjects):
            sub_id = f"sub-syn{sub_idx:03d}"
            raw_uv, events = make_synthetic_p300_recording(
                n_trials=trials_per_subject,
                sample_rate_hz=cfg.sample_rate_hz,
                subject_id=sub_idx,
                seed=cfg.random_seed,
                include_artifacts=True,
            )
            ok = False
            for mode in modes:
                X_s, y_s, a_s = _extract_subject_epochs(raw_uv, events, cfg, mode=mode)
                if X_s.shape[0] == 0:
                    continue
                buffers[mode]["X"].append(X_s)
                buffers[mode]["y"].append(y_s)
                buffers[mode]["a"].append(a_s)
                buffers[mode]["s"].append(np.full(X_s.shape[0], sub_id, dtype=object))
                ok = True
            if ok:
                loaded += 1
            else:
                failed.append({"subject": sub_id, "error": "no valid epochs"})
    else:
        dataset_name = "openneuro_ds007056"
        root = data_root or cfg.bids_root
        subjects = discover_bids_subjects(root)
        if max_subjects is not None:
            subjects = subjects[:max_subjects]
        total = len(subjects)
        for idx, sub in enumerate(subjects, start=1):
            try:
                reader = BidsStreamReader(
                    set_path=sub.set_path,
                    events_tsv_path=sub.events_tsv_path,
                    expected_channels=ALL_CHANNELS,
                    expected_sample_rate_hz=cfg.sample_rate_hz,
                )
                per_mode = {
                    mode: _extract_subject_epochs(reader.data_uv, reader.events, cfg, mode=mode)
                    for mode in modes
                }
                if any(per_mode[m][0].shape[0] == 0 for m in modes):
                    raise ValueError("0 valid epochs extracted")
                # Keep paired trial alignment when multiple modes are loaded together.
                if len(modes) > 1:
                    n_counts = {per_mode[m][0].shape[0] for m in modes}
                    if len(n_counts) != 1:
                        raise ValueError(f"Mismatched epoch counts across modes: {n_counts}")
                for mode in modes:
                    X_s, y_s, a_s = per_mode[mode]
                    buffers[mode]["X"].append(X_s)
                    buffers[mode]["y"].append(y_s)
                    buffers[mode]["a"].append(a_s)
                    buffers[mode]["s"].append(np.full(X_s.shape[0], sub.subject_id, dtype=object))
                loaded += 1
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Failed to load %s: %s", sub.subject_id, exc)
                failed.append({"subject": sub.subject_id, "error": str(exc)})
            if idx % 25 == 0 or idx == total:
                logger.info(
                    "Progress [%s]: %d/%d subjects processed (loaded=%d, failed=%d)",
                    ",".join(modes),
                    idx,
                    total,
                    loaded,
                    len(failed),
                )

    if drop_artifacts and len(modes) > 1:
        # Paired ablation: keep only trials that pass the artifact gate in ALL modes so
        # causal vs. non-causal metrics are evaluated on the exact same trial subset.
        total_epochs = sum(len(a) for a in buffers[modes[0]]["a"])
        combined_artifacts = np.zeros(total_epochs, dtype=bool)
        for mode in modes:
            combined_artifacts |= np.concatenate(buffers[mode]["a"], axis=0)
        keep_mask = ~combined_artifacts
        out: dict[str, EpochDataset] = {}
        for mode in modes:
            epochs_uv = np.concatenate(buffers[mode]["X"], axis=0)[keep_mask]
            labels = np.concatenate(buffers[mode]["y"], axis=0)[keep_mask]
            subjects_arr = np.concatenate(buffers[mode]["s"], axis=0)[keep_mask]
            artifacts = combined_artifacts[keep_mask]
            out[mode] = EpochDataset(
                epochs_uv=epochs_uv,
                labels=labels,
                subjects=subjects_arr,
                artifacts=artifacts,
                n_subjects_loaded=loaded,
                n_subjects_failed=len(failed),
                failed_subjects=failed,
                mode=mode,
                dataset_name=dataset_name,
            )
        return out

    return {
        mode: _finalize_dataset(
            buffers[mode]["X"],
            buffers[mode]["y"],
            buffers[mode]["s"],
            buffers[mode]["a"],
            loaded=loaded,
            failed=failed,
            mode=mode,
            dataset_name=dataset_name,
            drop_artifacts=drop_artifacts,
        )
        for mode in modes
    }


def load_dataset(
    cfg: PipelineConfig,
    mode: str = "causal",
    data_root: Path | None = None,
    max_subjects: int | None = None,
    synthetic: bool = False,
    n_synthetic_subjects: int = 10,
    trials_per_subject: int = 80,
    drop_artifacts: bool = True,
) -> EpochDataset:
    return load_datasets(
        cfg,
        modes=(mode,),
        data_root=data_root,
        max_subjects=max_subjects,
        synthetic=synthetic,
        n_synthetic_subjects=n_synthetic_subjects,
        trials_per_subject=trials_per_subject,
        drop_artifacts=drop_artifacts,
    )[mode]


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute equal-width Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (yp >= edges[i]) & (yp < edges[i + 1] if i < n_bins - 1 else yp <= edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        roc_auc_score,
    )

    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
    }


def _aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = fold_metrics[0].keys()
    return {
        k: {
            "mean": float(np.mean([m[k] for m in fold_metrics])),
            "std": float(np.std([m[k] for m in fold_metrics])),
        }
        for k in keys
    }


def _fit_predict_erp_lr(
    X_train_feat: np.ndarray,
    y_train: np.ndarray,
    X_test_feat: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
    )
    clf.fit(X_train_feat, y_train)
    probs = clf.predict_proba(X_test_feat)[:, 1]
    return probs, clf


def _fit_predict_riemann(
    X_train_eeg: np.ndarray,
    y_train: np.ndarray,
    X_test_eeg: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, Any]:
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    # pyriemann expects (n_epochs, n_channels, n_samples).
    X_tr = np.transpose(X_train_eeg, (0, 2, 1)).astype(np.float64)
    X_te = np.transpose(X_test_eeg, (0, 2, 1)).astype(np.float64)
    clf = make_pipeline(
        XdawnCovariances(nfilter=4, estimator="lwf", xdawn_estimator="lwf"),
        TangentSpace(metric="riemann"),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
    )
    clf.fit(X_tr, y_train)
    probs = clf.predict_proba(X_te)[:, 1]
    return probs, clf


def _fit_predict_eegnet(
    X_train_eeg: np.ndarray,
    y_train: np.ndarray,
    X_test_eeg: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
    export_onnx_path: Path | None = None,
) -> tuple[np.ndarray, dict[str, float] | None, dict[str, float]]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        logger.info("EEGNet training on GPU: %s", torch.cuda.get_device_name(0))

    # Normalize strictly using training-fold mean/std (channel-wise).
    ch_mean = X_train_eeg.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    ch_std = np.maximum(X_train_eeg.std(axis=(0, 1), keepdims=True), 1e-6).astype(np.float32)
    X_tr_norm = epochs_to_eegnet_tensor((X_train_eeg - ch_mean) / ch_std)
    X_te_norm = epochs_to_eegnet_tensor((X_test_eeg - ch_mean) / ch_std)

    n_pos = max(1.0, float(np.sum(y_train == 1)))
    n_neg = max(1.0, float(np.sum(y_train == 0)))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    model = build_eegnet(
        EEGNetConfig(n_channels=X_train_eeg.shape[2], n_samples=X_train_eeg.shape[1])
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = TensorDataset(torch.from_numpy(X_tr_norm), torch.from_numpy(y_train.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, pin_memory=use_cuda)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    logits_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_te_norm), batch_size * 2):
            xb = torch.from_numpy(X_te_norm[start : start + batch_size * 2]).to(device)
            logits_parts.append(model(xb).cpu().numpy())
    logits_te = np.concatenate(logits_parts, axis=0)
    probs = sigmoid(logits_te)

    parity: dict[str, float] | None = None
    if export_onnx_path is not None:
        parity = export_eegnet_to_onnx(
            model,
            export_onnx_path,
            sample_input=X_te_norm[: min(32, len(X_te_norm))],
        )

    norm_stats = {
        "mean": ch_mean.squeeze().tolist(),
        "std": ch_std.squeeze().tolist(),
    }
    return probs, parity, norm_stats


def _evaluate_suite(
    dataset: EpochDataset,
    cfg: PipelineConfig,
    eegnet_epochs: int = 12,
    eegnet_batch_size: int = 64,
    run_eegnet: bool = True,
    onnx_out_path: Path | None = None,
) -> dict[str, Any]:
    from sklearn.model_selection import GroupKFold

    unique_subjects = np.unique(dataset.subjects)
    n_splits = min(cfg.cv_splits, len(unique_subjects))
    if n_splits < 2:
        raise ValueError(f"Need at least 2 subjects for GroupKFold, got {len(unique_subjects)}.")

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(dataset.epochs_uv, dataset.labels, groups=dataset.subjects))
    assert_disjoint_subject_splits(dataset.subjects, splits)

    extractor = SpatialERPFeatureExtractor(
        FeatureConfig(
            sample_rate_hz=cfg.target_sample_rate_hz,
            tmin_sec=cfg.epoch.tmin_sec,
            roi_channels=cfg.roi_channels,
            channel_names=ALL_CHANNELS,
        )
    )
    X_feat = extractor.transform_batch(dataset.epochs_uv)
    X_eeg = dataset.epochs_uv[:, :, list(EEG_INDICES)]

    results: dict[str, list[dict[str, float]]] = {
        "erp_welch_lr": [],
        "xdawn_riemann_lr": [],
    }
    if run_eegnet:
        results["eegnet"] = []

    oof_probs: dict[str, np.ndarray] = {
        k: np.zeros(len(dataset.labels), dtype=np.float64) for k in results
    }
    onnx_parity: dict[str, float] | None = None
    best_norm_stats: dict[str, Any] | None = None
    last_lr_artifact = None

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        y_tr, y_te = dataset.labels[tr_idx], dataset.labels[te_idx]

        p_lr, lr_model = _fit_predict_erp_lr(
            X_feat[tr_idx], y_tr, X_feat[te_idx], seed=cfg.random_seed + fold_idx
        )
        results["erp_welch_lr"].append(compute_metrics(y_te, p_lr))
        oof_probs["erp_welch_lr"][te_idx] = p_lr
        last_lr_artifact = lr_model

        p_riem, _ = _fit_predict_riemann(
            X_eeg[tr_idx], y_tr, X_eeg[te_idx], seed=cfg.random_seed + fold_idx
        )
        results["xdawn_riemann_lr"].append(compute_metrics(y_te, p_riem))
        oof_probs["xdawn_riemann_lr"][te_idx] = p_riem

        if run_eegnet:
            export_path = onnx_out_path if fold_idx == 0 else None
            p_nn, parity, norm_stats = _fit_predict_eegnet(
                X_eeg[tr_idx],
                y_tr,
                X_eeg[te_idx],
                epochs=eegnet_epochs,
                batch_size=eegnet_batch_size,
                seed=cfg.random_seed + fold_idx,
                export_onnx_path=export_path,
            )
            results["eegnet"].append(compute_metrics(y_te, p_nn))
            oof_probs["eegnet"][te_idx] = p_nn
            if parity is not None:
                onnx_parity = parity
                best_norm_stats = norm_stats

    if best_norm_stats is not None and onnx_out_path is not None:
        meta_path = onnx_out_path.parent / "eegnet_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "dataset": dataset.dataset_name,
                    "mode": dataset.mode,
                    "n_channels": len(EEG_INDICES),
                    "n_samples": int(X_eeg.shape[1]),
                    "sample_rate_hz": cfg.target_sample_rate_hz,
                    "norm_mean": best_norm_stats["mean"],
                    "norm_std": best_norm_stats["std"],
                    "onnx_parity": onnx_parity,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if last_lr_artifact is not None and onnx_out_path is not None:
        import joblib

        lr_path = onnx_out_path.parent / "erp_welch_lr.joblib"
        lr_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": last_lr_artifact, "feature_names": extractor.feature_names},
            lr_path,
        )

    summary = {
        name: {
            "per_fold": fold_list,
            "aggregate": _aggregate_fold_metrics(fold_list),
            "pooled": compute_metrics(dataset.labels, oof_probs[name]),
        }
        for name, fold_list in results.items()
    }
    return {
        "mode": dataset.mode,
        "n_splits": n_splits,
        "n_trials": len(dataset.labels),
        "n_rare_target": int(np.sum(dataset.labels == 1)),
        "n_frequent_nontarget": int(np.sum(dataset.labels == 0)),
        "n_subjects_loaded": dataset.n_subjects_loaded,
        "n_subjects_failed": dataset.n_subjects_failed,
        "models": summary,
        "onnx_parity": onnx_parity,
        "eegnet_norm_stats_saved": best_norm_stats is not None,
    }


def benchmark_streaming_latency(
    cfg: PipelineConfig,
    onnx_path: Path | None = None,
    chunk_sizes_samples: tuple[int, ...] = (5, 13, 25),  # ~10, 26, 50 ms @ 500 Hz
) -> list[dict[str, Any]]:
    """Measure per-stage streaming p50/p95/p99 latency (ms) across chunk sizes."""
    raw_uv, events = make_synthetic_p300_recording(
        n_trials=40, sample_rate_hz=cfg.sample_rate_hz, seed=999, include_artifacts=False
    )
    ort_session = None
    if onnx_path is not None and onnx_path.exists():
        import onnxruntime as ort

        ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    rows: list[dict[str, Any]] = []
    for chunk_size in chunk_sizes_samples:
        proc = CausalPreprocessor(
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
        ring = EpochRingBuffer(
            n_channels=len(ALL_CHANNELS),
            sample_rate_hz=cfg.sample_rate_hz,
            tmin_sec=cfg.epoch.tmin_sec,
            tmax_sec=cfg.epoch.tmax_sec,
            baseline_sec=cfg.epoch.baseline_sec,
            target_sample_rate_hz=cfg.target_sample_rate_hz,
        )

        filter_ms: list[float] = []
        epoch_ms: list[float] = []
        infer_ms: list[float] = []
        ev_ptr = 0

        for start in range(0, len(raw_uv), chunk_size):
            end = min(start + chunk_size, len(raw_uv))
            chunk_events = []
            while ev_ptr < len(events) and events[ev_ptr].sample_idx < end:
                chunk_events.append(events[ev_ptr])
                ev_ptr += 1

            t0 = time.perf_counter()
            res = proc.process_chunk(raw_uv[start:end])
            t1 = time.perf_counter()
            emitted = ring.push_chunk(res.data, res.artifact_mask, start, chunk_events)
            t2 = time.perf_counter()
            filter_ms.append((t1 - t0) * 1000.0)
            epoch_ms.append((t2 - t1) * 1000.0)

            if ort_session is not None and emitted:
                for ep in emitted:
                    eeg_in = epochs_to_eegnet_tensor(ep.data_uv[None, :, list(EEG_INDICES)])
                    ti0 = time.perf_counter()
                    ort_session.run(["logit"], {"eeg_epoch": eeg_in})
                    ti1 = time.perf_counter()
                    infer_ms.append((ti1 - ti0) * 1000.0)

        def _pct(vals: list[float]) -> dict[str, float] | None:
            if not vals:
                return None
            a = np.asarray(vals, dtype=np.float64)
            return {
                "p50_ms": float(np.percentile(a, 50)),
                "p95_ms": float(np.percentile(a, 95)),
                "p99_ms": float(np.percentile(a, 99)),
                "n": len(a),
            }

        rows.append(
            {
                "chunk_size_samples": int(chunk_size),
                "chunk_duration_ms": float(chunk_size / cfg.sample_rate_hz * 1000.0),
                "filter": _pct(filter_ms),
                "epoch": _pct(epoch_ms),
                "onnx_infer": _pct(infer_ms),
            }
        )
    return rows


def format_markdown_report(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# CausalEEG Benchmark Report ({payload['dataset']})",
        "",
        f"- **Subjects loaded / failed:** {payload['causal']['n_subjects_loaded']} / {payload['causal']['n_subjects_failed']}",
        (
            f"- **Trials (post-artifact gate):** {payload['causal']['n_trials']} "
            f"(Rare_Target: {payload['causal']['n_rare_target']}, "
            f"Frequent: {payload['causal']['n_frequent_nontarget']})"
        ),
        f"- **Validation:** {payload['causal']['n_splits']}-fold subject-wise `GroupKFold`",
        "",
        "## Decoder Comparison (Strictly Causal `sosfilt`)",
        "",
        "| Model | Balanced Acc | ROC-AUC | PR-AUC | Brier | ECE |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model_name, data in payload["causal"]["models"].items():
        agg = data["aggregate"]
        ece_str = (
            f"{agg['ece']['mean']:.4f} ± {agg['ece']['std']:.4f}"
            if "ece" in agg
            else "n/a"
        )
        lines.append(
            f"| `{model_name}` | "
            f"{agg['balanced_accuracy']['mean']:.4f} ± {agg['balanced_accuracy']['std']:.4f} | "
            f"{agg['roc_auc']['mean']:.4f} ± {agg['roc_auc']['std']:.4f} | "
            f"{agg['pr_auc']['mean']:.4f} ± {agg['pr_auc']['std']:.4f} | "
            f"{agg['brier_score']['mean']:.4f} ± {agg['brier_score']['std']:.4f} | "
            f"{ece_str} |"
        )

    if payload.get("noncausal") is not None:
        nc_trials = payload["noncausal"]["n_trials"]
        c_trials = payload["causal"]["n_trials"]
        lines.extend(
            [
                "",
                "## Causal (`sosfilt`) vs. Non-Causal (`sosfiltfilt`) Ablation",
                "",
                f"_Trial counts post-artifact gate: causal={c_trials}, non-causal={nc_trials}._",
                "",
                "| Model | Causal BalAcc | Non-Causal BalAcc | Δ (Non-Causal - Causal) | Causal ROC-AUC | Non-Causal ROC-AUC |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for model_name, c_data in payload["causal"]["models"].items():
            nc_data = payload["noncausal"]["models"].get(model_name)
            if nc_data is None:
                continue
            c_ba = c_data["aggregate"]["balanced_accuracy"]["mean"]
            nc_ba = nc_data["aggregate"]["balanced_accuracy"]["mean"]
            c_auc = c_data["aggregate"]["roc_auc"]["mean"]
            nc_auc = nc_data["aggregate"]["roc_auc"]["mean"]
            lines.append(
                f"| `{model_name}` | {c_ba:.4f} | {nc_ba:.4f} | {nc_ba - c_ba:+.4f} | {c_auc:.4f} | {nc_auc:.4f} |"
            )

    if payload["causal"].get("onnx_parity") is not None:
        p = payload["causal"]["onnx_parity"]
        lines.extend(
            [
                "",
                "## PyTorch vs. ONNX Runtime Parity",
                "",
                f"- `max_abs_diff`: `{p['max_abs_diff']:.2e}`",
                f"- `mean_abs_diff`: `{p['mean_abs_diff']:.2e}`",
            ]
        )

    if payload.get("latency"):
        lines.extend(
            [
                "",
                "## Per-Stage Streaming Latency (ms)",
                "",
                "| Chunk (samples / ms) | Filter p50 / p95 / p99 | Epoch p50 / p95 / p99 | ONNX Infer p50 / p95 / p99 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for row in payload["latency"]:
            def _fmt(d: dict[str, float] | None) -> str:
                if not d:
                    return "n/a"
                return f"{d['p50_ms']:.3f} / {d['p95_ms']:.3f} / {d['p99_ms']:.3f}"

            lines.append(
                f"| {row['chunk_size_samples']} / {row['chunk_duration_ms']:.1f} ms | "
                f"{_fmt(row['filter'])} | {_fmt(row['epoch'])} | {_fmt(row['onnx_infer'])} |"
            )

    if payload.get("failed_subjects"):
        lines.extend(
            [
                "",
                "## Skipped / Failed Subjects",
                "",
                *[f"- `{item['subject']}`: {item['error']}" for item in payload["failed_subjects"]],
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="CausalEEG Phase 2 benchmark suite")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--n-subjects", type=int, default=10)
    parser.add_argument("--trials-per-subject", type=int, default=80)
    parser.add_argument("--eegnet-epochs", type=int, default=12)
    parser.add_argument("--eegnet-batch-size", type=int, default=128)
    parser.add_argument("--skip-eegnet", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = args.artifacts_dir / "eegnet.onnx" if not args.skip_eegnet else None

    modes: tuple[str, ...] = ("causal",) if args.skip_ablation else ("causal", "noncausal")
    logger.info("Loading dataset modes=%s in a single pass per subject...", modes)
    datasets = load_datasets(
        cfg,
        modes=modes,
        data_root=args.data_root,
        max_subjects=args.max_subjects,
        synthetic=args.synthetic,
        n_synthetic_subjects=args.n_subjects,
        trials_per_subject=args.trials_per_subject,
    )
    causal_ds = datasets["causal"]
    logger.info("Evaluating decoders on causal pipeline (%d trials, %d subjects)...", len(causal_ds.labels), causal_ds.n_subjects_loaded)
    causal_res = _evaluate_suite(
        causal_ds,
        cfg,
        eegnet_epochs=args.eegnet_epochs,
        eegnet_batch_size=args.eegnet_batch_size,
        run_eegnet=not args.skip_eegnet,
        onnx_out_path=onnx_path,
    )

    noncausal_res = None
    if not args.skip_ablation:
        nc_ds = datasets["noncausal"]
        logger.info("Evaluating decoders on non-causal (sosfiltfilt) ablation (%d trials)...", len(nc_ds.labels))
        noncausal_res = _evaluate_suite(
            nc_ds,
            cfg,
            eegnet_epochs=args.eegnet_epochs,
            eegnet_batch_size=args.eegnet_batch_size,
            run_eegnet=not args.skip_eegnet,
            onnx_out_path=None,
        )

    logger.info("Profiling streaming per-stage latency...")
    latency = benchmark_streaming_latency(cfg, onnx_path=onnx_path)

    payload: dict[str, Any] = {
        "dataset": causal_ds.dataset_name,
        "failed_subjects": causal_ds.failed_subjects,
        "causal": causal_res,
        "noncausal": noncausal_res,
        "latency": latency,
    }
    json_path = args.output_dir / "results.json"
    md_path = args.output_dir / "BENCHMARK.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown_report(payload), encoding="utf-8")
    logger.info("Wrote %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
