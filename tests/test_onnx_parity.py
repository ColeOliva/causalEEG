"""PyTorch-vs-ONNX numerical parity test for compact EEGNet (skipped if dl extra missing)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_eegnet_onnx_numerical_parity(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from causal_eeg.eegnet import EEGNetConfig, build_eegnet, export_eegnet_to_onnx

    cfg = EEGNetConfig(n_channels=29, n_samples=250)
    model = build_eegnet(cfg)
    rng = np.random.default_rng(123)
    batch = rng.normal(0.0, 1.0, size=(16, 1, 29, 250)).astype(np.float32)

    onnx_path = tmp_path / "eegnet.onnx"
    parity = export_eegnet_to_onnx(model, onnx_path, sample_input=batch)

    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0
    assert parity["max_abs_diff"] < 1e-4
    assert parity["mean_abs_diff"] < 1e-5
