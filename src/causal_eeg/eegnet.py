"""Compact EEGNet (Lawhern et al., 2018) for 29-channel P300 decoding + ONNX export."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EEGNetConfig:
    n_channels: int = 29
    n_samples: int = 250  # 1.0 s at 250 Hz
    f1: int = 8
    depth_multiplier: int = 2
    f2: int = 16
    temporal_kernel: int = 64  # ~256 ms at 250 Hz
    separable_kernel: int = 16
    pool1: int = 4
    pool2: int = 8
    dropout: float = 0.25


def build_eegnet(config: EEGNetConfig | None = None):
    """Build a compact PyTorch EEGNet module returning a single logit per epoch.

    Input shape: ``(batch, 1, n_channels, n_samples)`` in float32.
    Output shape: ``(batch,)`` raw logit for ``Rare_Target`` (label 1).
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError(
            "EEGNet requires the 'dl' extra: pip install -e '.[dl]'"
        ) from exc

    cfg = config or EEGNetConfig()

    class CompactEEGNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = cfg

            # Block 1: Temporal convolution + Depthwise spatial filter.
            pad_t = cfg.temporal_kernel // 2
            self.conv_temporal = nn.Conv2d(
                1,
                cfg.f1,
                kernel_size=(1, cfg.temporal_kernel),
                padding=(0, pad_t),
                bias=False,
            )
            self.bn1 = nn.BatchNorm2d(cfg.f1)
            self.conv_depthwise = nn.Conv2d(
                cfg.f1,
                cfg.f1 * cfg.depth_multiplier,
                kernel_size=(cfg.n_channels, 1),
                groups=cfg.f1,
                bias=False,
            )
            self.bn2 = nn.BatchNorm2d(cfg.f1 * cfg.depth_multiplier)
            self.act1 = nn.ELU()
            self.pool1 = nn.AvgPool2d(kernel_size=(1, cfg.pool1))
            self.drop1 = nn.Dropout(p=cfg.dropout)

            # Block 2: Separable convolution (depthwise temporal + pointwise).
            pad_s = cfg.separable_kernel // 2
            self.conv_sep_depth = nn.Conv2d(
                cfg.f1 * cfg.depth_multiplier,
                cfg.f1 * cfg.depth_multiplier,
                kernel_size=(1, cfg.separable_kernel),
                padding=(0, pad_s),
                groups=cfg.f1 * cfg.depth_multiplier,
                bias=False,
            )
            self.conv_sep_point = nn.Conv2d(
                cfg.f1 * cfg.depth_multiplier,
                cfg.f2,
                kernel_size=(1, 1),
                bias=False,
            )
            self.bn3 = nn.BatchNorm2d(cfg.f2)
            self.act2 = nn.ELU()
            self.pool2 = nn.AvgPool2d(kernel_size=(1, cfg.pool2))
            self.drop2 = nn.Dropout(p=cfg.dropout)

            with torch.no_grad():
                dummy = torch.zeros(1, 1, cfg.n_channels, cfg.n_samples)
                flat_dim = self._forward_features(dummy).shape[1]

            self.classifier = nn.Linear(flat_dim, 1)

        def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv_temporal(x)
            x = self.bn1(x)
            x = self.conv_depthwise(x)
            x = self.bn2(x)
            x = self.act1(x)
            x = self.pool1(x)
            x = self.drop1(x)

            x = self.conv_sep_depth(x)
            x = self.conv_sep_point(x)
            x = self.bn3(x)
            x = self.act2(x)
            x = self.pool2(x)
            x = self.drop2(x)
            return torch.flatten(x, start_dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feats = self._forward_features(x)
            return self.classifier(feats).squeeze(-1)

    return CompactEEGNet()


def epochs_to_eegnet_tensor(epochs_eeg_uv: np.ndarray) -> np.ndarray:
    """Convert ``(n_epochs, n_samples, n_channels)`` to ``(n_epochs, 1, n_channels, n_samples)``.

    Applies no cross-trial statistics; caller is responsible for z-scoring using
    training-fold mean/std only (preventing validation/test leakage).
    """
    arr = np.asarray(epochs_eeg_uv, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (n_epochs, n_samples, n_channels), got {arr.shape}")
    return np.ascontiguousarray(np.transpose(arr, (0, 2, 1))[:, None, :, :])


def export_eegnet_to_onnx(
    model,
    onnx_path: str | Path,
    sample_input: np.ndarray | None = None,
    opset_version: int = 17,
) -> dict[str, float]:
    """Export a trained PyTorch EEGNet to ONNX and verify numerical parity.

    Returns a dictionary containing ``max_abs_diff`` and ``mean_abs_diff`` between
    PyTorch and ONNX Runtime logits on the verification batch.
    """
    try:
        import onnxruntime as ort
        import torch
    except ImportError as exc:
        raise ImportError(
            "ONNX export/verification requires the 'dl' extra: pip install -e '.[dl]'"
        ) from exc

    import copy

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    if sample_input is None:
        cfg = model.config
        rng = np.random.default_rng(0)
        sample_input = rng.normal(
            0.0, 1.0, size=(8, 1, cfg.n_channels, cfg.n_samples)
        ).astype(np.float32)
    else:
        sample_input = np.asarray(sample_input, dtype=np.float32)

    # Export and verify on CPU FP32 so numerical parity reflects graph conversion
    # directly rather than CUDA TF32 vs. CPU FP32 matmul rounding.
    cpu_model = copy.deepcopy(model).cpu().eval()
    dummy_t = torch.from_numpy(sample_input[:1])
    export_kwargs: dict[str, object] = {
        "input_names": ["eeg_epoch"],
        "output_names": ["logit"],
        "dynamic_axes": {"eeg_epoch": {0: "batch"}, "logit": {0: "batch"}},
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(cpu_model, dummy_t, str(out_path), **export_kwargs)

    with torch.no_grad():
        torch_logits = cpu_model(torch.from_numpy(sample_input)).numpy()

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(["logit"], {"eeg_epoch": sample_input})[0]

    abs_diff = np.abs(torch_logits - ort_logits)
    return {
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    x_clip = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))
