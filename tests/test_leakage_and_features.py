"""Tests for spatial feature extraction, anti-leakage guards, and GroupKFold integrity."""

from __future__ import annotations

import numpy as np
import pytest

from causal_eeg.constants import ALL_CHANNELS, FORBIDDEN_FEATURE_COLUMNS
from causal_eeg.features import (
    FeatureConfig,
    SpatialERPFeatureExtractor,
    assert_disjoint_subject_splits,
    assert_no_forbidden_features,
)


def test_feature_names_exclude_forbidden_columns() -> None:
    extractor = SpatialERPFeatureExtractor()
    assert_no_forbidden_features(extractor.feature_names)
    assert extractor.n_features > 0
    # Spatial topography must be preserved: Pz and Fz appear independently.
    assert any("erp_Pz_p3_mean" == n for n in extractor.feature_names)
    assert any("erp_Fz_p3_mean" == n for n in extractor.feature_names)
    assert "erp_Pz_minus_Fz_p3_mean" in extractor.feature_names


@pytest.mark.parametrize("bad_col", sorted(FORBIDDEN_FEATURE_COLUMNS))
def test_assert_no_forbidden_features_catches_leakage(bad_col: str) -> None:
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_no_forbidden_features(["erp_Pz_p3_mean", bad_col])


def test_feature_extractor_preserves_spatial_contrast() -> None:
    extractor = SpatialERPFeatureExtractor(FeatureConfig(sample_rate_hz=250.0, tmin_sec=-0.2))
    epochs = np.zeros((2, 250, len(ALL_CHANNELS)), dtype=np.float64)
    pz_idx = ALL_CHANNELS.index("Pz")
    fz_idx = ALL_CHANNELS.index("Fz")

    # Trial 0 has +10 uV P300 at Pz only (0.25-0.50 s -> indices 112..175 at 250 Hz).
    epochs[0, 112:176, pz_idx] = 10.0
    # Trial 1 has +10 uV at Fz only.
    epochs[1, 112:176, fz_idx] = 10.0

    X = extractor.transform_batch(epochs)
    assert X.shape == (2, extractor.n_features)
    assert np.isfinite(X).all()

    contrast_idx = extractor.feature_names.index("erp_Pz_minus_Fz_p3_mean")
    assert X[0, contrast_idx] > 9.0
    assert X[1, contrast_idx] < -9.0


def test_disjoint_subject_splits_validator() -> None:
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    good_splits = [(np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7]))]
    assert_disjoint_subject_splits(groups, good_splits)

    bad_splits = [(np.array([0, 1, 2, 4]), np.array([3, 5, 6, 7]))]
    with pytest.raises(ValueError, match="Subject leakage detected"):
        assert_disjoint_subject_splits(groups, bad_splits)
