"""Leakage prevention tests (Prompt v2.3 Section 9).

Phase 1 implements:
- Test 1: Causal invariance of all 12 stationary features.
- Test 4 (clipper part): TrainOnlyClipper fits strictly on training window (percentile & MAD).

Phase 2 will append Tests 2, 3, 4 (full pipeline/scaler/calibration), 6a, and 17.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FEATURES_12
from src.data_loader import generate_synthetic_btc
from src.features import TrainOnlyClipper, build_features


def test_01_feature_causal_invariance() -> None:
    """Test 1: Perturbing prices and volumes strictly after t does not alter features <= t."""
    df_base = generate_synthetic_btc(start_date="2020-01-01", end_date="2022-01-01", seed=123)
    df_pert = df_base.copy()

    cutoff_pos = 400
    # Drastically perturb everything strictly after cutoff_pos (t+1 .. end)
    df_pert.iloc[cutoff_pos + 1 :, df_pert.columns.get_loc("open")] *= 7.5
    df_pert.iloc[cutoff_pos + 1 :, df_pert.columns.get_loc("high")] *= 9.0
    df_pert.iloc[cutoff_pos + 1 :, df_pert.columns.get_loc("low")] *= 0.2
    df_pert.iloc[cutoff_pos + 1 :, df_pert.columns.get_loc("close")] *= 5.3
    df_pert.iloc[cutoff_pos + 1 :, df_pert.columns.get_loc("volume")] *= 12.0
    df_pert.iloc[cutoff_pos + 1 :, df_pert.columns.get_loc("taker_buy_base_asset_volume")] *= 0.1

    f_base = build_features(df_base)
    f_pert = build_features(df_pert)

    assert tuple(f_base.columns) == FEATURES_12
    assert len(FEATURES_12) == 12

    np.testing.assert_allclose(
        f_base.iloc[: cutoff_pos + 1].to_numpy(dtype=np.float64),
        f_pert.iloc[: cutoff_pos + 1].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )


def test_04_part1_train_only_clipper_isolation() -> None:
    """Test 4 (clipper part): TrainOnlyClipper bounds match train only, not full/test data."""
    rng = np.random.default_rng(7)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(300, 3))
    x_test = rng.normal(loc=0.0, scale=10.0, size=(100, 3)) + 50.0  # extreme regime shift
    x_full = np.vstack([x_train, x_test])

    # Percentile mode
    clip_pct = TrainOnlyClipper(method="percentile", lower_pct=0.01, upper_pct=0.99).fit(x_train)
    np.testing.assert_allclose(clip_pct.lower_bounds_, np.quantile(x_train, 0.01, axis=0))
    np.testing.assert_allclose(clip_pct.upper_bounds_, np.quantile(x_train, 0.99, axis=0))
    assert not np.allclose(clip_pct.upper_bounds_, np.quantile(x_full, 0.99, axis=0))
    assert not np.allclose(clip_pct.upper_bounds_, np.quantile(x_test, 0.99, axis=0))

    x_test_clipped = clip_pct.transform(x_test)
    assert np.all(x_test_clipped <= clip_pct.upper_bounds_ + 1e-12)
    assert np.all(x_test_clipped >= clip_pct.lower_bounds_ - 1e-12)

    # MAD mode including a constant column (MAD == 0 safeguard)
    x_mad = np.column_stack([x_train[:, 0], np.full(len(x_train), 3.14)])
    clip_mad = TrainOnlyClipper(method="mad", mad_k=5.0).fit(x_mad)
    med0 = np.median(x_mad[:, 0])
    mad0 = np.median(np.abs(x_mad[:, 0] - med0))
    np.testing.assert_allclose(clip_mad.lower_bounds_[0], med0 - 5.0 * 1.4826 * mad0)
    np.testing.assert_allclose(clip_mad.upper_bounds_[0], med0 + 5.0 * 1.4826 * mad0)
    # Constant column must not collapse or produce NaN
    assert np.isneginf(clip_mad.lower_bounds_[1])
    assert np.isposinf(clip_mad.upper_bounds_[1])
    transformed_const = clip_mad.transform(np.array([[100.0, 9.99]]))
    assert np.isfinite(transformed_const).all()
    assert transformed_const[0, 1] == 9.99
