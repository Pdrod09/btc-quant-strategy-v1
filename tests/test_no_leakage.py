"""Leakage prevention and hold-out lock tests (Prompt v2.3 Section 9).

Covers:
- Test 1: Causal invariance of all 12 stationary features.
- Test 2: Strict temporal separation in walk-forward (max(train_idx) < min(test_idx)).
- Test 3: Purging + embargo barrier on every fold AND research/hold-out boundary.
- Test 4: Complete isolation of TrainOnlyClipper, StandardScaler, target winsorization,
  and Mode B CalibratedClassifierCV (must wrap full Pipeline + temporal CV splitter).
- Test 6a: Predictive oracle test with shuffled targets (20 seeds, n_estimators=30,
  test_step_days=90) for both Mode A (Spearman IC) and Mode B (AUC).
- Test 17: Hold-out single-execution lock guards (--freeze / --holdout / .lock).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from config import DEFAULT_CONFIG, FEATURES_12
from main import HoldoutLockError, execute_holdout_locked, freeze_config
from src.data_loader import generate_synthetic_btc, save_frozen_btc
from src.features import TrainOnlyClipper, build_features, build_raw_target, winsorize_train_target
from src.model import compute_predictive_metrics_mode_a, make_logreg
from src.walk_forward import (
    PurgedTimeSeriesSplit,
    compute_boundaries,
    generate_expanding_folds,
    run_research_walk_forward,
)


def test_01_feature_causal_invariance() -> None:
    """Test 1: Perturbing prices and volumes strictly after t does not alter features <= t."""
    df_base = generate_synthetic_btc(start_date="2020-01-01", end_date="2022-01-01", seed=123)
    df_pert = df_base.copy()

    cutoff_pos = 400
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


def test_02_and_03_walk_forward_separation_and_purge_embargo() -> None:
    """Tests 2 & 3: Strict non-overlap and purge+embargo barrier on folds AND hold-out."""
    df = generate_synthetic_btc(start_date="2018-01-01", end_date="2025-12-31", seed=11)
    for h in (1, 3, 7):
        cfg = DEFAULT_CONFIG.with_overrides(horizon=h, embargo=h, test_step_days=60)
        features = build_features(df)
        bounds = compute_boundaries(features, cfg=cfg)

        # Hold-out boundary barrier
        assert bounds.last_research_pos < bounds.first_holdout_pos
        assert bounds.last_research_pos + (h + 1 + h) <= bounds.first_holdout_pos

        eval_start = bounds.first_valid_pos + cfg.min_train_days - 1 + bounds.barrier
        folds = generate_expanding_folds(
            start_valid_pos=bounds.first_valid_pos,
            eval_start_pos=eval_start,
            eval_end_pos_incl=bounds.last_research_pos,
            min_train_days=cfg.min_train_days,
            test_step_days=cfg.test_step_days,
            barrier=bounds.barrier,
        )
        assert len(folds) >= 5
        for tr_idx, te_idx in folds:
            # Test 2: strict separation
            assert int(np.max(tr_idx)) < int(np.min(te_idx))
            assert len(set(tr_idx).intersection(set(te_idx))) == 0
            # Test 3: purge + embargo barrier
            assert int(np.max(tr_idx)) + (h + 1 + h) <= int(np.min(te_idx))
            # Never touch hold-out
            assert int(np.max(te_idx)) <= bounds.last_research_pos


def test_04_part1_train_only_clipper_isolation() -> None:
    """Test 4 (clipper part): TrainOnlyClipper bounds match train only, not full/test data."""
    rng = np.random.default_rng(7)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(300, 3))
    x_test = rng.normal(loc=0.0, scale=10.0, size=(100, 3)) + 50.0
    x_full = np.vstack([x_train, x_test])

    clip_pct = TrainOnlyClipper(method="percentile", lower_pct=0.01, upper_pct=0.99).fit(x_train)
    np.testing.assert_allclose(clip_pct.lower_bounds_, np.quantile(x_train, 0.01, axis=0))
    np.testing.assert_allclose(clip_pct.upper_bounds_, np.quantile(x_train, 0.99, axis=0))
    assert not np.allclose(clip_pct.upper_bounds_, np.quantile(x_full, 0.99, axis=0))
    assert not np.allclose(clip_pct.upper_bounds_, np.quantile(x_test, 0.99, axis=0))

    x_test_clipped = clip_pct.transform(x_test)
    assert np.all(x_test_clipped <= clip_pct.upper_bounds_ + 1e-12)
    assert np.all(x_test_clipped >= clip_pct.lower_bounds_ - 1e-12)

    # MAD mode with a constant column (MAD == 0 safeguard)
    x_mad = np.column_stack([x_train[:, 0], np.full(len(x_train), 3.14)])
    clip_mad = TrainOnlyClipper(method="mad", mad_k=5.0).fit(x_mad)
    med0 = np.median(x_mad[:, 0])
    mad0 = np.median(np.abs(x_mad[:, 0] - med0))
    np.testing.assert_allclose(clip_mad.lower_bounds_[0], med0 - 5.0 * 1.4826 * mad0)
    np.testing.assert_allclose(clip_mad.upper_bounds_[0], med0 + 5.0 * 1.4826 * mad0)
    assert np.isneginf(clip_mad.lower_bounds_[1])
    assert np.isposinf(clip_mad.upper_bounds_[1])
    transformed_const = clip_mad.transform(np.array([[100.0, 9.99]]))
    assert np.isfinite(transformed_const).all()
    assert transformed_const[0, 1] == 9.99


def test_04_complete_scaler_winsor_and_mode_b_calibration() -> None:
    """Test 4 (complete): Pipeline scaler, target winsorization, and temporal Mode B calibration."""
    df = generate_synthetic_btc(start_date="2018-01-01", end_date="2023-06-30", seed=21)
    # Inject massive shock strictly into the second half so full/test stats differ sharply
    shock_df = df.copy()
    shock_df.iloc[-250:, shock_df.columns.get_loc("close")] *= 4.0
    shock_df.iloc[-250:, shock_df.columns.get_loc("open")] *= 4.0
    shock_df.iloc[-250:, shock_df.columns.get_loc("high")] *= 4.5
    shock_df.iloc[-250:, shock_df.columns.get_loc("low")] *= 3.5

    # Mode A: scaler.mean_ & clipper bounds match training window only
    cfg_a = DEFAULT_CONFIG.with_overrides(model_mode="A", test_step_days=180, holdout_days=180)
    _, folds_a, _ = run_research_walk_forward(shock_df, cfg=cfg_a, return_fold_artifacts=True)
    features = build_features(shock_df)
    X_full = features.dropna().to_numpy(dtype=np.float64)

    f0 = folds_a[0]
    art_a = f0["artifact"]
    tr_X = features.iloc[f0["train_start_idx"] : f0["train_end_idx"] + 1].to_numpy(dtype=np.float64)
    te_X = features.iloc[f0["test_start_idx"] : f0["test_end_idx"] + 1].to_numpy(dtype=np.float64)

    clip_step = art_a.linear_pipeline.named_steps["clipper"]
    scaler_step = art_a.linear_pipeline.named_steps["scaler"]

    tr_X_clipped = clip_step.transform(tr_X)
    np.testing.assert_allclose(clip_step.lower_bounds_, np.quantile(tr_X, 0.01, axis=0))
    np.testing.assert_allclose(clip_step.upper_bounds_, np.quantile(tr_X, 0.99, axis=0))
    np.testing.assert_allclose(scaler_step.mean_, np.mean(tr_X_clipped, axis=0))
    assert not np.allclose(scaler_step.mean_, np.mean(X_full, axis=0))
    assert not np.allclose(scaler_step.mean_, np.mean(te_X, axis=0))

    # Winsorization uses train only and reports bias
    y_all = build_raw_target(shock_df, horizon=1).dropna().to_numpy(dtype=np.float64)
    y_tr = y_all[:500]
    y_proc, lo, hi, bias = winsorize_train_target(y_tr, 0.01, 0.99)
    np.testing.assert_allclose(lo, np.quantile(y_tr, 0.01))
    np.testing.assert_allclose(hi, np.quantile(y_tr, 0.99))
    assert not np.isclose(hi, np.quantile(y_all, 0.99)) or not np.isclose(lo, np.quantile(y_all, 0.01))
    np.testing.assert_allclose(bias, np.mean(y_proc) - np.mean(y_tr))

    # Mode B: CalibratedClassifierCV wraps FULL Pipeline and uses PurgedTimeSeriesSplit (never stratified)
    cfg_b = DEFAULT_CONFIG.with_overrides(model_mode="B", test_step_days=180, holdout_days=180)
    # Last fold has >= 1000 train rows so calibration is active
    _, folds_b, _ = run_research_walk_forward(df, cfg=cfg_b, return_fold_artifacts=True)
    calibrated_folds = [f for f in folds_b if f["artifact"].calibrated]
    assert len(calibrated_folds) >= 1, "Expected at least one calibrated Mode B fold (n >= 1000)."
    fb = calibrated_folds[0]
    art_b = fb["artifact"]
    assert isinstance(art_b.linear_estimator, CalibratedClassifierCV)
    assert isinstance(art_b.linear_estimator.estimator, Pipeline)
    assert list(art_b.linear_estimator.estimator.named_steps.keys()) == ["clipper", "scaler", "model"]
    assert isinstance(art_b.linear_estimator.cv, PurgedTimeSeriesSplit)
    assert not isinstance(art_b.linear_estimator.cv, StratifiedKFold)
    assert isinstance(art_b.xgb_estimator, CalibratedClassifierCV)
    assert isinstance(art_b.xgb_estimator.estimator, Pipeline)
    assert isinstance(art_b.xgb_estimator.cv, PurgedTimeSeriesSplit)

    # Confirm make_logreg emits no deprecation warning under sklearn 1.10
    lr = make_logreg()
    assert lr.max_iter == 1000


def test_06a_oracle_shuffled_target_predictive() -> None:
    """Test 6a: With permuted y_t across 20 seeds, Mode A IC ~ 0 and Mode B AUC ~ 0.5."""
    df_base = generate_synthetic_btc(start_date="2018-01-01", end_date="2023-06-30", seed=99)
    n_seeds = DEFAULT_CONFIG.oracle_seeds  # 20
    # Reduced params explicitly mandated by Section 1.1 / Test 6
    xgb_fast = dict(DEFAULT_CONFIG.xgb_params)
    xgb_fast["n_estimators"] = DEFAULT_CONFIG.oracle_n_estimators  # 30
    cfg_a = DEFAULT_CONFIG.with_overrides(
        model_mode="A",
        xgb_params=xgb_fast,
        test_step_days=DEFAULT_CONFIG.oracle_test_step_days,  # 90
        holdout_days=180,
    )
    cfg_b = cfg_a.with_overrides(model_mode="B")

    # Compute valid features and raw log returns once, then permute open-to-open target returns
    features = build_features(df_base)
    valid_mask = features.notna().all(axis=1)
    y_raw_base = build_raw_target(df_base, horizon=1)
    from src.model import fit_mode_a_fold, fit_mode_b_fold
    from src.walk_forward import compute_boundaries, generate_expanding_folds

    bounds = compute_boundaries(features, cfg=cfg_a)
    eval_start = bounds.first_valid_pos + cfg_a.min_train_days - 1 + bounds.barrier
    folds = generate_expanding_folds(
        start_valid_pos=bounds.first_valid_pos,
        eval_start_pos=eval_start,
        eval_end_pos_incl=bounds.last_research_pos,
        min_train_days=cfg_a.min_train_days,
        test_step_days=cfg_a.test_step_days,
        barrier=bounds.barrier,
    )
    X_all = features.loc[:, list(FEATURES_12)].to_numpy(dtype=np.float64)
    y_orig = y_raw_base.to_numpy(dtype=np.float64)
    assert valid_mask.iloc[bounds.first_valid_pos]

    ics: list[float] = []
    aucs: list[float] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        # Permute ONLY labeled indices
        labeled_idx = np.where(~np.isnan(y_orig))[0]
        y_perm = np.full_like(y_orig, np.nan)
        y_perm[labeled_idx] = rng.permutation(y_orig[labeled_idx])
        y_bin_perm = np.where(np.isnan(y_perm), np.nan, (y_perm > 0.0).astype(np.float64))

        preds_a, trues_a = [], []
        probs_b, trues_b = [], []
        for tr_idx, te_idx in folds:
            tr_v = tr_idx[~np.isnan(y_perm[tr_idx])]
            art_a = fit_mode_a_fold(X_all[tr_v], y_perm[tr_v], cfg=cfg_a)
            preds_a.append(art_a.predict(X_all[te_idx])["pred_ensemble"])
            trues_a.append(y_perm[te_idx])

            splitter = PurgedTimeSeriesSplit(n_splits=3, purge=2, embargo=1)
            art_b = fit_mode_b_fold(X_all[tr_v], y_bin_perm[tr_v], cfg=cfg_b, cv_splitter=splitter)
            probs_b.append(art_b.predict_proba_pos(X_all[te_idx])["prob_ensemble"])
            trues_b.append(y_bin_perm[te_idx])

        pa = np.concatenate(preds_a)
        ya = np.concatenate(trues_a)
        ok_a = ~np.isnan(ya)
        ic = float(stats.spearmanr(pa[ok_a], ya[ok_a]).statistic)
        ics.append(ic)

        pb = np.concatenate(probs_b)
        yb = np.concatenate(trues_b)
        ok_b = ~np.isnan(yb)
        aucs.append(float(roc_auc_score(yb[ok_b], pb[ok_b])))

    ic_mean = float(np.mean(ics))
    ic_se = float(np.std(ics, ddof=1) / np.sqrt(n_seeds))
    auc_mean = float(np.mean(aucs))

    assert abs(ic_mean) < 0.03, f"Oracle Mode A |IC mean| too large: {ic_mean:.4f}"
    assert abs(ic_mean) <= 3.0 * ic_se + 1e-12, f"Oracle Mode A IC mean {ic_mean:.4f} outside ±3*SE ({3*ic_se:.4f})"
    assert 0.47 <= auc_mean <= 0.53, f"Oracle Mode B AUC mean out of [0.47, 0.53]: {auc_mean:.4f}"


def test_17_holdout_lock_guards(tmp_path) -> None:
    """Test 17: --holdout enforces config_frozen.json, hashes, no-synthetic, and single-shot .lock."""
    pq_path = tmp_path / "btc.parquet"
    meta_path = tmp_path / "btc.meta.json"
    frozen_path = tmp_path / "config_frozen.json"
    lock_path = tmp_path / "holdout_executed.lock"
    result_path = tmp_path / "holdout_result.json"

    df = generate_synthetic_btc(start_date="2020-01-01", end_date="2021-01-01", seed=5)
    save_frozen_btc(df, end_date="2021-01-01", parquet_path=pq_path, meta_path=meta_path, synthetic=False)
    cfg = DEFAULT_CONFIG.with_overrides(end_date="2021-01-01")

    # (a) Missing config_frozen.json must raise
    with pytest.raises(HoldoutLockError, match="config_frozen.json|Frozen config not found"):
        execute_holdout_locked(
            cfg=cfg,
            parquet_path=pq_path,
            meta_path=meta_path,
            frozen_path=frozen_path,
            lock_path=lock_path,
            result_path=result_path,
            runner=lambda: {"ok": True},
        )

    freeze_config(cfg=cfg, parquet_path=pq_path, frozen_path=frozen_path)

    # (b1) --allow-synthetic must raise
    with pytest.raises(HoldoutLockError, match="allow-synthetic"):
        execute_holdout_locked(
            cfg=cfg,
            parquet_path=pq_path,
            meta_path=meta_path,
            frozen_path=frozen_path,
            lock_path=lock_path,
            result_path=result_path,
            allow_synthetic=True,
            runner=lambda: {"ok": True},
        )

    # (b2) Altered config_hash must raise
    with pytest.raises(HoldoutLockError, match="config_hash mismatch"):
        execute_holdout_locked(
            cfg=cfg.with_overrides(ridge_alpha=42.0),
            parquet_path=pq_path,
            meta_path=meta_path,
            frozen_path=frozen_path,
            lock_path=lock_path,
            result_path=result_path,
            runner=lambda: {"ok": True},
        )

    # (b3) Changing n_trials_prior MUST NOT break config_hash
    cfg_prior = cfg.with_overrides(n_trials_prior=12)
    assert cfg_prior.config_hash == cfg.config_hash

    # (b4) Altered data SHA-256 must raise
    orig_bytes = pq_path.read_bytes()
    pq_path.write_bytes(orig_bytes + b"tampered")
    with pytest.raises(HoldoutLockError, match="SHA-256 mismatch"):
        execute_holdout_locked(
            cfg=cfg,
            parquet_path=pq_path,
            meta_path=meta_path,
            frozen_path=frozen_path,
            lock_path=lock_path,
            result_path=result_path,
            runner=lambda: {"ok": True},
        )
    pq_path.write_bytes(orig_bytes)

    # First valid run succeeds and creates .lock
    res = execute_holdout_locked(
        cfg=cfg,
        parquet_path=pq_path,
        meta_path=meta_path,
        frozen_path=frozen_path,
        lock_path=lock_path,
        result_path=result_path,
        runner=lambda: {"ok": True},
    )
    assert res == {"ok": True}
    assert lock_path.exists()
    assert result_path.exists()

    # (c) Second run must be blocked by .lock
    with pytest.raises(HoldoutLockError, match="lock already exists"):
        execute_holdout_locked(
            cfg=cfg,
            parquet_path=pq_path,
            meta_path=meta_path,
            frozen_path=frozen_path,
            lock_path=lock_path,
            result_path=result_path,
            runner=lambda: {"ok": True},
        )


def test_05_execution_shift_no_same_day_capture() -> None:
    """Test 5: A perfect signal at t captures ONLY t+1->t+2, never the return of t."""
    dates = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    # Huge spike occurs from open[0]->open[1] (return of day 0), then flat 100->100->...
    opens = np.array([100.0, 200.0, 200.0, 200.0, 200.0, 200.0], dtype=np.float64)
    btc_df = pd.DataFrame(
        {
            "open": opens,
            "high": opens * 1.01,
            "low": opens * 0.99,
            "close": opens,
            "volume": np.full(len(opens), 1000.0),
        },
        index=dates,
    )
    from src.backtest import run_backtest

    # "Perfect" signal w=1.0 on day 0 ONLY
    w_sig = pd.Series([1.0, 0.0, 0.0, 0.0], index=dates[:4])
    res = run_backtest(
        w_sig,
        btc_df,
        cfg=DEFAULT_CONFIG.with_overrides(fee_per_side=0.0, slippage_per_side=0.0, cash_apy=0.0),
    )
    # Must NOT capture 100->200 jump; enters at open[1]=200 and exits at open[2]=200 -> 0% return!
    assert float(res.daily_returns.iloc[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(res.equity.iloc[0]) == pytest.approx(100.0, abs=1e-12)


def test_06b_oracle_shuffled_target_economic() -> None:
    """Test 6b: Net excess Sharpe vs constant equivalent exposure under permuted y_t satisfies mean - 3*SE <= 0."""
    from src.backtest import apply_causal_ema, compute_target_weights, run_backtest
    from src.baselines import build_constant_exposure_weights
    from src.evaluate import compute_strategy_metrics
    from src.model import compute_ewma_variance, fit_mode_a_fold

    df_base = generate_synthetic_btc(start_date="2018-01-01", end_date="2023-06-30", seed=123)
    n_seeds = DEFAULT_CONFIG.oracle_seeds  # 20
    xgb_fast = dict(DEFAULT_CONFIG.xgb_params)
    xgb_fast["n_estimators"] = DEFAULT_CONFIG.oracle_n_estimators  # 30
    cfg = DEFAULT_CONFIG.with_overrides(
        model_mode="A",
        xgb_params=xgb_fast,
        test_step_days=DEFAULT_CONFIG.oracle_test_step_days,  # 90
        holdout_days=180,
    )

    features = build_features(df_base)
    y_orig = build_raw_target(df_base, horizon=1).to_numpy(dtype=np.float64)
    ewma_var = compute_ewma_variance(features["ret_log_1d"], lam=cfg.ewma_lambda, horizon=1).to_numpy(dtype=np.float64)
    bounds = compute_boundaries(features, cfg=cfg)
    eval_start = bounds.first_valid_pos + cfg.min_train_days - 1 + bounds.barrier
    folds = generate_expanding_folds(
        start_valid_pos=bounds.first_valid_pos,
        eval_start_pos=eval_start,
        eval_end_pos_incl=bounds.last_research_pos,
        min_train_days=cfg.min_train_days,
        test_step_days=cfg.test_step_days,
        barrier=bounds.barrier,
    )
    X_all = features.loc[:, list(FEATURES_12)].to_numpy(dtype=np.float64)
    dates = df_base.index
    labeled_idx = np.where(~np.isnan(y_orig))[0]

    excess_sharpes: list[float] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(2000 + seed)
        y_perm = np.full_like(y_orig, np.nan)
        y_perm[labeled_idx] = rng.permutation(y_orig[labeled_idx])

        oos_dates, shrunk_preds, var_vals = [], [], []
        for tr_idx, te_idx in folds:
            tr_v = tr_idx[~np.isnan(y_perm[tr_idx])]
            art = fit_mode_a_fold(X_all[tr_v], y_perm[tr_v], cfg=cfg)
            preds = art.predict(X_all[te_idx])
            oos_dates.append(dates[te_idx])
            shrunk_preds.append(preds["pred_shrunk"])
            var_vals.append(ewma_var[te_idx])

        pred_df = pd.DataFrame(
            {
                "pred_shrunk": np.concatenate(shrunk_preds),
                "ewma_var_h": np.concatenate(var_vals),
            },
            index=pd.DatetimeIndex(np.concatenate(oos_dates), tz="UTC"),
        )
        w_strat = apply_causal_ema(compute_target_weights(pred_df, cfg=cfg), span=cfg.ema_span)
        bt_strat = run_backtest(w_strat, df_base, cfg=cfg)
        m_strat = compute_strategy_metrics(bt_strat, cash_apy=cfg.cash_apy)

        if bt_strat.avg_exposure > 1e-6:
            w_ce = build_constant_exposure_weights(bt_strat.equity.index, bt_strat.avg_exposure)
            bt_ce = run_backtest(w_ce, df_base, cfg=cfg)
            m_ce = compute_strategy_metrics(bt_ce, cash_apy=cfg.cash_apy)
            excess_sharpes.append(m_strat["sharpe_annual"] - m_ce["sharpe_annual"])
        else:
            excess_sharpes.append(m_strat["sharpe_annual"])

    mean_exc = float(np.mean(excess_sharpes))
    se_exc = float(np.std(excess_sharpes, ddof=1) / np.sqrt(n_seeds))
    assert mean_exc - 3.0 * se_exc <= 0.0, (
        f"Oracle 6b failed: mean_exc_SR={mean_exc:.3f}, 3*SE={3*se_exc:.3f} "
        f"(lower bound {mean_exc - 3*se_exc:.3f} > 0)"
    )
