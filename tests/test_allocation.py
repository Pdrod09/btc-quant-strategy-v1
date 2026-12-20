"""Allocation, Kelly dimensional consistency, drift, and tranche tests (Prompt v2.3 Section 9).

Covers Tests #7, #8, #9, #10, #11, and #12.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import DEFAULT_CONFIG
from src.backtest import compute_target_weights, run_backtest


def _make_price_df(opens: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(opens), freq="D", tz="UTC")
    arr = np.asarray(opens, dtype=np.float64)
    return pd.DataFrame(
        {
            "open": arr,
            "high": arr * 1.01,
            "low": arr * 0.99,
            "close": arr,
            "volume": np.full(len(arr), 1000.0),
        },
        index=dates,
    )


def test_07_allocation_bounds() -> None:
    """Test 7: Allocation never leaves [0, w_max] across extreme inputs."""
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "pred_shrunk": [-0.5, -0.01, 0.0, 0.05, 1.0],
            "ewma_var_h": [0.001, 0.001, 0.001, 0.0005, 0.0001],
            "prob_ensemble": [0.0, 0.4, 0.5, 0.9, 1.0],
            "p0": [0.5] * 5,
            "p1": [0.6] * 5,
        },
        index=idx,
    )
    for w_max in (0.6, 1.0):
        for rule in ("kelly_cont", "zscore", "prob_linear", "kelly_binary"):
            cfg = DEFAULT_CONFIG.with_overrides(w_max=w_max, allocation_rule=rule)
            w = compute_target_weights(df, cfg=cfg)
            assert (w >= 0.0).all()
            assert (w <= w_max + 1e-12).all()


def test_08_continuous_kelly_exceeds_binary_25_cap() -> None:
    """Test 8: Default continuous Kelly reaches > 50% with realistic mu_hat (no 25% binary cap)."""
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "pred_shrunk": [0.001, 0.003, 0.006],  # realistic daily expected log return
            "ewma_var_h": [0.0009, 0.0009, 0.0009],  # sigma ~ 3%/day (~57%/yr)
            "prob_ensemble": [0.99, 0.99, 0.99],
        },
        index=idx,
    )
    w_cont = compute_target_weights(df, cfg=DEFAULT_CONFIG)
    assert float(w_cont.max()) > 0.50

    # Contrast: Option 3 binary Kelly (b=1, k=0.25) is hard-capped at 25% even with p=0.99
    cfg_bin = DEFAULT_CONFIG.with_overrides(allocation_rule="kelly_binary")
    w_bin = compute_target_weights(df, cfg=cfg_bin)
    assert float(w_bin.max()) <= 0.25 + 1e-12


def test_09_kelly_dimensional_consistency_ito_shrinkage_and_rf() -> None:
    """Test 9: Scaling h with cash_apy=0 preserves Kelly exactly; Itô +0.5*var; shrinkage; rf kill."""
    idx = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    mu1 = 0.0015
    var1 = 0.0010

    df_h1 = pd.DataFrame({"pred_shrunk": [mu1], "ewma_var_h": [var1]}, index=idx)
    df_h7 = pd.DataFrame({"pred_shrunk": [7.0 * mu1], "ewma_var_h": [7.0 * var1]}, index=idx)

    cfg_h1 = DEFAULT_CONFIG.with_overrides(horizon=1, cash_apy=0.0, w_max=1.0)
    cfg_h7 = DEFAULT_CONFIG.with_overrides(horizon=7, cash_apy=0.0, w_max=1.0)
    w1 = float(compute_target_weights(df_h1, cfg=cfg_h1).iloc[0])
    w7 = float(compute_target_weights(df_h7, cfg=cfg_h7).iloc[0])
    np.testing.assert_allclose(w1, w7, rtol=1e-12, atol=1e-12)

    # Itô correction: when mu_log = -0.25 * var, mu_arith = +0.25 * var > 0!
    df_ito = pd.DataFrame({"pred_shrunk": [-0.25 * var1], "ewma_var_h": [var1]}, index=idx)
    w_ito = float(compute_target_weights(df_ito, cfg=cfg_h1).iloc[0])
    expected_w_ito = 0.25 * ((-0.25 * var1 + 0.5 * var1) / var1)
    np.testing.assert_allclose(w_ito, expected_w_ito, rtol=1e-12, atol=1e-12)

    # Shrinkage check (s=1 leaves mu unchanged; s=0.5 moves halfway toward train_mean)
    from src.model import apply_mu_shrinkage

    assert apply_mu_shrinkage(0.004, train_mean=0.001, shrinkage=1.0) == pytest.approx(0.004)
    assert apply_mu_shrinkage(0.004, train_mean=0.001, shrinkage=0.5) == pytest.approx(0.0025)
    assert apply_mu_shrinkage(0.004, train_mean=0.001, shrinkage=0.5, shrink_target="zero") == pytest.approx(0.002)

    # Raising cash_apy above expected arithmetic return drives allocation to 0%
    cfg_high_rf = DEFAULT_CONFIG.with_overrides(horizon=1, cash_apy=10.0)  # huge rf
    w_high_rf = float(compute_target_weights(df_h1, cfg=cfg_high_rf).iloc[0])
    assert w_high_rf == 0.0


def test_10_real_balance_drift_triggers_rebalance() -> None:
    """Test 10: Large price jump drifts w_actual and triggers rebalance even with constant w_target."""
    # Starts at 50% BTC, price triples -> w_actual drifts to 75% (delta = 25% >= 5%) -> rebalance!
    opens = [100.0, 100.0, 300.0, 300.0, 300.0, 300.0]
    btc_df = _make_price_df(opens)
    weights = pd.Series(0.5, index=btc_df.index[:4])

    res = run_backtest(weights, btc_df, cfg=DEFAULT_CONFIG.with_overrides(min_trade_threshold=0.05))
    # Day 0 buys to 50%, Day 1 sees drift to ~75% and MUST rebalance back toward 50%
    assert bool(res.trade_flags.iloc[0]) is True
    assert bool(res.trade_flags.iloc[1]) is True
    assert abs(float(res.realized_weights.iloc[1]) - 0.5) < 0.01


def test_11_threshold_costs_and_cash_non_negative() -> None:
    """Test 11: 5% threshold blocks tiny trades; costs only on traded notional; w=1.0 keeps cash >= 0."""
    opens = [100.0] * 10
    btc_df = _make_price_df(opens)
    # Initial buy to 0.50, then wobble by 0.03 (< 0.05 threshold) -> NO additional trades
    w_small = pd.Series([0.50, 0.53, 0.49, 0.52, 0.50, 0.51], index=btc_df.index[:6])
    res_small = run_backtest(w_small, btc_df, cfg=DEFAULT_CONFIG.with_overrides(min_trade_threshold=0.05))
    assert res_small.n_trades == 1
    expected_cost = 50.0 * DEFAULT_CONFIG.cost_per_side
    np.testing.assert_allclose(float(res_small.costs_paid.sum()), expected_cost, rtol=1e-12)

    # Full buy w_target = 1.0 never creates negative cash even with large costs
    w_full = pd.Series([1.0] * 6, index=btc_df.index[:6])
    res_full = run_backtest(
        w_full,
        btc_df,
        cfg=DEFAULT_CONFIG.with_overrides(fee_per_side=0.01, slippage_per_side=0.01),
    )
    assert (res_full.cash_usdt >= 0.0).all()
    assert np.isclose(float(res_full.cash_usdt.iloc[0]), 0.0, atol=1e-10)


def test_12_tranches_overlap_mode_reduces_turnover_via_netting() -> None:
    """Test 12: overlap_mode='tranches' with h=5 does not flip 100% daily and nets internally."""
    opens = [100.0] * 30
    btc_df = _make_price_df(opens)
    # Alternating extreme 0 <-> 1 daily signal
    alt = [1.0 if i % 2 == 0 else 0.0 for i in range(25)]
    w_alt = pd.Series(alt, index=btc_df.index[:25])

    res_override = run_backtest(
        w_alt, btc_df, cfg=DEFAULT_CONFIG.with_overrides(horizon=5, overlap_mode="daily_override")
    )
    res_tranches = run_backtest(
        w_alt, btc_df, cfg=DEFAULT_CONFIG.with_overrides(horizon=5, overlap_mode="tranches")
    )
    assert res_tranches.turnover_annual < res_override.turnover_annual * 0.5
    assert float(res_tranches.costs_paid.sum()) < float(res_override.costs_paid.sum()) * 0.5
