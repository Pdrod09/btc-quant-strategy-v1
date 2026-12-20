"""Mandatory baselines and circular block shift null distribution (Prompt v2.3 Section 7).

All baselines share the EXACT same ``run_backtest`` engine, transaction costs,
365-day crypto calendar, real-balance accounting, and rebalance threshold.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config import CRYPTO_DAYS_PER_YEAR, DEFAULT_CONFIG, Config
from src.backtest import BacktestResult, apply_causal_ema, compute_target_weights, run_backtest

logger = logging.getLogger(__name__)


def build_buy_and_hold_weights(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(1.0, index=index, name="buy_and_hold")


def build_trend_sma200_weights(btc_df: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    sma200 = btc_df["close"].astype(np.float64).rolling(200, min_periods=200).mean()
    signal = (btc_df["close"].astype(np.float64) > sma200).astype(np.float64)
    return signal.reindex(index).fillna(0.0).rename("trend_sma200")


def build_vol_targeting_weights(
    ewma_var_1d: pd.Series,
    index: pd.DatetimeIndex,
    sigma_alvo_anual: float = 0.40,
    w_max: float = 1.0,
) -> pd.Series:
    sigma_1d = np.sqrt(ewma_var_1d.astype(np.float64).reindex(index))
    sigma_ann = sigma_1d * np.sqrt(CRYPTO_DAYS_PER_YEAR)
    w = np.where(
        np.isfinite(sigma_ann) & (sigma_ann > 1e-12),
        sigma_alvo_anual / sigma_ann,
        0.0,
    )
    return pd.Series(np.clip(w, 0.0, w_max), index=index, name="vol_targeting")


def build_trend_plus_vol_weights(
    btc_df: pd.DataFrame,
    ewma_var_1d: pd.Series,
    index: pd.DatetimeIndex,
    sigma_alvo_anual: float = 0.40,
    w_max: float = 1.0,
) -> pd.Series:
    trend = build_trend_sma200_weights(btc_df, index)
    vt = build_vol_targeting_weights(ewma_var_1d, index, sigma_alvo_anual=sigma_alvo_anual, w_max=w_max)
    return (trend * vt).rename("trend_plus_vol")


def build_constant_exposure_weights(index: pd.DatetimeIndex, avg_exposure: float) -> pd.Series:
    return pd.Series(float(np.clip(avg_exposure, 0.0, 1.0)), index=index, name="const_exposure_eq")


def run_all_baselines(
    oos_df: pd.DataFrame,
    btc_df: pd.DataFrame,
    ewma_var_1d: pd.Series,
    strategy_result: BacktestResult,
    cfg: Config = DEFAULT_CONFIG,
    linear_only_weights: pd.Series | None = None,
) -> dict[str, BacktestResult]:
    """Run all deterministic baselines (1-5 and 7) using the identical backtest engine."""
    idx = strategy_result.equity.index

    results: dict[str, BacktestResult] = {
        "buy_and_hold": run_backtest(build_buy_and_hold_weights(idx), btc_df, cfg=cfg),
        "trend_sma200": run_backtest(build_trend_sma200_weights(btc_df, idx), btc_df, cfg=cfg),
        "vol_targeting": run_backtest(
            build_vol_targeting_weights(ewma_var_1d, idx, sigma_alvo_anual=cfg.sigma_alvo_anual, w_max=cfg.w_max),
            btc_df,
            cfg=cfg,
        ),
        "trend_plus_vol": run_backtest(
            build_trend_plus_vol_weights(
                btc_df, ewma_var_1d, idx, sigma_alvo_anual=cfg.sigma_alvo_anual, w_max=cfg.w_max
            ),
            btc_df,
            cfg=cfg,
        ),
        "const_exposure_eq": run_backtest(
            build_constant_exposure_weights(idx, strategy_result.avg_exposure), btc_df, cfg=cfg
        ),
    }

    if linear_only_weights is not None:
        results["linear_only"] = run_backtest(linear_only_weights.reindex(idx).fillna(0.0), btc_df, cfg=cfg)
    elif "pred_linear" in oos_df.columns and "train_mean_raw" in oos_df.columns:
        from src.model import apply_mu_shrinkage

        lin_df = oos_df.copy()
        lin_df["pred_shrunk"] = apply_mu_shrinkage(
            lin_df["pred_linear"].to_numpy(dtype=np.float64),
            train_mean=lin_df["train_mean_raw"].to_numpy(dtype=np.float64),
            shrinkage=cfg.mu_shrinkage,
            shrink_target=cfg.shrink_target,
        )
        w_lin = apply_causal_ema(compute_target_weights(lin_df, cfg=cfg), span=cfg.ema_span)
        results["linear_only"] = run_backtest(w_lin.reindex(idx).fillna(0.0), btc_df, cfg=cfg)

    return results


def run_circular_block_shift_null(
    target_weights: pd.Series,
    btc_df: pd.DataFrame,
    cfg: Config = DEFAULT_CONFIG,
    n_shifts: int | None = None,
    min_shift: int | None = None,
    seed: int | None = None,
) -> dict[str, object]:
    """Run Baseline #6: circular block shift null preserving exact marginal weight distribution.

    Shifts ``target_weights`` circularly by random offsets in ``[min_shift, n - min_shift]``
    and re-executes the FULL backtest (costs, drift, threshold) for every shift.
    """
    n_sh = cfg.null_shifts if n_shifts is None else n_shifts
    m_sh = cfg.null_min_shift if min_shift is None else min_shift
    rng = np.random.default_rng(cfg.random_state if seed is None else seed)

    w_arr = target_weights.to_numpy(dtype=np.float64)
    idx = target_weights.index
    n = len(w_arr)
    if n <= 2 * m_sh:
        raise ValueError(f"Series length {n} too small for null_min_shift={m_sh}.")

    rf_1d = (1.0 + cfg.cash_apy) ** (1.0 / CRYPTO_DAYS_PER_YEAR) - 1.0
    shifts = rng.integers(low=m_sh, high=n - m_sh + 1, size=n_sh)
    null_sharpes = np.empty(n_sh, dtype=np.float64)
    null_cagrs = np.empty(n_sh, dtype=np.float64)
    null_mdds = np.empty(n_sh, dtype=np.float64)

    for i, s in enumerate(shifts):
        w_shifted = pd.Series(np.roll(w_arr, int(s)), index=idx, name=f"null_shift_{s}")
        bt = run_backtest(w_shifted, btc_df, cfg=cfg)
        rets = bt.daily_returns.to_numpy(dtype=np.float64)
        exc = rets - rf_1d
        sd = float(np.std(exc, ddof=1))
        null_sharpes[i] = float((np.mean(exc) / sd) * np.sqrt(CRYPTO_DAYS_PER_YEAR)) if sd > 0 else 0.0
        years = len(rets) / CRYPTO_DAYS_PER_YEAR
        null_cagrs[i] = float((bt.equity.iloc[-1] / bt.initial_capital) ** (1.0 / years) - 1.0)
        eq_arr = bt.equity.to_numpy(dtype=np.float64)
        rm = np.maximum.accumulate(eq_arr)
        null_mdds[i] = float(np.min(eq_arr / rm - 1.0))

    logger.info(
        "Circular block shift null completed (%d shifts, min_shift=%d): mean SR=%.3f, std SR=%.3f",
        n_sh,
        m_sh,
        float(np.mean(null_sharpes)),
        float(np.std(null_sharpes, ddof=1)),
    )
    return {
        "n_shifts": int(n_sh),
        "min_shift": int(m_sh),
        "null_sharpes": null_sharpes,
        "null_cagrs": null_cagrs,
        "null_mdds": null_mdds,
        "mean_sharpe": float(np.mean(null_sharpes)),
        "std_sharpe": float(np.std(null_sharpes, ddof=1)),
        "p5_sharpe": float(np.percentile(null_sharpes, 5)),
        "p50_sharpe": float(np.percentile(null_sharpes, 50)),
        "p95_sharpe": float(np.percentile(null_sharpes, 95)),
    }
