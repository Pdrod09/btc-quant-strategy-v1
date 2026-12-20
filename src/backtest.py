"""Allocation rules, causal EMA smoothing, sanity checks, and real-balance backtest (Prompt v2.3 Section 6).

Timing convention (strictly causal):
- Row ``t``: signal/target weight ``w_target[t]`` decided at close of day ``t``.
- Execution: rebalance executed at ``P_exec[t+1]`` (``open[t+1]`` official;
  ``close_t+1`` or ``mid_hl_t+1`` for execution stress testing).
- Return captured: ``P_exec[t+1]`` to ``P_exec[t+2]`` on the BTC leg plus
  compounded ``cash_apy`` on the USDT leg, minus ``cost_per_side`` strictly on
  traded notional.
- Algebraic guard against negative cash on buys:
  ``buy_notional <= cash_usdt / (1 + cost_per_side)``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from config import CRYPTO_DAYS_PER_YEAR, DEFAULT_CONFIG, Config

logger = logging.getLogger(__name__)


def compute_rf_period(cash_apy: float, days: int = 1) -> float:
    """Compounded risk-free return over ``days`` calendar days on a 365-day basis."""
    return float((1.0 + cash_apy) ** (days / CRYPTO_DAYS_PER_YEAR) - 1.0)


def compute_target_weights(
    df: pd.DataFrame,
    cfg: Config = DEFAULT_CONFIG,
    rule_override: str | None = None,
) -> pd.Series:
    """Compute raw unsmoothed target BTC weights ``w*_t`` in ``[0, w_max]``.

    Options:
    - ``"kelly_cont"`` (Option 1, official): Itô-corrected continuous fractional Kelly.
    - ``"zscore"`` (Option 1b, comparative): smoother z-score scaling.
    - ``"prob_linear"`` (Option 2, Mode B): linear probability mapping from OOF ``p0``/``p1``.
    - ``"kelly_binary"`` (Option 3, ref only): classic binary Kelly ``b=1`` (25% cap).
    """
    rule = cfg.allocation_rule if rule_override is None else rule_override
    rf_h = compute_rf_period(cfg.cash_apy, days=cfg.horizon)

    if rule in {"kelly_cont", "zscore"}:
        mu_log = df["pred_shrunk"].to_numpy(dtype=np.float64)
        var_h = df["ewma_var_h"].to_numpy(dtype=np.float64)
        # Itô correction converting expected log return to expected arithmetic return
        mu_arith = mu_log + 0.5 * var_h
        excess_mu = mu_arith - rf_h

        raw = np.zeros(len(df), dtype=np.float64)
        valid = np.isfinite(excess_mu) & np.isfinite(var_h) & (var_h > 0.0)
        if rule == "kelly_cont":
            raw[valid] = cfg.kelly_fraction * (excess_mu[valid] / var_h[valid])
        else:
            c_z = cfg.effective_c_zscore
            raw[valid] = c_z * (excess_mu[valid] / np.sqrt(var_h[valid]))
        weights = np.clip(raw, 0.0, cfg.w_max)

    elif rule == "prob_linear":
        p = df["prob_ensemble"].to_numpy(dtype=np.float64)
        p0 = df["p0"].to_numpy(dtype=np.float64)
        p1 = df["p1"].to_numpy(dtype=np.float64)
        denom = p1 - p0
        raw = np.zeros(len(df), dtype=np.float64)
        valid = np.isfinite(p) & np.isfinite(denom) & (denom > 1e-12)
        raw[valid] = (p[valid] - p0[valid]) / denom[valid]
        weights = np.clip(raw, 0.0, min(1.0, cfg.w_max))

    elif rule == "kelly_binary":
        # Classic binary Kelly with b = 1: f* = k * max(0, p - (1-p)/1) = k * max(0, 2p - 1)
        p = df["prob_ensemble"].to_numpy(dtype=np.float64)
        f_star = np.maximum(0.0, 2.0 * p - 1.0)
        weights = np.clip(cfg.kelly_fraction * f_star, 0.0, cfg.w_max)

    else:
        raise ValueError(f"Unknown allocation_rule: {rule!r}")

    return pd.Series(weights, index=df.index, name=f"w_raw_{rule}")


def apply_causal_ema(weights: pd.Series, span: int = 3) -> pd.Series:
    """Apply strictly causal EMA smoothing to target weights."""
    if span <= 1:
        return weights.copy()
    smoothed = weights.ewm(span=span, adjust=False).mean()
    return smoothed.clip(lower=0.0).rename(weights.name)


def get_execution_prices(btc_df: pd.DataFrame, exec_price_mode: str = "open") -> pd.Series:
    """Return execution price series indexed by date ``d`` according to ``exec_price_mode``.

    Note: for decision at close of ``t``, the backtest executes at ``exec_prices[t+1]``.
    - ``"open"`` (official): ``open[d]``.
    - ``"close_t+1"``: ``close[d]`` (~24h additional delay for signal decided at close of ``t``).
    - ``"mid_hl_t+1"``: ``0.5 * (high[d] + low[d])`` (non-tradable TWAP/VWAP proxy for stress test).
    """
    if exec_price_mode == "open":
        return btc_df["open"].astype(np.float64)
    if exec_price_mode == "close_t+1":
        return btc_df["close"].astype(np.float64)
    if exec_price_mode == "mid_hl_t+1":
        return (0.5 * (btc_df["high"].astype(np.float64) + btc_df["low"].astype(np.float64))).rename("mid_hl")
    raise ValueError(f"Invalid exec_price_mode: {exec_price_mode!r}")


@dataclass(frozen=True)
class BacktestResult:
    """Complete ledger and summary returned by ``run_backtest``."""

    equity: pd.Series
    daily_returns: pd.Series
    target_weights: pd.Series
    realized_weights: pd.Series
    traded_notional: pd.Series
    costs_paid: pd.Series
    trade_flags: pd.Series
    cash_usdt: pd.Series
    qty_btc: pd.Series
    n_trades: int
    total_cost_pct: float
    turnover_annual: float
    avg_exposure: float
    initial_capital: float
    sanity_report: dict[str, Any]
    skipped_terminal_rows: int


def compute_allocation_sanity(
    target_weights: pd.Series,
    realized_weights: pd.Series,
    w_max: float = 1.0,
) -> dict[str, Any]:
    """Mandatory Section 6.2 allocation sanity diagnostics and warning flags."""
    wt = target_weights.dropna().to_numpy(dtype=np.float64)
    wr = realized_weights.dropna().to_numpy(dtype=np.float64)

    pct_zero = float(np.mean(wt <= 1e-12) * 100.0)
    pct_max = float(np.mean(wt >= w_max - 1e-12) * 100.0)
    pct_saturated = pct_zero + pct_max
    avg_exp = float(np.mean(wr))
    p95 = float(np.percentile(wt, 95))

    warnings_list: list[str] = []
    if avg_exp < 0.10:
        warnings_list.append(f"Average realized exposure {avg_exp*100:.2f}% < 10% (possible under-sizing).")
    if p95 < 0.30:
        warnings_list.append(f"Target weight p95 {p95*100:.2f}% < 30% (possible under-sizing).")
    if pct_saturated > 80.0:
        warnings_list.append(
            f"Saturation {pct_saturated:.2f}% > 80% of days at 0% or {w_max*100:.0f}% (possible bang-bang noise)."
        )

    for msg in warnings_list:
        logger.warning("ALLOCATION SANITY WARNING: %s", msg)

    return {
        "mean_target": float(np.mean(wt)),
        "median_target": float(np.median(wt)),
        "p5_target": float(np.percentile(wt, 5)),
        "p25_target": float(np.percentile(wt, 25)),
        "p75_target": float(np.percentile(wt, 75)),
        "p95_target": p95,
        "max_target": float(np.max(wt)),
        "avg_realized_exposure": avg_exp,
        "pct_at_zero": pct_zero,
        "pct_at_w_max": pct_max,
        "pct_saturated": pct_saturated,
        "warnings": warnings_list,
    }


def _execute_rebalance_step(
    cash: float,
    qty_btc: float,
    p_exec: float,
    w_target: float,
    cost_per_side: float,
    min_trade_threshold: float,
) -> tuple[float, float, float, float, bool]:
    """Execute one real-balance rebalance step with drift check and cash >= 0 algebraic guard."""
    equity = cash + qty_btc * p_exec
    if equity <= 0.0:
        return cash, qty_btc, 0.0, 0.0, False

    w_cur = (qty_btc * p_exec) / equity
    if abs(w_target - w_cur) < min_trade_threshold:
        return cash, qty_btc, 0.0, 0.0, False

    desired_delta_notional = (w_target - w_cur) * equity
    if desired_delta_notional > 0.0:
        # Algebraic guard: notional * (1 + c) <= cash  ==>  notional <= cash / (1 + c)
        max_buy_notional = max(0.0, cash / (1.0 + cost_per_side))
        buy_notional = min(desired_delta_notional, max_buy_notional)
        if buy_notional <= 1e-12:
            return cash, qty_btc, 0.0, 0.0, False
        fee = buy_notional * cost_per_side
        qty_btc += buy_notional / p_exec
        cash -= buy_notional + fee
        if cash < 0.0 and cash > -1e-9:
            cash = 0.0
        return cash, qty_btc, buy_notional, fee, True

    sell_notional = min(-desired_delta_notional, qty_btc * p_exec)
    if sell_notional <= 1e-12:
        return cash, qty_btc, 0.0, 0.0, False
    fee = sell_notional * cost_per_side
    qty_btc -= sell_notional / p_exec
    if qty_btc < 0.0 and qty_btc > -1e-12:
        qty_btc = 0.0
    cash += sell_notional - fee
    return cash, qty_btc, sell_notional, fee, True


def run_backtest(
    target_weights: pd.Series,
    btc_df: pd.DataFrame,
    cfg: Config = DEFAULT_CONFIG,
    initial_capital: float = 100.0,
    horizon_override: int | None = None,
    overlap_mode_override: str | None = None,
    cost_override: float | None = None,
    cash_apy_override: float | None = None,
    exec_price_mode_override: str | None = None,
    min_trade_threshold_override: float | None = None,
) -> BacktestResult:
    """Run real-balance backtest with strict execution shift and optional tranche netting.

    For each decision date ``t`` in ``target_weights.index``:
    - Entry/rebalance executes at ``P_exec[t+1]``.
    - Marked-to-market exit valuation occurs at ``P_exec[t+2]``.
    - When ``t+2`` is outside ``btc_df``, that terminal row is skipped cleanly and
      counted in ``skipped_terminal_rows``.
    """
    h = cfg.horizon if horizon_override is None else horizon_override
    overlap_mode = cfg.overlap_mode if overlap_mode_override is None else overlap_mode_override
    cost_side = cfg.cost_per_side if cost_override is None else cost_override
    cash_apy = cfg.cash_apy if cash_apy_override is None else cash_apy_override
    exec_mode = cfg.exec_price_mode if exec_price_mode_override is None else exec_price_mode_override
    min_thresh = cfg.min_trade_threshold if min_trade_threshold_override is None else min_trade_threshold_override

    exec_prices = get_execution_prices(btc_df, exec_price_mode=exec_mode)
    idx_map = {dt: pos for pos, dt in enumerate(btc_df.index)}
    exec_arr = exec_prices.to_numpy(dtype=np.float64)
    n_px = len(exec_arr)

    rf_1d = compute_rf_period(cash_apy, days=1)

    eval_dates: list[pd.Timestamp] = []
    eq_list: list[float] = []
    ret_list: list[float] = []
    wt_list: list[float] = []
    wr_list: list[float] = []
    notional_list: list[float] = []
    cost_list: list[float] = []
    trade_list: list[bool] = []
    cash_list: list[float] = []
    qty_list: list[float] = []

    use_tranches = (h > 1) and (overlap_mode == "tranches")
    # State for single portfolio or h staggered tranche target weights
    cash = float(initial_capital)
    qty_btc = 0.0
    prev_equity = float(initial_capital)
    tranche_targets = np.zeros(h, dtype=np.float64)
    skipped = 0

    raw_weights = target_weights.sort_index()
    for step, (dt, w_raw) in enumerate(raw_weights.items()):
        if dt not in idx_map:
            skipped += 1
            continue
        pos = idx_map[dt]
        entry_pos = pos + 1
        exit_pos = pos + 2
        if exit_pos >= n_px:
            skipped += 1
            continue

        p_entry = float(exec_arr[entry_pos])
        p_exit = float(exec_arr[exit_pos])
        w_sig = float(np.clip(w_raw, 0.0, cfg.w_max))

        if use_tranches:
            # Only tranche (step % h) updates its target; internal netting happens automatically
            # because we aggregate target exposure across all h tranches before executing ONE market order!
            tranche_idx = step % h
            tranche_targets[tranche_idx] = w_sig
            effective_w_target = float(np.mean(tranche_targets))
        else:
            effective_w_target = w_sig

        cash, qty_btc, traded_not, fee, did_trade = _execute_rebalance_step(
            cash=cash,
            qty_btc=qty_btc,
            p_exec=p_entry,
            w_target=effective_w_target,
            cost_per_side=cost_side,
            min_trade_threshold=min_thresh,
        )
        assert cash >= -1e-9, f"Negative cash detected at {dt}: {cash}"
        cash = max(0.0, cash)

        eq_after_trade = cash + qty_btc * p_entry
        w_realized = (qty_btc * p_entry) / eq_after_trade if eq_after_trade > 0 else 0.0

        # Advance 1 holding period: entry_pos -> exit_pos
        cash *= 1.0 + rf_1d
        eq_exit = cash + qty_btc * p_exit
        daily_ret = (eq_exit / prev_equity) - 1.0 if prev_equity > 0 else 0.0
        prev_equity = eq_exit

        eval_dates.append(dt)
        eq_list.append(eq_exit)
        ret_list.append(daily_ret)
        wt_list.append(effective_w_target)
        wr_list.append(w_realized)
        notional_list.append(traded_not)
        cost_list.append(fee)
        trade_list.append(did_trade)
        cash_list.append(cash)
        qty_list.append(qty_btc)

    if not eval_dates:
        raise ValueError("No evaluable backtest dates remain after execution shifting.")

    idx = pd.DatetimeIndex(eval_dates, tz="UTC", name="date")
    equity_s = pd.Series(eq_list, index=idx, name="equity")
    ret_s = pd.Series(ret_list, index=idx, name="return")
    wt_s = pd.Series(wt_list, index=idx, name="w_target")
    wr_s = pd.Series(wr_list, index=idx, name="w_realized")
    not_s = pd.Series(notional_list, index=idx, name="traded_notional")
    cost_s = pd.Series(cost_list, index=idx, name="cost_paid")
    trade_s = pd.Series(trade_list, index=idx, name="did_trade")
    cash_s = pd.Series(cash_list, index=idx, name="cash_usdt")
    qty_s = pd.Series(qty_list, index=idx, name="qty_btc")

    n_days = len(idx)
    years = n_days / CRYPTO_DAYS_PER_YEAR
    # Turnover: sum(traded_notional / equity) / years
    eq_prev_arr = np.concatenate([[initial_capital], eq_list[:-1]])
    daily_turnover = np.divide(
        np.asarray(notional_list, dtype=np.float64),
        eq_prev_arr,
        out=np.zeros(n_days, dtype=np.float64),
        where=eq_prev_arr > 0,
    )
    turnover_annual = float(np.sum(daily_turnover) / years) if years > 0 else 0.0
    total_cost_pct = float(np.sum(cost_list) / initial_capital * 100.0)
    avg_exp = float(np.mean(wr_list))
    sanity = compute_allocation_sanity(wt_s, wr_s, w_max=cfg.w_max)

    return BacktestResult(
        equity=equity_s,
        daily_returns=ret_s,
        target_weights=wt_s,
        realized_weights=wr_s,
        traded_notional=not_s,
        costs_paid=cost_s,
        trade_flags=trade_s,
        cash_usdt=cash_s,
        qty_btc=qty_s,
        n_trades=int(sum(trade_list)),
        total_cost_pct=total_cost_pct,
        turnover_annual=turnover_annual,
        avg_exposure=avg_exp,
        initial_capital=float(initial_capital),
        sanity_report=sanity,
        skipped_terminal_rows=skipped,
    )
