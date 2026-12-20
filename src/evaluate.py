"""Performance metrics, statistical inference, DSR, trials log, and plotting (Prompt v2.3 Section 8).

CRITICAL UNIT CONVENTION (Section 8.0):
- Reports, tables, and ``trials_log.csv`` display **annualized** Sharpe.
- ALL inference functions (Mertens/Lo SE, PSR, DSR) accept **daily** Sharpe
  ``sr_diario`` along with daily skewness and total kurtosis (normal = 3).
- Passing ``|sr_diario| > 0.5`` raises ``ValueError`` immediately to prevent
  accidental unit mixing (0.5 daily ≈ 9.6 annualized).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import (
    CRYPTO_DAYS_PER_YEAR,
    DEFAULT_CONFIG,
    DEFAULT_TRIALS_LOG_PATH,
    REPORTS_DIR,
    ZERO_FEE_END,
    ZERO_FEE_START,
    Config,
)
from src.backtest import BacktestResult
from src.data_loader import align_for_plotting

logger = logging.getLogger(__name__)

EULER_MASCHERONI = 0.5772156649015329
SR_DAILY_UNIT_GUARD = 0.5

TRIALS_LOG_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "config_hash",
    "descricao",
    "sharpe_oos_anual",
    "sr_diario",
    "cagr",
    "mdd",
    "turnover",
    "origem",
)
ELIGIBLE_DSR_ORIGINS: frozenset[str] = frozenset({"research", "sensitivity"})


def annual_to_daily_sharpe(sharpe_annual: float, annualization: int = CRYPTO_DAYS_PER_YEAR) -> float:
    return float(sharpe_annual / math.sqrt(annualization))


def daily_to_annual_sharpe(sr_diario: float, annualization: int = CRYPTO_DAYS_PER_YEAR) -> float:
    return float(sr_diario * math.sqrt(annualization))


def _guard_daily_sharpe(sr_diario: float) -> None:
    if not math.isfinite(sr_diario) or abs(sr_diario) > SR_DAILY_UNIT_GUARD:
        raise ValueError(
            f"sr_diario={sr_diario!r} violates daily unit guard (|sr_diario| <= {SR_DAILY_UNIT_GUARD}). "
            "Did you pass an annualized Sharpe by mistake?"
        )


def compute_sample_moments(excess_returns: np.ndarray) -> tuple[float, float, float]:
    """Return ``(sr_diario, skewness_gamma3, kurtosis_total_gamma4)`` on daily excess returns."""
    arr = np.asarray(excess_returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 4:
        return 0.0, 0.0, 3.0
    sd = float(np.std(arr, ddof=1))
    sr_d = float(np.mean(arr) / sd) if sd > 0 else 0.0
    if sd <= 1e-15:
        return 0.0, 0.0, 3.0
    skew = float(stats.skew(arr, bias=False))
    kurt_total = float(stats.kurtosis(arr, fisher=False, bias=False))
    return sr_d, skew, kurt_total


def mertens_lo_sharpe_se(
    sr_diario: float,
    skew: float,
    kurt_total: float,
    n_obs: int,
    annualization: int = CRYPTO_DAYS_PER_YEAR,
) -> tuple[float, bool]:
    """Compute Mertens/Lo SE of the **annualized** Sharpe ratio.

    Formula (Section 8.2.1):
    ``SE(SR_annual) = sqrt((1 - gamma3 * sr_d + ((gamma4 - 1) / 4) * sr_d^2) / T_years)``
    where ``gamma4`` is total kurtosis (normal = 3) and ``T_years = n_obs / annualization``.

    Returns ``(se_annual, radicand_ok)``.
    """
    _guard_daily_sharpe(sr_diario)
    if n_obs <= 1:
        raise ValueError(f"n_obs must be > 1, got {n_obs}")
    t_years = n_obs / float(annualization)
    radicand = 1.0 - skew * sr_diario + ((kurt_total - 1.0) / 4.0) * (sr_diario ** 2)
    if radicand <= 0.0:
        logger.warning(
            "Mertens/Lo SE radicand <= 0 (%.6f) due to extreme sample moments; flagging.", radicand
        )
        return float("nan"), False
    return float(math.sqrt(radicand / t_years)), True


def probabilistic_sharpe_ratio(
    sr_diario: float,
    sr_benchmark_diario: float,
    skew: float,
    kurt_total: float,
    n_obs: int,
) -> float:
    """Compute PSR (Bailey & López de Prado) against daily benchmark ``sr_benchmark_diario``."""
    _guard_daily_sharpe(sr_diario)
    _guard_daily_sharpe(sr_benchmark_diario)
    if n_obs <= 1:
        raise ValueError(f"n_obs must be > 1, got {n_obs}")
    radicand = 1.0 - skew * sr_diario + ((kurt_total - 1.0) / 4.0) * (sr_diario ** 2)
    if radicand <= 0.0:
        logger.warning("PSR radicand <= 0 (%.6f); returning NaN.", radicand)
        return float("nan")
    z = ((sr_diario - sr_benchmark_diario) * math.sqrt(n_obs - 1)) / math.sqrt(radicand)
    return float(stats.norm.cdf(z))


def expected_max_sharpe_daily(n_trials: int, var_sr_daily: float) -> float:
    """Compute ``SR_0`` benchmark daily Sharpe for DSR from ``n_trials`` and ``Var[SR_d]``."""
    if n_trials < 2:
        raise ValueError(f"n_trials must be >= 2 for expected_max_sharpe_daily, got {n_trials}")
    if var_sr_daily < 0.0:
        raise ValueError(f"var_sr_daily must be >= 0, got {var_sr_daily}")
    term1 = (1.0 - EULER_MASCHERONI) * float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    term2 = EULER_MASCHERONI * float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return float(math.sqrt(var_sr_daily) * (term1 + term2))


def deflated_sharpe_ratio(
    sr_diario: float,
    skew: float,
    kurt_total: float,
    n_obs: int,
    n_trials: int,
    var_sr_daily: float,
) -> dict[str, Any]:
    """Compute full Deflated Sharpe Ratio (DSR, Section 8.2.3).

    If ``n_trials < 2``, emits ``logging.warning`` (NOT ``warnings.warn``) and returns
    PSR against zero.
    """
    _guard_daily_sharpe(sr_diario)
    if n_trials < 2:
        logger.warning(
            "DSR requires N >= 2 unique trials (got N=%d); returning PSR against zero instead.",
            n_trials,
        )
        psr0 = probabilistic_sharpe_ratio(sr_diario, 0.0, skew, kurt_total, n_obs)
        return {
            "dsr": psr0,
            "is_psr_fallback": True,
            "sr0_daily": 0.0,
            "n_trials": int(n_trials),
            "var_sr_daily": float(var_sr_daily),
        }

    sr0_d = expected_max_sharpe_daily(n_trials=n_trials, var_sr_daily=var_sr_daily)
    dsr_val = probabilistic_sharpe_ratio(sr_diario, sr0_d, skew, kurt_total, n_obs)
    return {
        "dsr": dsr_val,
        "is_psr_fallback": False,
        "sr0_daily": sr0_d,
        "n_trials": int(n_trials),
        "var_sr_daily": float(var_sr_daily),
    }


def compute_max_drawdown_and_duration(equity: pd.Series) -> tuple[float, int]:
    """Return ``(mdd, max_dd_duration_days)`` from an equity curve."""
    arr = equity.to_numpy(dtype=np.float64)
    running_max = np.maximum.accumulate(arr)
    dd = arr / running_max - 1.0
    mdd = float(np.min(dd))

    max_dur = 0
    cur_dur = 0
    for val in dd:
        if val < -1e-12:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0
    return mdd, int(max_dur)


def compute_strategy_metrics(
    bt: BacktestResult,
    cash_apy: float = 0.0,
    annualization: int = CRYPTO_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Compute complete Section 8.1 metrics table row plus Mertens/Lo SE and 95% CI."""
    rets = bt.daily_returns.to_numpy(dtype=np.float64)
    n = len(rets)
    rf_period = (1.0 + cash_apy) ** (1.0 / annualization) - 1.0
    excess = rets - rf_period

    total_ret = float(bt.equity.iloc[-1] / bt.initial_capital - 1.0)
    years = n / float(annualization)
    cagr = float((bt.equity.iloc[-1] / bt.initial_capital) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    vol_ann = float(np.std(rets, ddof=1) * math.sqrt(annualization)) if n > 1 else 0.0

    sr_d, skew, kurt_total = compute_sample_moments(excess)
    sharpe_ann = daily_to_annual_sharpe(sr_d, annualization)

    # Sortino using mean(min(r_exc, 0)^2) over ALL n observations (Section 8.1)
    downside_rms = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    sortino_ann = float((np.mean(excess) / downside_rms) * math.sqrt(annualization)) if downside_rms > 0 else 0.0

    mdd, max_dd_dur = compute_max_drawdown_and_duration(bt.equity)
    calmar = float(cagr / abs(mdd)) if mdd < 0 else float("nan")

    se_ann, rad_ok = mertens_lo_sharpe_se(sr_d, skew, kurt_total, n_obs=n, annualization=annualization)
    ci95_lo = sharpe_ann - 1.96 * se_ann if rad_ok else float("nan")
    ci95_hi = sharpe_ann + 1.96 * se_ann if rad_ok else float("nan")

    return {
        "n_obs": int(n),
        "years": float(years),
        "total_return": total_ret,
        "cagr": cagr,
        "vol_annual": vol_ann,
        "sharpe_annual": sharpe_ann,
        "sr_diario": sr_d,
        "sharpe_se_annual": se_ann,
        "sharpe_ci95_lo": ci95_lo,
        "sharpe_ci95_hi": ci95_hi,
        "sharpe_se_radicand_ok": rad_ok,
        "skewness": skew,
        "kurtosis_total": kurt_total,
        "sortino_annual": sortino_ann,
        "mdd": mdd,
        "max_dd_duration_days": max_dd_dur,
        "calmar": calmar,
        "n_trades": bt.n_trades,
        "turnover_annual": bt.turnover_annual,
        "total_cost_pct": bt.total_cost_pct,
        "avg_exposure": bt.avg_exposure,
    }


def _stationary_bootstrap_indices(n: int, avg_block: int, rng: np.random.Generator) -> np.ndarray:
    """Generate one Politis-Romano stationary bootstrap index sample of length ``n``."""
    p = 1.0 / float(avg_block)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = int(rng.integers(0, n))
    restart_draws = rng.random(n)
    fresh_starts = rng.integers(0, n, size=n)
    for t in range(1, n):
        if restart_draws[t] < p:
            idx[t] = int(fresh_starts[t])
        else:
            idx[t] = (idx[t - 1] + 1) % n
    return idx


def paired_stationary_bootstrap(
    strat_returns: np.ndarray,
    bench_returns: np.ndarray,
    cash_apy: float = 0.0,
    avg_block: int = 20,
    n_boot: int = 2000,
    seed: int = 42,
    annualization: int = CRYPTO_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Paired stationary bootstrap resampling identical indices for strategy and benchmark."""
    r_s = np.asarray(strat_returns, dtype=np.float64)
    r_b = np.asarray(bench_returns, dtype=np.float64)
    if len(r_s) != len(r_b):
        raise ValueError("Strategy and benchmark return series must have identical length.")

    n = len(r_s)
    rf = (1.0 + cash_apy) ** (1.0 / annualization) - 1.0
    exc_s = r_s - rf
    exc_b = r_b - rf
    sqrt_ann = math.sqrt(annualization)
    rng = np.random.default_rng(seed)

    delta_sr = np.empty(n_boot, dtype=np.float64)
    delta_mdd = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = _stationary_bootstrap_indices(n, avg_block=avg_block, rng=rng)
        es = exc_s[idx]
        eb = exc_b[idx]
        sds = float(np.std(es, ddof=1))
        sdb = float(np.std(eb, ddof=1))
        srs = float((np.mean(es) / sds) * sqrt_ann) if sds > 0 else 0.0
        srb = float((np.mean(eb) / sdb) * sqrt_ann) if sdb > 0 else 0.0
        delta_sr[b] = srs - srb

        eq_s = np.cumprod(1.0 + r_s[idx])
        eq_b = np.cumprod(1.0 + r_b[idx])
        mdd_s = float(np.min(eq_s / np.maximum.accumulate(eq_s) - 1.0))
        mdd_b = float(np.min(eq_b / np.maximum.accumulate(eq_b) - 1.0))
        # Positive delta_mdd means strategy had shallower (better) drawdown
        delta_mdd[b] = mdd_s - mdd_b

    obs_srs = float((np.mean(exc_s) / np.std(exc_s, ddof=1)) * sqrt_ann) if np.std(exc_s, ddof=1) > 0 else 0.0
    obs_srb = float((np.mean(exc_b) / np.std(exc_b, ddof=1)) * sqrt_ann) if np.std(exc_b, ddof=1) > 0 else 0.0
    eq_so = np.cumprod(1.0 + r_s)
    eq_bo = np.cumprod(1.0 + r_b)
    obs_mdd_s = float(np.min(eq_so / np.maximum.accumulate(eq_so) - 1.0))
    obs_mdd_b = float(np.min(eq_bo / np.maximum.accumulate(eq_bo) - 1.0))

    return {
        "delta_sharpe_obs": obs_srs - obs_srb,
        "delta_sharpe_ci95_lo": float(np.percentile(delta_sr, 2.5)),
        "delta_sharpe_ci95_hi": float(np.percentile(delta_sr, 97.5)),
        "p_strat_beats_bench_sharpe": float(np.mean(delta_sr > 0.0)),
        "delta_mdd_obs": obs_mdd_s - obs_mdd_b,
        "delta_mdd_ci95_lo": float(np.percentile(delta_mdd, 2.5)),
        "delta_mdd_ci95_hi": float(np.percentile(delta_mdd, 97.5)),
        "p_strat_beats_bench_mdd": float(np.mean(delta_mdd > 0.0)),
        "n_boot": int(n_boot),
        "avg_block": int(avg_block),
    }


def append_trial_log(
    config_hash: str,
    descricao: str,
    metrics: dict[str, Any],
    origem: str,
    log_path: Path = DEFAULT_TRIALS_LOG_PATH,
) -> pd.DataFrame:
    """Append one trial row to ``trials_log.csv`` (creating header if missing)."""
    if origem not in {"research", "sensitivity", "stress_test"}:
        raise ValueError(f"Invalid origem: {origem!r}")

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "descricao": descricao,
        "sharpe_oos_anual": float(metrics["sharpe_annual"]),
        "sr_diario": float(metrics["sr_diario"]),
        "cagr": float(metrics["cagr"]),
        "mdd": float(metrics["mdd"]),
        "turnover": float(metrics["turnover_annual"]),
        "origem": origem,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row], columns=list(TRIALS_LOG_COLUMNS))
    if log_path.exists():
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(log_path, index=False)
    return combined


def load_dsr_inputs_from_trials_log(
    n_trials_prior: int = 0,
    log_path: Path = DEFAULT_TRIALS_LOG_PATH,
) -> dict[str, Any]:
    """Deduplicate by ``config_hash`` and include ONLY ``research``/``sensitivity`` rows."""
    if not log_path.exists():
        return {
            "n_unique_eligible": 0,
            "n_trials_prior": int(n_trials_prior),
            "n_trials_total": int(n_trials_prior),
            "var_sr_daily": 0.0,
            "n_stress_excluded": 0,
        }

    df = pd.read_csv(log_path)
    eligible = df.loc[df["origem"].isin(ELIGIBLE_DSR_ORIGINS)].copy()
    n_stress = int((~df["origem"].isin(ELIGIBLE_DSR_ORIGINS)).sum())
    dedup = eligible.drop_duplicates(subset=["config_hash"], keep="last")
    n_unique = int(len(dedup))
    var_sr_d = float(np.var(dedup["sr_diario"].to_numpy(dtype=np.float64), ddof=1)) if n_unique >= 2 else 0.0

    return {
        "n_unique_eligible": n_unique,
        "n_trials_prior": int(n_trials_prior),
        "n_trials_total": int(n_unique + n_trials_prior),
        "var_sr_daily": var_sr_d,
        "n_stress_excluded": n_stress,
        "n_raw_rows": int(len(df)),
    }


def compute_regime_breakdown(
    bt: BacktestResult,
    cash_apy: float = 0.0,
) -> list[dict[str, Any]]:
    """Performance breakdown by calendar year plus explicit zero-fee regime slice."""
    rets = bt.daily_returns
    wr = bt.realized_weights
    rf = (1.0 + cash_apy) ** (1.0 / CRYPTO_DAYS_PER_YEAR) - 1.0

    def _slice_stats(label: str, mask: pd.Series) -> dict[str, Any]:
        r = rets.loc[mask].to_numpy(dtype=np.float64)
        w = wr.loc[mask].to_numpy(dtype=np.float64)
        if len(r) < 2:
            return {"regime": label, "n_days": int(len(r))}
        eq = np.cumprod(1.0 + r)
        tot = float(eq[-1] - 1.0)
        exc = r - rf
        sd = float(np.std(exc, ddof=1))
        sr = float((np.mean(exc) / sd) * math.sqrt(CRYPTO_DAYS_PER_YEAR)) if sd > 0 else 0.0
        mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
        return {
            "regime": label,
            "n_days": int(len(r)),
            "total_return": tot,
            "sharpe_annual": sr,
            "mdd": mdd,
            "avg_exposure": float(np.mean(w)),
        }

    rows: list[dict[str, Any]] = []
    for yr in sorted(rets.index.year.unique()):
        rows.append(_slice_stats(str(yr), rets.index.year == yr))

    zf_start = pd.Timestamp(ZERO_FEE_START, tz="UTC")
    zf_end = pd.Timestamp(ZERO_FEE_END, tz="UTC")
    zf_mask = (rets.index >= zf_start) & (rets.index <= zf_end)
    if zf_mask.any():
        rows.append(_slice_stats(f"Zero-Fee ({ZERO_FEE_START}..{ZERO_FEE_END})", zf_mask))
    return rows


def generate_research_charts(
    strategy_bt: BacktestResult,
    baselines: dict[str, BacktestResult],
    null_dist: dict[str, Any],
    strategy_sharpe_ann: float,
    benchmarks: dict[str, pd.Series],
    reports_dir: Path = REPORTS_DIR,
    synthetic: bool = False,
) -> list[Path]:
    """Generate mandatory Section 8.3 research PNG charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    wm = " [SYNTHETIC DATA]" if synthetic else ""
    idx = strategy_bt.equity.index

    # 1. Comparative equity curve (base 100, log scale)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(idx, strategy_bt.equity, label="Strategy (Official Mode A)", linewidth=2.0, color="#1f77b4")
    for name, label, style in [
        ("buy_and_hold", "Buy & Hold BTC", "--"),
        ("trend_sma200", "Trend (SMA 200)", "-."),
        ("vol_targeting", "Vol Targeting (40%)", ":"),
        ("trend_plus_vol", "Trend + Vol", "-."),
        ("linear_only", "Ridge Only", ":"),
    ]:
        if name in baselines:
            ax.plot(idx, baselines[name].equity, label=label, linestyle=style, alpha=0.85)

    for b_name, b_label in [("SP500", "S&P 500 (price idx, ffill plot)"), ("IBOV_USD", "IBOV USD (price idx, ffill plot)")]:
        if b_name in benchmarks:
            aligned = align_for_plotting(benchmarks[b_name], idx)
            if aligned.notna().all() and aligned.iloc[0] > 0:
                ax.plot(idx, 100.0 * aligned / aligned.iloc[0], label=b_label, linestyle="--", alpha=0.65)

    ax.set_yscale("log")
    ax.set_title(f"Comparative Equity Curve — Base 100, Log Scale{wm}")
    ax.set_ylabel("Equity (USD, log)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2)
    p1 = reports_dir / "equity_curve_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Drawdowns
    fig, ax = plt.subplots(figsize=(12, 4.8))
    best_bl_name = max(
        (k for k in baselines if k != "buy_and_hold"),
        key=lambda k: compute_strategy_metrics(baselines[k])["sharpe_annual"],
        default="trend_sma200",
    )
    for eq, label, lw in [
        (strategy_bt.equity, "Strategy (Official)", 1.8),
        (baselines["buy_and_hold"].equity, "Buy & Hold BTC", 1.2),
        (baselines[best_bl_name].equity, f"Best Baseline ({best_bl_name})", 1.2),
    ]:
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax.plot(idx, dd, label=label, linewidth=lw)
    ax.set_title(f"Drawdown Over Time (%){wm}")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    p2 = reports_dir / "drawdowns.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. BTC allocation over time (target, realized drift, and executed trades)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.fill_between(idx, 0, strategy_bt.realized_weights * 100.0, alpha=0.28, label="Realized Exposure (w/ drift)")
    ax.plot(idx, strategy_bt.target_weights * 100.0, linewidth=1.0, alpha=0.85, label="Target Weight (EMA)")
    t_mask = strategy_bt.trade_flags
    if t_mask.any():
        ax.scatter(
            idx[t_mask],
            strategy_bt.realized_weights[t_mask] * 100.0,
            s=10,
            color="#d62728",
            alpha=0.6,
            label=f"Executed Trades (n={int(t_mask.sum())})",
        )
    ax.set_ylim(-2, 105)
    ax.set_title(f"BTC Allocation Over Time (%){wm}")
    ax.set_ylabel("Weight (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    p3 = reports_dir / "allocation_evolution.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Target weight histogram + Circular block shift null Sharpe histogram
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].hist(strategy_bt.target_weights * 100.0, bins=25, color="#1f77b4", edgecolor="white", alpha=0.85)
    axes[0].set_title(f"Target Allocation Histogram (%){wm}")
    axes[0].set_xlabel("Target Weight (%)")
    axes[0].set_ylabel("Days")
    axes[0].grid(True, alpha=0.3)

    null_srs = null_dist["null_sharpes"]
    axes[1].hist(null_srs, bins=30, color="#7f7f7f", edgecolor="white", alpha=0.85, label="Circular Shift Null")
    axes[1].axvline(strategy_sharpe_ann, color="#d62728", linewidth=2.0, linestyle="--", label=f"Strategy SR={strategy_sharpe_ann:.2f}")
    pct_rank = float(np.mean(null_srs <= strategy_sharpe_ann) * 100.0)
    axes[1].set_title(f"Circular Block Shift Null Sharpe (pct={pct_rank:.1f}%){wm}")
    axes[1].set_xlabel("Annualized Sharpe")
    axes[1].set_ylabel("Frequency")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    p4 = reports_dir / "allocation_and_null_hist.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def generate_holdout_chart(
    strat_bt: BacktestResult,
    bh_bt: BacktestResult,
    reports_dir: Path = REPORTS_DIR,
) -> Path:
    """Generate separate hold-out equity curve chart with explicit low-power annotation."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(strat_bt.equity.index, strat_bt.equity, label="Strategy (Hold-out, cold start)", linewidth=2.0)
    ax.plot(bh_bt.equity.index, bh_bt.equity, label="Buy & Hold BTC (Hold-out)", linestyle="--", linewidth=1.5)
    ax.set_title("Hold-Out Equity Curve — Base 100 (Smoke Test Only)")
    ax.set_ylabel("Equity (USD)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    ax.text(
        0.02,
        0.05,
        "WARNING: Low statistical power (T ≈ 0.5 yr, SE(SR) ≈ 1.41, 95% CI ≈ ±2.8).\n"
        "Interpret as smoke test against catastrophic failure, NOT proof of edge.",
        transform=ax.transAxes,
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff3cd", "edgecolor": "#d39e00"},
    )
    out = reports_dir / "holdout_equity_curve.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
