"""Stationary feature engineering, causal clipping, and target construction (Prompt v2.3 Section 3).

Closed set of EXACTLY 12 stationary features (``FEATURES_12``). Every feature at
index ``t`` uses strictly information available up to the close of day ``t``
(00:00 UTC of ``t+1``).

Target index convention:
- Row ``t``: features known at close of day ``t``.
- Entry price: open of day ``t+1`` (``open.shift(-1)``).
- Exit price: open of day ``t+1+h`` (``open.shift(-(1 + h))``).
- Raw log return: ``y_raw[t, h] = ln(open[t+1+h] / open[t+1])``.
- Terminal ``h + 1`` rows have ``NaN`` in ``y_raw`` (no realizable exit inside the dataset).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from config import FEATURES_12

logger = logging.getLogger(__name__)

MAD_TO_STD_SCALE = 1.4826


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the closed set of 12 strictly causal stationary features.

    Parameters
    ----------
    df:
        Daily BTC/USDT DataFrame indexed chronologically (UTC) containing at least
        ``open``, ``high``, ``low``, ``close``, ``volume``, ``taker_buy_base_asset_volume``.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned to ``df.index`` with exactly ``FEATURES_12`` columns.
    """
    required = {"high", "low", "close", "volume", "taker_buy_base_asset_volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns for feature computation: {sorted(missing)}")

    close = df["close"].astype(np.float64)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    volume = df["volume"].astype(np.float64)
    taker_buy = df["taker_buy_base_asset_volume"].astype(np.float64)

    log_close = np.log(close)
    ret_1d = log_close.diff(1)
    ret_3d = log_close.diff(3)
    ret_7d = log_close.diff(7)
    ret_21d = log_close.diff(21)

    vol_7d = ret_1d.rolling(window=7, min_periods=7).std(ddof=1)
    vol_21d = ret_1d.rolling(window=21, min_periods=21).std(ddof=1)

    hl_log_sq = np.log(high / low) ** 2
    parkinson_factor = 1.0 / (4.0 * np.log(2.0))
    parkinson_7d = np.sqrt((parkinson_factor * hl_log_sq).rolling(window=7, min_periods=7).mean())

    sma_21 = close.rolling(window=21, min_periods=21).mean()
    sma_50 = close.rolling(window=50, min_periods=50).mean()
    sma_200 = close.rolling(window=200, min_periods=200).mean()

    dist_sma_21 = close / sma_21 - 1.0
    dist_sma_50 = close / sma_50 - 1.0
    dist_sma_200 = close / sma_200 - 1.0

    med_vol_20 = volume.rolling(window=20, min_periods=20).median()
    rel_volume = np.log(volume / med_vol_20)

    taker_buy_ratio = taker_buy / volume
    taker_buy_ratio_7d = taker_buy_ratio.rolling(window=7, min_periods=7).mean()

    feats = pd.DataFrame(
        {
            "ret_log_1d": ret_1d,
            "ret_log_3d": ret_3d,
            "ret_log_7d": ret_7d,
            "ret_log_21d": ret_21d,
            "vol_7d": vol_7d,
            "vol_21d": vol_21d,
            "parkinson_7d": parkinson_7d,
            "dist_sma_21": dist_sma_21,
            "dist_sma_50": dist_sma_50,
            "dist_sma_200": dist_sma_200,
            "rel_volume": rel_volume,
            "taker_buy_ratio_7d": taker_buy_ratio_7d,
        },
        index=df.index,
    )

    assert tuple(feats.columns) == FEATURES_12, "Feature set must match closed FEATURES_12."
    return feats


def build_raw_target(df: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Compute raw forward log return ``y_raw[t, h] = ln(open[t+1+h] / open[t+1])``.

    Row ``t`` uses features available at close of ``t``, enters at ``open[t+1]``,
    and exits at ``open[t+1+h]``. The last ``h + 1`` rows are ``NaN``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if "open" not in df.columns:
        raise ValueError("Missing 'open' column for target computation.")

    open_entry = df["open"].astype(np.float64).shift(-1)
    open_exit = df["open"].astype(np.float64).shift(-(1 + horizon))
    y_raw = np.log(open_exit / open_entry)
    y_raw.name = f"y_raw_h{horizon}"
    return y_raw


def build_binary_target(y_raw: pd.Series) -> pd.Series:
    """Binary classification label: 1 if ``y_raw > 0`` else 0 (preserving NaNs)."""
    y_bin = pd.Series(np.nan, index=y_raw.index, dtype=np.float64, name=f"y_bin_{y_raw.name}")
    valid = y_raw.notna()
    y_bin.loc[valid] = (y_raw.loc[valid] > 0.0).astype(np.float64)
    return y_bin


def winsorize_train_target(
    y_train_raw: np.ndarray | pd.Series,
    lower_pct: float = 0.01,
    upper_pct: float = 0.99,
) -> tuple[np.ndarray, float, float, float]:
    """Winsorize training target strictly using training quantiles.

    Returns ``(y_train_proc, lower_bound, upper_bound, mean_bias)`` where
    ``mean_bias = mean(y_train_proc) - mean(y_train_raw)``.
    """
    arr = np.asarray(y_train_raw, dtype=np.float64)
    if np.isnan(arr).any():
        raise ValueError("y_train_raw contains NaN values.")
    lo = float(np.quantile(arr, lower_pct))
    hi = float(np.quantile(arr, upper_pct))
    clipped = np.clip(arr, lo, hi)
    mean_bias = float(np.mean(clipped) - np.mean(arr))
    logger.info(
        "Train target winsorized to [%.6f, %.6f] (p%.0f/p%.0f); induced mean bias = %+.6f",
        lo,
        hi,
        lower_pct * 100,
        upper_pct * 100,
        mean_bias,
    )
    return clipped, lo, hi, mean_bias


class TrainOnlyClipper(BaseEstimator, TransformerMixin):
    """Causal feature outlier clipper fitted strictly on each training window.

    Supports:
    - ``method="percentile"``: clip to ``[quantile(lower_pct), quantile(upper_pct)]``.
    - ``method="mad"``: clip to ``median ± k * 1.4826 * MAD``. If ``MAD == 0`` for a
      column, falls back safely to no clipping (``[-inf, +inf]``) so constants are
      never collapsed or NaN-poisoned.
    """

    def __init__(
        self,
        method: str = "percentile",
        lower_pct: float = 0.01,
        upper_pct: float = 0.99,
        mad_k: float = 5.0,
    ) -> None:
        self.method = method
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct
        self.mad_k = mad_k

    def fit(self, X: Any, y: Any = None) -> TrainOnlyClipper:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        if np.isnan(arr).any():
            raise ValueError("TrainOnlyClipper.fit received NaN values.")

        if self.method == "percentile":
            self.lower_bounds_ = np.quantile(arr, self.lower_pct, axis=0)
            self.upper_bounds_ = np.quantile(arr, self.upper_pct, axis=0)
        elif self.method == "mad":
            medians = np.median(arr, axis=0)
            mads = np.median(np.abs(arr - medians), axis=0)
            scaled_mad = MAD_TO_STD_SCALE * mads
            lower = medians - self.mad_k * scaled_mad
            upper = medians + self.mad_k * scaled_mad
            zero_mask = mads == 0.0
            if np.any(zero_mask):
                logger.warning(
                    "TrainOnlyClipper(mad): %d feature(s) had MAD==0; skipping clipping for them.",
                    int(zero_mask.sum()),
                )
                lower[zero_mask] = -np.inf
                upper[zero_mask] = np.inf
            self.lower_bounds_ = lower
            self.upper_bounds_ = upper
        else:
            raise ValueError(f"Unknown clipping method: {self.method!r}")

        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "lower_bounds_"):
            raise RuntimeError("TrainOnlyClipper must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


def compute_feature_diagnostics(features: pd.DataFrame, df_ohlcv: pd.DataFrame) -> dict[str, Any]:
    """Compute correlation matrix, VIF (informational only), and ``rel_volume`` sensitivity.

    Does NOT remove any features. Compares official ``rel_volume = ln(vol / median_20(vol))``
    against ``vol / SMA_20(vol)`` around the 2022-07-08..2023-03-21 zero-fee regime.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    clean = features.dropna().astype(np.float64)
    corr = clean.corr()

    # Standardize before VIF with intercept for numerical stability
    x = (clean - clean.mean()) / clean.std(ddof=0)
    x_const = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=np.float64)])
    vifs: dict[str, float] = {}
    for i, col in enumerate(clean.columns):
        vifs[col] = float(variance_inflation_factor(x_const, i + 1))

    # Sensitivity check for rel_volume around zero-fee regime transitions
    volume = df_ohlcv["volume"].astype(np.float64)
    rel_vol_official = features["rel_volume"]
    rel_vol_sma_alt = volume / volume.rolling(20, min_periods=20).mean()

    zero_fee_mask = (
        df_ohlcv["is_zero_fee_regime"]
        if "is_zero_fee_regime" in df_ohlcv.columns
        else pd.Series(False, index=df_ohlcv.index)
    )
    transition_dates = [
        pd.Timestamp("2022-07-08", tz="UTC"),
        pd.Timestamp("2022-07-09", tz="UTC"),
        pd.Timestamp("2023-03-22", tz="UTC"),
        pd.Timestamp("2023-03-23", tz="UTC"),
    ]
    transitions: list[dict[str, Any]] = []
    for dt in transition_dates:
        if dt in df_ohlcv.index:
            transitions.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "volume": float(volume.loc[dt]),
                    "rel_volume_median_log": float(rel_vol_official.loc[dt]) if pd.notna(rel_vol_official.loc[dt]) else None,
                    "volume_over_sma20": float(rel_vol_sma_alt.loc[dt]) if pd.notna(rel_vol_sma_alt.loc[dt]) else None,
                }
            )

    valid_vol = rel_vol_official.notna() & rel_vol_sma_alt.notna()
    vol_sensitivity = {
        "official_std_all": float(rel_vol_official.loc[valid_vol].std()),
        "official_max_abs_all": float(rel_vol_official.loc[valid_vol].abs().max()),
        "alt_std_all": float(rel_vol_sma_alt.loc[valid_vol].std()),
        "alt_max_all": float(rel_vol_sma_alt.loc[valid_vol].max()),
        "official_std_zero_fee": float(rel_vol_official.loc[valid_vol & zero_fee_mask].std()) if (valid_vol & zero_fee_mask).any() else None,
        "alt_std_zero_fee": float(rel_vol_sma_alt.loc[valid_vol & zero_fee_mask].std()) if (valid_vol & zero_fee_mask).any() else None,
        "transitions": transitions,
    }

    return {
        "n_valid_rows": int(len(clean)),
        "first_valid_date": clean.index.min().strftime("%Y-%m-%d"),
        "last_valid_date": clean.index.max().strftime("%Y-%m-%d"),
        "corr_matrix": corr,
        "vif": vifs,
        "rel_volume_sensitivity": vol_sensitivity,
    }
