"""Phase 1 tests: calendar alignment, dynamic timestamps, no synthetic fallback, and freezing.

Covers Prompt v2.3 tests #13, #14, #15, and #18 (strictly offline with mocks and tmp_path).
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests

from config import CRYPTO_DAYS_PER_YEAR, DEFAULT_CONFIG, EQUITY_DAYS_PER_YEAR
from src.data_loader import (
    DataDownloadError,
    DataIntegrityError,
    align_for_plotting,
    compute_file_sha256,
    compute_ibov_usd,
    compute_native_metrics,
    filter_and_validate_btc,
    flatten_yfinance_columns,
    load_frozen_btc,
    load_or_download_btc,
    parse_binance_timestamp,
    save_frozen_btc,
)


def _make_synthetic_ohlcv(start: str = "2024-12-20", periods: int = 30) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="D", tz="UTC")
    base = 50_000.0 + np.arange(periods, dtype=np.float64) * 100.0
    return pd.DataFrame(
        {
            "open_time": dates,
            "close_time": dates + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1),
            "open": base,
            "high": base + 500.0,
            "low": base - 400.0,
            "close": base + 50.0,
            "volume": np.full(periods, 1000.0),
            "quote_asset_volume": np.full(periods, 5e7),
            "number_of_trades": np.full(periods, 50_000, dtype=np.int64),
            "taker_buy_base_asset_volume": np.full(periods, 510.0),
            "taker_buy_quote_asset_volume": np.full(periods, 2.55e7),
        },
        index=dates,
    )


def test_13_dynamic_timestamp_parser_ms_and_us() -> None:
    """Test 13: Parse 13-digit ms (pre-2025) and 16-digit us (2025+) without corruption."""
    dt_2024 = pd.Timestamp("2024-12-31 00:00:00", tz="UTC")
    dt_2025 = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    dt_2026 = pd.Timestamp("2026-12-19 23:59:59.999000", tz="UTC")

    ts_ms_2024 = int(dt_2024.timestamp() * 1_000)
    ts_us_2025 = int(dt_2025.timestamp() * 1_000_000)
    ts_us_2026 = int(dt_2026.timestamp() * 1_000_000)

    assert len(str(ts_ms_2024)) == 13
    assert len(str(ts_us_2025)) == 16
    assert len(str(ts_us_2026)) == 16

    parsed = parse_binance_timestamp([ts_ms_2024, ts_us_2025, ts_us_2026])
    assert str(parsed.tz) == "UTC"
    assert parsed[0] == dt_2024
    assert parsed[1] == dt_2025
    assert parsed[2] == dt_2026


def test_14_benchmark_alignment_and_native_sortino() -> None:
    """Test 14: Native 252-day metrics avoid weekend Sortino penalty when cash_apy > 0."""
    # Equity series with strictly positive return on every trading day (Mon-Fri)
    b_dates = pd.bdate_range("2025-01-01", periods=100, tz="UTC")
    eq_prices = pd.Series(100.0 * (1.001 ** np.arange(len(b_dates))), index=b_dates, name="SP500")

    native_m = compute_native_metrics(eq_prices, annualization_factor=EQUITY_DAYS_PER_YEAR, cash_apy=0.05)
    assert native_m["annualization_factor"] == 252.0
    # Every daily equity return (+0.1%) exceeds rf_252 (~0.019%), so zero downside
    assert native_m["sortino"] == 0.0  # downside_rms == 0 -> guarded to 0.0

    # Forward-filled onto 365-day calendar creates 0% weekend excess returns < 0!
    btc_dates = pd.date_range(b_dates.min(), b_dates.max(), freq="D", tz="UTC")
    aligned = align_for_plotting(eq_prices, btc_dates)
    assert aligned.index.equals(btc_dates)
    assert not aligned.isna().any()
    assert aligned.index.max() <= btc_dates.max()

    wrong_ffill_m = compute_native_metrics(aligned, annualization_factor=CRYPTO_DAYS_PER_YEAR, cash_apy=0.05)
    # Contrast: weekend zeros create negative excess returns under cash_apy=0.05
    ffill_rets = aligned.pct_change().dropna().to_numpy()
    rf_365 = (1.0 + 0.05) ** (1.0 / 365.0) - 1.0
    assert int((ffill_rets - rf_365 < 0).sum()) > 0
    assert np.isfinite(wrong_ffill_m["sortino"])

    # Also test MultiIndex flattening from yfinance
    cols = pd.MultiIndex.from_tuples([("Close", "^GSPC"), ("Open", "^GSPC")])
    mi_df = pd.DataFrame([[100.0, 99.0], [101.0, 100.0]], index=b_dates[:2], columns=cols)
    flat = flatten_yfinance_columns(mi_df)
    assert list(flat.columns) == ["Close", "Open"]

    # Also test ^BVSP / USDBRL=X FX forward-fill counter
    bvsp = pd.Series([120_000.0, 121_000.0, 122_000.0], index=b_dates[:3])
    fx = pd.Series([5.0, 5.1], index=[b_dates[0], b_dates[2]])  # missing middle date
    ibov_usd, n_filled = compute_ibov_usd(bvsp, fx)
    assert n_filled == 1
    assert len(ibov_usd) == 3
    assert np.isclose(ibov_usd.iloc[1], 121_000.0 / 5.0)


def test_15_no_silent_synthetic_fallback(tmp_path) -> None:
    """Test 15: Network error with allow_synthetic=False raises explicit exception."""
    mock_session = MagicMock(spec=requests.Session)
    mock_session.get.side_effect = requests.ConnectionError("Network unreachable (mock)")

    parquet_path = tmp_path / "btc.parquet"
    meta_path = tmp_path / "btc.meta.json"
    cfg = DEFAULT_CONFIG.with_overrides(allow_synthetic=False)

    with pytest.raises(DataDownloadError, match="Synthetic fallback is disabled"):
        load_or_download_btc(
            config=cfg,
            parquet_path=parquet_path,
            meta_path=meta_path,
            session=mock_session,
        )
    assert not parquet_path.exists()
    assert not meta_path.exists()


def test_18_forming_candle_end_date_and_parquet_hash(tmp_path) -> None:
    """Test 18: Drop forming candle, enforce end_date, verify frozen SHA-256."""
    df = _make_synthetic_ohlcv(start="2026-12-01", periods=20)  # 2026-12-01 .. 2026-12-20
    # Mark 2026-12-20 as still forming relative to now_utc
    now_utc = datetime(2026, 12, 20, 14, 0, 0, tzinfo=timezone.utc)
    df.loc[pd.Timestamp("2026-12-20", tz="UTC"), "close_time"] = pd.Timestamp(
        "2026-12-20 23:59:59.999000", tz="UTC"
    )

    cleaned = filter_and_validate_btc(df, end_date="2026-12-19", now_utc=now_utc)
    assert cleaned.index.max() == pd.Timestamp("2026-12-19", tz="UTC")
    assert len(cleaned) == 19
    assert "is_zero_fee_regime" in cleaned.columns

    # Requesting end_date after the last closed candle must raise
    with pytest.raises(DataIntegrityError, match="after the last closed candle"):
        filter_and_validate_btc(df, end_date="2026-12-20", now_utc=now_utc)

    # Gap must raise (no silent forward-fill)
    gapped = df.drop(pd.Timestamp("2026-12-10", tz="UTC"))
    with pytest.raises(DataIntegrityError, match="Missing 1 daily BTC candle"):
        filter_and_validate_btc(gapped, end_date="2026-12-19", now_utc=now_utc)

    # Freeze & verify SHA-256
    pq_path = tmp_path / "btc_usdt_1d.parquet"
    meta_path = tmp_path / "btc_usdt_1d.meta.json"
    meta = save_frozen_btc(cleaned, end_date="2026-12-19", parquet_path=pq_path, meta_path=meta_path)
    assert meta["sha256"] == compute_file_sha256(pq_path)

    reloaded, reloaded_meta = load_frozen_btc("2026-12-19", parquet_path=pq_path, meta_path=meta_path)
    assert len(reloaded) == 19
    assert reloaded_meta["sha256"] == meta["sha256"]

    # Tampering must be detected
    pq_path.write_bytes(pq_path.read_bytes() + b"corrupt")
    with pytest.raises(DataIntegrityError, match="SHA-256 mismatch"):
        load_frozen_btc("2026-12-19", parquet_path=pq_path, meta_path=meta_path)


def test_config_hash_excludes_n_trials_prior() -> None:
    """config_hash ignores n_trials_prior and changes when official params change."""
    c0 = DEFAULT_CONFIG.with_overrides(n_trials_prior=0)
    c5 = DEFAULT_CONFIG.with_overrides(n_trials_prior=5)
    assert c0.config_hash == c5.config_hash

    c_mod = DEFAULT_CONFIG.with_overrides(ridge_alpha=50.0)
    assert c_mod.config_hash != c0.config_hash
