"""Data loading, validation, freezing, and benchmark alignment (Prompt v2.3 Section 2).

Key guarantees:
- Downloads BTC/USDT 1d full klines from ``data.binance.vision`` (verifying SHA-256
  against ``.CHECKSUM``) for closed months and daily archives / Binance REST ``klines``
  for the partial current month.
- Dynamic timestamp parser handling both milliseconds (13 digits, pre-2025) and
  microseconds (16 digits, 2025+), normalized to ``datetime64[ns, UTC]``.
- Drops forming candles (``close_time > now(UTC)``) and rows after ``end_date``;
  fails explicitly if ``end_date`` is after the last closed candle.
- Never silently forward-fills BTC gaps or silently falls back to synthetic data.
- Freezes data to Parquet + ``.meta.json`` with SHA-256 integrity verification.
- Computes benchmark metrics in their native 252-trading-day calendar and aligns to
  the 365-day BTC calendar strictly for visual plotting.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from config import (
    BENCHMARK_TICKERS,
    BINANCE_REST_KLINES,
    BINANCE_VISION_BASE,
    CRYPTO_DAYS_PER_YEAR,
    DEFAULT_BENCHMARKS_META_PATH,
    DEFAULT_BENCHMARKS_PATH,
    DEFAULT_CONFIG,
    DEFAULT_META_PATH,
    DEFAULT_PARQUET_PATH,
    EQUITY_DAYS_PER_YEAR,
    KLINE_COLUMNS,
    LOADER_VERSION,
    ZERO_FEE_END,
    ZERO_FEE_START,
    Config,
)

logger = logging.getLogger(__name__)

# Threshold separating 13-digit ms timestamps from 16-digit us timestamps
TIMESTAMP_US_THRESHOLD = 1e14

NUMERIC_KLINE_COLS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
)


class DataIntegrityError(RuntimeError):
    """Raised when BTC/USDT data fails integrity, completeness, or freeze checks."""


class DataDownloadError(RuntimeError):
    """Raised when downloading real market data fails and synthetic fallback is disallowed."""


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_binance_timestamp(values: pd.Series | np.ndarray | list[Any]) -> pd.DatetimeIndex:
    """Parse Binance integer timestamps dynamically (ms vs us) into UTC ``DatetimeIndex``.

    Pre-2025 Binance spot archives use milliseconds (13 digits, ``< 1e14``).
    From 2025-01-01 onward they use microseconds (16 digits, ``>= 1e14``).
    Mixed series (spanning 2024->2025) are supported element-wise.
    """
    raw = pd.to_numeric(pd.Series(values), errors="raise").to_numpy(dtype=np.int64)
    if raw.size == 0:
        return pd.DatetimeIndex([], tz="UTC")

    is_us = raw >= int(TIMESTAMP_US_THRESHOLD)
    ns_values = np.empty(raw.shape[0], dtype=np.int64)
    if np.any(~is_us):
        ns_values[~is_us] = raw[~is_us] * 1_000_000
    if np.any(is_us):
        ns_values[is_us] = raw[is_us] * 1_000

    return pd.DatetimeIndex(pd.to_datetime(ns_values, unit="ns", utc=True))


def add_zero_fee_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with diagnostic boolean column ``is_zero_fee_regime``."""
    out = df.copy()
    start_ts = pd.Timestamp(ZERO_FEE_START, tz="UTC")
    end_ts = pd.Timestamp(ZERO_FEE_END, tz="UTC")
    out["is_zero_fee_regime"] = (out.index >= start_ts) & (out.index <= end_ts)
    return out


def parse_kline_rows(rows: list[list[Any]] | pd.DataFrame) -> pd.DataFrame:
    """Convert raw headerless Binance kline rows into a typed, UTC-indexed DataFrame."""
    if isinstance(rows, pd.DataFrame):
        if rows.shape[1] < 11:
            raise DataIntegrityError(f"Expected >= 11 kline columns, got {rows.shape[1]}")
        df = rows.iloc[:, :12].copy()
        df.columns = list(KLINE_COLUMNS[: df.shape[1]])
    else:
        if not rows:
            raise DataIntegrityError("No kline rows to parse.")
        df = pd.DataFrame(rows, columns=list(KLINE_COLUMNS))

    open_idx = parse_binance_timestamp(df["open_time"])
    close_idx = parse_binance_timestamp(df["close_time"])

    out = pd.DataFrame(index=open_idx.normalize())
    out.index.name = "date"
    out["open_time"] = open_idx
    out["close_time"] = close_idx
    for col in NUMERIC_KLINE_COLS:
        out[col] = pd.to_numeric(df[col], errors="raise").astype(np.float64).to_numpy()
    out["number_of_trades"] = out["number_of_trades"].astype(np.int64)
    return out


def filter_and_validate_btc(
    df: pd.DataFrame,
    end_date: str,
    now_utc: datetime | None = None,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Drop forming candles, enforce ``end_date``, and run strict BTC integrity checks.

    Never forward-fills missing days. Raises ``DataIntegrityError`` on any gap,
    duplicate, non-positive price, negative volume, or insufficient history.
    """
    if df.empty:
        raise DataIntegrityError("BTC DataFrame is empty.")

    now_ts = pd.Timestamp(now_utc if now_utc is not None else datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")

    end_ts = pd.Timestamp(end_date, tz="UTC")
    work = df.copy()

    if work.index.tz is None:
        raise DataIntegrityError("BTC DataFrame index must be timezone-aware UTC.")
    work.index = work.index.tz_convert("UTC").normalize()

    if "close_time" in work.columns:
        ct = pd.to_datetime(work["close_time"], utc=True)
        n_forming = int((ct > now_ts).sum())
        if n_forming > 0:
            logger.info("Dropping %d forming candle(s) with close_time > %s", n_forming, now_ts.isoformat())
            work = work.loc[ct <= now_ts].copy()
        work["close_time"] = pd.to_datetime(work["close_time"], utc=True)

    if work.empty:
        raise DataIntegrityError("No closed candles remain after dropping forming candles.")

    last_closed_date = work.index.max()
    if end_ts > last_closed_date:
        raise DataIntegrityError(
            f"Requested end_date ({end_ts.date()}) is after the last closed candle "
            f"({last_closed_date.date()})."
        )

    # Filter upper bound strictly by end_date (and open_time <= end_date end-of-day)
    work = work.loc[work.index <= end_ts].copy()
    if start_date is not None:
        start_ts = pd.Timestamp(start_date, tz="UTC")
        work = work.loc[work.index >= start_ts].copy()

    if work.empty:
        raise DataIntegrityError("No BTC rows remain in [start_date, end_date].")

    # Duplicate check (before sorting)
    if work.index.has_duplicates:
        dups = work.index[work.index.duplicated()].unique().strftime("%Y-%m-%d").tolist()
        raise DataIntegrityError(f"Duplicate dates detected in BTC data: {dups[:10]}")

    # Strict chronological ordering check
    if not work.index.is_monotonic_increasing:
        logger.warning("BTC index was not sorted chronologically; sorting strictly.")
        work = work.sort_index()

    # Check for missing calendar days (BTC trades 365 days/year)
    expected = pd.date_range(work.index.min(), work.index.max(), freq="D", tz="UTC")
    missing = expected.difference(work.index)
    if len(missing) > 0:
        sample = missing[:10].strftime("%Y-%m-%d").tolist()
        raise DataIntegrityError(
            f"Missing {len(missing)} daily BTC candle(s); silent forward-fill is prohibited. "
            f"First missing dates: {sample}"
        )

    # Price / volume sanity checks
    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        if work[col].isna().any():
            raise DataIntegrityError(f"NaN values found in BTC column '{col}'.")
        if (work[col] <= 0).any():
            raise DataIntegrityError(f"Non-positive values found in BTC column '{col}'.")

    vol_cols = [c for c in ("volume", "quote_asset_volume", "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume") if c in work.columns]
    for col in vol_cols:
        if work[col].isna().any():
            raise DataIntegrityError(f"NaN values found in BTC column '{col}'.")
        if (work[col] <= 0).any() and col == "volume":
            raise DataIntegrityError("Non-positive values found in BTC 'volume'.")
        if (work[col] < 0).any():
            raise DataIntegrityError(f"Negative values found in BTC column '{col}'.")

    if (work["high"] < work["low"]).any():
        raise DataIntegrityError("Found BTC candle(s) with high < low.")

    work = add_zero_fee_flag(work)
    return work


def _verify_zip_checksum(zip_bytes: bytes, checksum_url: str, session: requests.Session, timeout: int = 30) -> None:
    """Validate a downloaded Binance Vision zip against its ``.CHECKSUM`` SHA-256 file."""
    resp = session.get(checksum_url, timeout=timeout)
    resp.raise_for_status()
    expected_hash = resp.text.strip().split()[0].lower()
    actual_hash = hashlib.sha256(zip_bytes).hexdigest().lower()
    if actual_hash != expected_hash:
        raise DataIntegrityError(
            f"Checksum mismatch for {checksum_url}: expected {expected_hash}, got {actual_hash}"
        )


def _read_kline_zip(zip_bytes: bytes) -> pd.DataFrame:
    """Read a single headerless Binance Vision kline CSV zip archive."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if len(csv_names) != 1:
            raise DataIntegrityError(f"Expected 1 CSV in zip, found {csv_names}")
        with zf.open(csv_names[0]) as csv_file:
            raw_df = pd.read_csv(csv_file, header=None)
    return parse_kline_rows(raw_df)


def _download_monthly_archives(
    symbol: str,
    interval: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    session: requests.Session,
) -> tuple[list[pd.DataFrame], pd.Timestamp]:
    """Download closed monthly archives from ``data.binance.vision`` up to last full month."""
    frames: list[pd.DataFrame] = []
    # A month is closed if its last day <= end_ts (and strictly before current UTC month)
    cur_month_start = pd.Timestamp(start_ts.year, start_ts.month, 1, tz="UTC")
    last_complete_month_end = pd.Timestamp(end_ts.year, end_ts.month, 1, tz="UTC") - pd.Timedelta(days=1)
    if end_ts.is_month_end:
        last_complete_month_end = end_ts

    month_cursor = cur_month_start
    last_covered = start_ts - pd.Timedelta(days=1)

    while month_cursor <= last_complete_month_end:
        ym = month_cursor.strftime("%Y-%m")
        base_name = f"{symbol}-{interval}-{ym}"
        zip_url = f"{BINANCE_VISION_BASE}/monthly/klines/{symbol}/{interval}/{base_name}.zip"
        chk_url = f"{zip_url}.CHECKSUM"
        resp = session.get(zip_url, timeout=60)
        if resp.status_code == 404:
            logger.info("Monthly archive %s not found on Binance Vision; stopping monthly loop.", base_name)
            break
        resp.raise_for_status()
        zip_bytes = resp.content
        _verify_zip_checksum(zip_bytes, chk_url, session)
        frames.append(_read_kline_zip(zip_bytes))
        last_covered = (month_cursor + pd.offsets.MonthEnd(0)).normalize()
        month_cursor = (last_covered + pd.Timedelta(days=1)).normalize()

    return frames, last_covered


def _download_rest_klines(
    symbol: str,
    interval: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    session: requests.Session,
) -> pd.DataFrame:
    """Paginate Binance public REST ``/api/v3/klines`` for a date range (limit=1000)."""
    rows: list[list[Any]] = []
    cursor_ms = int(start_ts.timestamp() * 1000)
    end_ms = int((end_ts + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)).timestamp() * 1000)

    while cursor_ms <= end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor_ms,
            "endTime": end_ms,
            "limit": 1000,
        }
        resp = session.get(BINANCE_REST_KLINES, params=params, timeout=30)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        next_cursor = last_open_ms + 86_400_000
        if next_cursor <= cursor_ms:
            break
        cursor_ms = next_cursor
        if len(batch) < 1000:
            break

    if not rows:
        raise DataDownloadError(f"Binance REST returned no klines for {start_ts.date()}..{end_ts.date()}.")
    return parse_kline_rows(rows)


def download_btc_usdt_daily(
    config: Config = DEFAULT_CONFIG,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download BTC/USDT 1d klines from ``data.binance.vision`` + REST tail for partial month."""
    start_ts = pd.Timestamp(config.start_date, tz="UTC")
    end_ts = pd.Timestamp(config.end_date, tz="UTC")
    http = session if session is not None else requests.Session()
    frames: list[pd.DataFrame] = []

    try:
        monthly_frames, last_covered = _download_monthly_archives(
            config.symbol, config.interval, start_ts, end_ts, http
        )
        frames.extend(monthly_frames)
        logger.info("Downloaded %d monthly archive(s) from data.binance.vision (through %s).", len(monthly_frames), last_covered.date())
    except Exception as exc:
        logger.warning("data.binance.vision download failed (%s); falling back to Binance REST klines.", exc)
        frames = []
        last_covered = start_ts - pd.Timedelta(days=1)

    if last_covered < end_ts:
        tail_start = last_covered + pd.Timedelta(days=1)
        logger.info("Fetching %s..%s via Binance REST API (klines).", tail_start.date(), end_ts.date())
        try:
            tail_df = _download_rest_klines(config.symbol, config.interval, tail_start, end_ts, http)
            frames.append(tail_df)
        except Exception as exc:
            # Try daily archives on Binance Vision before giving up
            logger.warning("Binance REST tail failed (%s); trying daily archives on data.binance.vision.", exc)
            day_cursor = tail_start
            while day_cursor <= end_ts:
                ds = day_cursor.strftime("%Y-%m-%d")
                zip_url = f"{BINANCE_VISION_BASE}/daily/klines/{config.symbol}/{config.interval}/{config.symbol}-{config.interval}-{ds}.zip"
                resp = http.get(zip_url, timeout=30)
                if resp.status_code != 200:
                    raise DataDownloadError(
                        f"Failed to download BTC/USDT data for {ds} from both REST and data.binance.vision."
                    ) from exc
                _verify_zip_checksum(resp.content, f"{zip_url}.CHECKSUM", http)
                frames.append(_read_kline_zip(resp.content))
                day_cursor += pd.Timedelta(days=1)

    if not frames:
        raise DataDownloadError("No BTC/USDT data frames were downloaded.")

    combined = pd.concat(frames, axis=0)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return filter_and_validate_btc(combined, end_date=config.end_date, start_date=config.start_date)


def generate_synthetic_btc(
    start_date: str = "2018-01-01",
    end_date: str = "2026-12-19",
    seed: int = 42,
) -> pd.DataFrame:
    """Explicitly gated synthetic BTC/USDT generator (random walk with realistic vol).

    Must ONLY be invoked when ``allow_synthetic=True``. Never called as a silent fallback.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
    n = len(dates)
    daily_rets = rng.normal(loc=0.0005, scale=0.035, size=n)
    close = 10_000.0 * np.exp(np.cumsum(daily_rets))
    open_p = np.concatenate([[10_000.0], close[:-1]])
    spread = np.abs(rng.normal(0.015, 0.01, size=n))
    high = np.maximum(open_p, close) * (1.0 + spread)
    low = np.minimum(open_p, close) * (1.0 - spread * 0.8)
    volume = rng.lognormal(mean=10.5, sigma=0.5, size=n)
    taker_ratio = np.clip(rng.normal(0.50, 0.05, size=n), 0.1, 0.9)

    df = pd.DataFrame(
        {
            "open_time": dates,
            "close_time": dates + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1),
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_asset_volume": volume * close,
            "number_of_trades": rng.integers(100_000, 2_000_000, size=n),
            "taker_buy_base_asset_volume": volume * taker_ratio,
            "taker_buy_quote_asset_volume": volume * taker_ratio * close,
        },
        index=dates,
    )
    df.index.name = "date"
    df = add_zero_fee_flag(df)
    df.attrs["synthetic"] = True
    return df


def save_frozen_btc(
    df: pd.DataFrame,
    end_date: str,
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Save BTC DataFrame to Parquet and write frozen ``meta.json`` with SHA-256."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(parquet_path, engine="pyarrow", index=True)
    sha256 = compute_file_sha256(parquet_path)

    meta = {
        "sha256": sha256,
        "end_date": end_date,
        "rows": int(len(df)),
        "first_date": df.index.min().strftime("%Y-%m-%d"),
        "last_date": df.index.max().strftime("%Y-%m-%d"),
        "columns": list(df.columns),
        "loader_version": LOADER_VERSION,
        "synthetic": bool(synthetic),
        "zero_fee_rows": int(df["is_zero_fee_regime"].sum()) if "is_zero_fee_regime" in df.columns else 0,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("Saved frozen BTC dataset (%d rows) to %s (sha256=%s...)", len(df), parquet_path, sha256[:12])
    return meta


def load_frozen_btc(
    end_date: str,
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reload frozen BTC Parquet and strictly verify SHA-256 and ``end_date``."""
    if not parquet_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Frozen BTC files not found: {parquet_path}, {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = compute_file_sha256(parquet_path)
    if actual_sha != meta.get("sha256"):
        raise DataIntegrityError(
            f"Parquet SHA-256 mismatch for {parquet_path}: expected {meta.get('sha256')}, got {actual_sha}"
        )
    if meta.get("end_date") != end_date:
        raise DataIntegrityError(
            f"Frozen dataset end_date ({meta.get('end_date')}) differs from requested ({end_date})."
        )

    df = pd.read_parquet(parquet_path, engine="pyarrow")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.attrs["synthetic"] = bool(meta.get("synthetic", False))
    return df, meta


def load_or_download_btc(
    config: Config = DEFAULT_CONFIG,
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    allow_synthetic: bool | None = None,
    force_download: bool = False,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load frozen Parquet if valid; otherwise download real data (no silent synthetic fallback)."""
    use_synth = config.allow_synthetic if allow_synthetic is None else allow_synthetic

    if not force_download and parquet_path.exists() and meta_path.exists():
        df, meta = load_frozen_btc(config.end_date, parquet_path=parquet_path, meta_path=meta_path)
        if meta.get("synthetic") and not use_synth:
            raise DataIntegrityError(
                "Frozen Parquet on disk is marked SYNTHETIC DATA, but allow_synthetic=False."
            )
        logger.info("Reusing frozen BTC dataset from %s (sha256=%s...)", parquet_path, meta["sha256"][:12])
        return df, meta

    try:
        df = download_btc_usdt_daily(config=config, session=session)
        meta = save_frozen_btc(df, end_date=config.end_date, parquet_path=parquet_path, meta_path=meta_path, synthetic=False)
        return df, meta
    except Exception as exc:
        if not use_synth:
            raise DataDownloadError(
                f"BTC/USDT download failed ({exc}). Synthetic fallback is disabled (allow_synthetic=False)."
            ) from exc
        logger.warning("SYNTHETIC DATA mode explicitly enabled; generating synthetic BTC/USDT series.")
        df = generate_synthetic_btc(config.start_date, config.end_date, seed=config.random_state)
        meta = save_frozen_btc(df, end_date=config.end_date, parquet_path=parquet_path, meta_path=meta_path, synthetic=True)
        return df, meta


def flatten_yfinance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten ``MultiIndex`` columns returned by recent ``yfinance`` versions."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(col[0]) for col in out.columns]
    return out


def normalize_to_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a benchmark DataFrame index to timezone-aware UTC dates."""
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    out.index = idx.normalize()
    out.index.name = "date"
    return out[~out.index.duplicated(keep="last")].sort_index()


def compute_ibov_usd(
    bvsp_close: pd.Series,
    usdbrl_close: pd.Series,
) -> tuple[pd.Series, int]:
    """Convert ``^BVSP`` to USD via ``USDBRL=X`` with explicit UTC alignment.

    Forward-fills ONLY ``USDBRL=X`` onto B3 trading dates where FX is missing,
    and returns ``(ibov_usd_series, n_fx_ffilled)``.
    """
    bvsp = normalize_to_utc_index(bvsp_close.to_frame("bvsp"))["bvsp"]
    fx = normalize_to_utc_index(usdbrl_close.to_frame("fx"))["fx"]

    union_idx = bvsp.index.union(fx.index).sort_values()
    fx_reindexed = fx.reindex(union_idx)
    fx_aligned_raw = fx_reindexed.reindex(bvsp.index)
    missing_before = int(fx_aligned_raw.isna().sum())

    fx_ffilled = fx_reindexed.ffill().reindex(bvsp.index)
    still_missing = int(fx_ffilled.isna().sum())
    n_filled = missing_before - still_missing
    if n_filled > 0:
        logger.info("Forward-filled USDBRL=X on %d B3 trading date(s) for ^BVSP/USDBRL=X.", n_filled)

    valid = bvsp.notna() & fx_ffilled.notna() & (fx_ffilled > 0)
    ibov_usd = (bvsp.loc[valid] / fx_ffilled.loc[valid]).rename("IBOV_USD")
    return ibov_usd, n_filled


def download_benchmarks(
    config: Config = DEFAULT_CONFIG,
    tickers: tuple[str, ...] = BENCHMARK_TICKERS,
    benchmarks_path: Path = DEFAULT_BENCHMARKS_PATH,
    benchmarks_meta_path: Path = DEFAULT_BENCHMARKS_META_PATH,
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Download S&P 500, Ibovespa, and USDBRL=X via ``yfinance``.

    Warns and continues if any benchmark fails (unlike BTC, which is fatal).
    Records the exact ``yfinance`` version and total-return dividend disclaimer.
    """
    import yfinance as yf  # lazy import to keep offline tests lightweight

    yf_version = getattr(yf, "__version__", "unknown")
    logger.info("Downloading benchmarks via yfinance==%s: %s", yf_version, tickers)

    end_exclusive = (pd.Timestamp(config.end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw_series: dict[str, pd.Series] = {}
    status: dict[str, str] = {}

    for ticker in tickers:
        try:
            df = yf.download(
                ticker,
                start=config.start_date,
                end=end_exclusive,
                auto_adjust=True,
                progress=False,
            )
            if df is None or df.empty:
                logger.warning("Benchmark %s returned empty data; marking unavailable.", ticker)
                status[ticker] = "unavailable_empty"
                continue
            df = flatten_yfinance_columns(df)
            df = normalize_to_utc_index(df)
            df = df.loc[df.index <= pd.Timestamp(config.end_date, tz="UTC")]
            if "Close" not in df.columns:
                logger.warning("Benchmark %s missing 'Close' column; marking unavailable.", ticker)
                status[ticker] = "unavailable_no_close"
                continue
            raw_series[ticker] = df["Close"].dropna().astype(np.float64).rename(ticker)
            status[ticker] = f"ok ({len(raw_series[ticker])} rows)"
        except Exception as exc:
            logger.warning("Failed to download benchmark %s (%s); continuing.", ticker, exc)
            status[ticker] = f"unavailable_error: {exc}"

    series_map: dict[str, pd.Series] = {}
    if "^GSPC" in raw_series:
        series_map["SP500"] = raw_series["^GSPC"].rename("SP500")

    fx_filled = 0
    if "^BVSP" in raw_series and "USDBRL=X" in raw_series:
        ibov_usd, fx_filled = compute_ibov_usd(raw_series["^BVSP"], raw_series["USDBRL=X"])
        series_map["IBOV_USD"] = ibov_usd
        status["IBOV_USD"] = f"ok ({len(ibov_usd)} rows, fx_ffilled={fx_filled})"
    else:
        status["IBOV_USD"] = "unavailable_missing_component"

    meta = {
        "yfinance_version": yf_version,
        "tickers_status": status,
        "fx_ffilled_dates": fx_filled,
        "dividend_warning": (
            "^GSPC and ^BVSP are price indices (excluding dividends), which understates "
            "long-horizon equity total returns relative to BTC/USDT."
        ),
        "end_date": config.end_date,
    }

    if series_map:
        benchmarks_path.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.concat(series_map.values(), axis=1).sort_index()
        combined.to_parquet(benchmarks_path, engine="pyarrow", index=True)
        benchmarks_meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    return series_map, meta


def load_benchmarks(
    benchmarks_path: Path = DEFAULT_BENCHMARKS_PATH,
    benchmarks_meta_path: Path = DEFAULT_BENCHMARKS_META_PATH,
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Reload cached benchmarks Parquet if present."""
    if not benchmarks_path.exists() or not benchmarks_meta_path.exists():
        return {}, {"status": "not_downloaded"}
    df = pd.read_parquet(benchmarks_path, engine="pyarrow")
    df = normalize_to_utc_index(df)
    meta = json.loads(benchmarks_meta_path.read_text(encoding="utf-8"))
    return {col: df[col].dropna() for col in df.columns}, meta


def align_for_plotting(series: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
    """Forward-fill a benchmark strictly onto ``target_index`` (365-day BTC calendar) for plots ONLY.

    Never pass the output of this function to metric calculations.
    """
    s = normalize_to_utc_index(series.to_frame("v"))["v"]
    t_idx = target_index.tz_convert("UTC").normalize() if target_index.tz is not None else target_index.tz_localize("UTC").normalize()
    union = s.index.union(t_idx).sort_values()
    return s.reindex(union).ffill().reindex(t_idx)


def compute_native_metrics(
    price_series: pd.Series,
    annualization_factor: int = EQUITY_DAYS_PER_YEAR,
    cash_apy: float = 0.0,
) -> dict[str, float]:
    """Compute CAGR, vol, Sharpe, Sortino, MDD, and Calmar in the asset's native calendar.

    For equity indices (``^GSPC``, ``^BVSP/USDBRL=X``), pass ``annualization_factor=252``
    and the native trading-day series (NO weekend forward-filling).
    Sortino uses ``mean(min(r_exc, 0)**2)`` over ALL ``n`` observations (Section 8.1).
    """
    px = price_series.dropna().astype(np.float64).sort_index()
    if len(px) < 2:
        raise ValueError("Need at least 2 price observations to compute native metrics.")

    rets = px.pct_change().dropna().to_numpy(dtype=np.float64)
    n = len(rets)
    rf_period = (1.0 + cash_apy) ** (1.0 / annualization_factor) - 1.0
    excess = rets - rf_period

    total_ret = float(px.iloc[-1] / px.iloc[0] - 1.0)
    years = n / annualization_factor
    cagr = float((px.iloc[-1] / px.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else float("nan")
    vol_ann = float(np.std(rets, ddof=1) * np.sqrt(annualization_factor)) if n > 1 else 0.0
    std_exc = float(np.std(excess, ddof=1)) if n > 1 else 0.0
    sharpe = float((np.mean(excess) / std_exc) * np.sqrt(annualization_factor)) if std_exc > 0 else 0.0

    downside = np.minimum(excess, 0.0)
    downside_rms = float(np.sqrt(np.mean(downside ** 2)))
    sortino = float((np.mean(excess) / downside_rms) * np.sqrt(annualization_factor)) if downside_rms > 0 else 0.0

    running_max = np.maximum.accumulate(px.to_numpy(dtype=np.float64))
    drawdowns = px.to_numpy(dtype=np.float64) / running_max - 1.0
    mdd = float(np.min(drawdowns))
    calmar = float(cagr / abs(mdd)) if mdd < 0 else float("nan")

    return {
        "n_obs": float(n),
        "annualization_factor": float(annualization_factor),
        "total_return": total_ret,
        "cagr": cagr,
        "vol_annual": vol_ann,
        "sharpe": sharpe,
        "sortino": sortino,
        "mdd": mdd,
        "calmar": calmar,
    }


def compute_crypto_native_metrics(price_series: pd.Series, cash_apy: float = 0.0) -> dict[str, float]:
    """Convenience wrapper using 365-day crypto annualization."""
    return compute_native_metrics(price_series, annualization_factor=CRYPTO_DAYS_PER_YEAR, cash_apy=cash_apy)
