---
phase: 01-data-and-features
plan: 01
type: execute
wave: 1
depends_on: []
files_modified:
  - config.py
  - pytest.ini
  - requirements.txt
  - src/__init__.py
  - src/data_loader.py
  - src/features.py
  - tests/__init__.py
  - tests/test_calendar.py
  - tests/test_no_leakage.py
  - reports/phase_1_report.md
---

# Phase 1 Plan: Data & Features

## Tasks
1. **Environment**: Install missing dependencies (`scikit-learn`, `xgboost`, `statsmodels`, `joblib`, `yfinance`) — checking `scikit-learn` 1.10 availability — and record exact versions.
2. **Configuration & Pytest setup**: Create `config.py` with frozen Section 1.1 dataclass/config, deterministic JSON serialization, SHA-256 `config_hash` (excluding `n_trials_prior`), and `pytest.ini` scoping `filterwarnings = error` to `src`.
3. **Data Loader (`src/data_loader.py`)**:
   - Download `BTC/USDT` 1d from `data.binance.vision` monthly `.zip` (`2018-01`..`2026-11`) with `.CHECKSUM` SHA-256 verification and daily `.zip` / Binance REST API (`klines`) for `2026-12-01`..`2026-12-19`.
   - Dynamic `ms`/`µs` timestamp parser (`ts < 1e14` -> `ms`, else `us`), UTC normalization.
   - Preserve full klines columns (`open`, `high`, `low`, `close`, `volume`, `quote_asset_volume`, `number_of_trades`, `taker_buy_base_asset_volume`, `taker_buy_quote_asset_volume`, `close_time`).
   - Drop forming candles (`close_time > now(UTC)`) and rows past `end_date`; raise explicit exception if `end_date` > last closed candle.
   - Strict integrity checks (no duplicates, chronological UTC order, no missing days, positive prices/volumes, no silent ffill).
   - Add diagnostic boolean `is_zero_fee_regime` (`2022-07-08`..`2023-03-21` inclusive).
   - Save and verify `data/btc_usdt_1d.parquet` + `data/btc_usdt_1d.meta.json`.
   - Download benchmarks (`^GSPC`, `^BVSP`, `USDBRL=X`) via `yfinance` (`auto_adjust=True`), flatten MultiIndex, log version, warn-and-continue on failure, compute `^BVSP / USDBRL=X` with UTC alignment and logged FX ffill.
   - Native 252-day metrics helper + 365-day plotting alignment helper.
   - Explicit synthetic data generator guarded behind `allow_synthetic=True` (forbidden with `holdout`).
4. **Features (`src/features.py`)**:
   - Closed 12 stationary features (`FEATURES_12`).
   - `TrainOnlyClipper` (`percentile` p1/p99 and `mad` ±5*1.4826*MAD with MAD==0 guard) sklearn-compatible transformer.
   - Target builder `build_target(df, horizon, target_transform, train_mask)` returning `y_raw`, optional `y_train_proc` with logged mean bias, and `y_clf`.
   - Correlation matrix, VIF report, and `rel_volume` vs `volume / SMA_volume_20` sensitivity check around 2022–2023.
5. **Phase 1 Tests**:
   - `tests/test_no_leakage.py`: Test 1 (causal invariance of features), Test 4 (clipper part).
   - `tests/test_calendar.py`: Test 13 (`ms`/`µs` parser), Test 14 (benchmark alignment & native 252 vs 365 Sortino), Test 15 (no silent synthetic fallback), Test 18 (forming candle drop, `end_date` guard, Parquet SHA-256 check).
6. **Execution & Report**:
   - Run Phase 1 data build + feature diagnostics script on real BTC/USDT and benchmark data.
   - Run `pytest tests/test_calendar.py tests/test_no_leakage.py`.
   - Generate `reports/phase_1_report.md` and update `.planning/STATE.md` & `ROADMAP.md`.
   - **STOP** and wait for explicit user approval.
