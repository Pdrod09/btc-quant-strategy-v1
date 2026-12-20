# Requirements (Prompt v2.3)

## Phase 1: Data & Features
- [ ] `CFG-01`: Centralized `config.py` with all frozen Section 1.1 parameters and deterministic SHA-256 `config_hash` excluding `n_trials_prior`.
- [ ] `CFG-02`: `pytest.ini` with `filterwarnings = error` scoped to `src`.
- [ ] `DATA-01`: `src/data_loader.py` downloads daily `BTC/USDT` OHLCV + full klines (`quote_asset_volume`, `number_of_trades`, `taker_buy_base_asset_volume`, `taker_buy_quote_asset_volume`) from `data.binance.vision` (with `.CHECKSUM` SHA-256 verification) and/or Binance REST API (`klines`) for partial current month (`2026-12-01`..`2026-12-19`).
- [ ] `DATA-02`: Dynamic timestamp parser (`ts < 1e14` -> `ms`, `ts >= 1e14` -> `us`) normalized to `datetime64[ns, UTC]`.
- [ ] `DATA-03`: Drop forming candle (`close_time > now(UTC)` or `open_time > end_date`); raise explicit error if `end_date` is after last closed candle.
- [ ] `DATA-04`: Strict validation (no duplicates, strictly sorted UTC dates, no missing days, positive prices/volumes, no silent forward-fill).
- [ ] `DATA-05`: Freeze dataset to `data/btc_usdt_1d.parquet` and `data/btc_usdt_1d.meta.json` (`sha256`, `end_date`, `rows`, `first_date`, `last_date`, `loader_version`); verify hash on reload.
- [ ] `DATA-06`: Boolean diagnostic flag `is_zero_fee_regime` for `2022-07-08`..`2023-03-21` inclusive (never a predictive feature).
- [ ] `DATA-07`: Benchmarks via `yfinance` (`^GSPC`, `^BVSP`, `USDBRL=X`, `auto_adjust=True`), flatten MultiIndex, log `yfinance` version, warn-and-continue on failure, UTC alignment & FX ffill logging for `^BVSP / USDBRL=X`, native 252-day metrics helper, 365-day ffill only for plotting.
- [ ] `DATA-08`: No silent synthetic fallback; `--allow-synthetic` / `allow_synthetic=True` explicit only, forbidden with `--holdout`, watermarked `SYNTHETIC DATA`.
- [ ] `FEAT-01`: Closed set of exactly 12 stationary features (`ret_log_1d`, `ret_log_3d`, `ret_log_7d`, `ret_log_21d`, `vol_7d`, `vol_21d`, `parkinson_7d`, `dist_sma_21`, `dist_sma_50`, `dist_sma_200`, `rel_volume`, `taker_buy_ratio_7d`).
- [ ] `FEAT-02`: Correlation matrix, VIF report (informational only), and `rel_volume` vs `volume / SMA_volume_20` sensitivity check around 2022–2023.
- [ ] `FEAT-03`: Causal `TrainOnlyClipper` (`p1`/`p99` or `±5 * 1.4826 * MAD` with `MAD == 0` guard).
- [ ] `FEAT-04`: Target builder `y_raw = ln(open[t+1+h] / open[t+1])`, optional train-only winsorization with logged mean bias, binary target `y_raw > 0` without cost deduction, sample uniqueness note/support for `h > 1`.
- [ ] `TEST-P1`: Tests 1, 4 (clipper part), 13, 14, 15, 18 passing with `tmp_path` isolation.
- [ ] `REP-P1`: `reports/phase_1_report.md` generated and approved by user.

## Phase 2: Models & Walk-Forward
- [ ] `MOD-01`: Mode A (`TrainOnlyClipper -> StandardScaler -> Ridge(100.0)` / optional `HuberRegressor`, `XGBRegressor` with frozen `xgb_params`, 50/50 ensemble, `mu_shrinkage=0.5`, EWMA `zero-mean` variance `lambda=0.94`).
- [ ] `MOD-02`: Mode B (`make_logreg()` version-aware without warnings, `XGBClassifier`, strict temporal calibration with `PurgedTimeSeriesSplit` or `FrozenEstimator`, OOF `p0`/`p1`).
- [ ] `WF-01`: Expanding walk-forward with `min_train_days=730`, `test_step_days=30`, `purge=h+1`, `embargo=h`, strict hold-out barrier `last_research + h + 1 + embargo <= first_holdout`.
- [ ] `WF-02`: Hold-out lock commands `--freeze` and `--holdout` in `main.py` with `config_frozen.json` and `holdout_executed.lock`.
- [ ] `WF-03`: Predictive OOS metrics against `y_raw` (Spearman IC, MSE/MAE vs train mean, R² OOS, directional accuracy; Log-Loss/Brier/AUC for Mode B; Newey-West SE for `h > 1`).
- [ ] `TEST-P2`: Tests 2, 3, 4 (complete), 6a, 17 passing.
- [ ] `REP-P2`: `reports/phase_2_report.md` generated and approved by user.

## Phase 3: Backtest, Baselines, Inference & Hold-Out
- [ ] `BT-01`: Allocation rules Option 1 (corrected continuous Kelly with Itô `+0.5*sigma2_h`, compounded `r_{f,h}`), Option 1b (z-score), Option 2 (Mode B linear prob mapping), Option 3 (binary Kelly ref), causal EMA (`span=3`).
- [ ] `BT-02`: Allocation sanity check (Section 6.2) with distribution, saturation %, and warning flags.
- [ ] `BT-03`: Real-balance accounting (`qty_btc`, `cash_usdt`), drift-aware 5% rebalance threshold, `exec_price_mode`, algebraic cash >= 0 guard (`notional <= cash / (1+c)`), `overlap_mode="tranches"` with internal netting for `h > 1`.
- [ ] `BASE-01`: All 7 mandatory baselines + optional `^GSPC` / `^BVSP/USDBRL=X` in native 252 calendar.
- [ ] `EVAL-01`: Full metrics table (annualized Sharpe/Sortino with explicit formula, MDD, max DD duration, Calmar, trades, turnover, costs, exposure).
- [ ] `EVAL-02`: Mertens/Lo SE (daily `sr_diario` unit guard `|sr_diario| > 0.5`), paired stationary bootstrap (`block=20`, `n_boot=2000`), full DSR with deduplicated & segregated `reports/trials_log.csv`.
- [ ] `EVAL-03`: Circular block shift null (`500` shifts, min `30` days), OFAT sensitivity (`origem="sensitivity"`) and stress tests (`origem="stress_test"`), regime/year breakdown highlighting `2022-07-08`..`2023-03-21`.
- [ ] `EVAL-04`: All required PNG charts in `reports/`.
- [ ] `TEST-P3`: Tests 5, 6b, 7–12, 16 passing (entire `pytest tests/` green).
- [ ] `GATE-3A`: `reports/phase_3a_report.md` generated; pause for user to provide `n_trials_prior` and authorize `--freeze`.
- [ ] `GATE-3B`: `python main.py --freeze` executed.
- [ ] `GATE-3C`: `python main.py --holdout` executed once, hold-out chart + final `reports/summary.md` generated.
- [ ] `GH-01`: Final verified project pushed to a private GitHub repository.
