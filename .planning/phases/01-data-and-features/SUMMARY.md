# Phase 1 Summary: Data & Features

- **Status:** Complete (awaiting explicit user approval before Phase 2)
- **Dataset:** Real `BTC/USDT` 1d (`2018-01-01`..`2026-12-19`, `3,275` rows, 0 gaps, 0 NaNs, 107 monthly Binance Vision archives SHA-256 verified + REST tail `2026-12-01`..`2026-12-19`).
- **Frozen Parquet SHA-256:** `c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`
- **Benchmarks (`yfinance==1.9.0`):** `^GSPC` (2,254 rows), `^BVSP` (2,228 rows), `USDBRL=X` (2,334 rows), `IBOV_USD` (2,228 rows, `fx_ffilled=1`).
- **Features:** Closed set of 12 stationary features (`3,076` valid rows starting `2018-07-19`), VIF and `rel_volume` transition diagnostics recorded.
- **Tests:** 7/7 passed (`test_calendar.py` + `test_no_leakage.py` Phase 1 subset) with `filterwarnings = error` scoped to `src`.
- **Report:** [reports/phase_1_report.md](../../../reports/phase_1_report.md)
