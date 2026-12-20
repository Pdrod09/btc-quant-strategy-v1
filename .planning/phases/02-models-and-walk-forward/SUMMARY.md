# Phase 2 Summary: Models & Walk-Forward

- **Status:** Complete (awaiting explicit user approval before Phase 3a)
- **Hold-out touched:** NO (`2026-06-23`..`2026-12-19` untouched)
- **Walk-forward:** 73 monthly folds, `2020-07-20`..`2026-06-20` (`2,162` OOS days), strict `purge+embargo = 3`.
- **Mode A (official) predictive OOS:** Ridge IC `+0.0343` (`p=0.111`), XGB IC `-0.0034` (`p=0.875`), Ensemble IC `+0.0138` (`p=0.523`), Ensemble shrunk R² OOS `+0.00121` (dir acc `49.95%` vs baseline `50.46%`).
- **Mode B (comparative) predictive OOS:** 64/73 calibrated folds via `PurgedTimeSeriesSplit`; LogReg AUC `0.5350`, XGB AUC `0.5319`, Ensemble AUC `0.5352`, Log-Loss `0.69047` vs baseline `0.69349`.
- **Tests:** 11/11 passed (including 20-seed oracle Test 6a and hold-out lock Test 17) with zero warnings in `src`.
- **Report:** [reports/phase_2_report.md](../../../reports/phase_2_report.md)
