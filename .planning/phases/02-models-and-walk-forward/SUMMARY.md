# Phase 2 Summary: Models & Walk-Forward

- **Status:** Complete (awaiting explicit user approval before Phase 3a)
- **API verified:** `scikit-learn==1.10.0` `LogisticRegression(l1_ratio=0.0, alpha=2.0, max_iter=1000)` (loss normalized by `1/n`, exact equivalent of `C=0.5`, zero deprecation warnings).
- **Walk-forward:** 73 expanding monthly folds (`2020-07-20`..`2026-06-20`, 2,162 OOS days), strict `purge + embargo = 3` barrier on every fold AND research/hold-out boundary. Hold-out untouched.
- **Mode A (official) predictive OOS:** Ridge IC `+0.0343` (`p=0.111`), XGB IC `-0.0034` (`p=0.875`), Ensemble IC `+0.0138` (`p=0.523`), Ensemble shrunk R² OOS `+0.00121` (dir acc `49.95%` vs `50.46%` const baseline).
- **Mode B (comparative) predictive OOS:** 64/73 folds calibrated with `PurgedTimeSeriesSplit`; Ensemble Log-Loss `0.69047` / Brier `0.24868` / AUC `0.5352` (vs baseline `0.69349` / `0.25017` / `0.4962`).
- **Tests:** 11/11 passed (including 20-seed oracle #6a and hold-out lock #17) in 76.26s.
- **Report:** [reports/phase_2_report.md](../../../reports/phase_2_report.md)
