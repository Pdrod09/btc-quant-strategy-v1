# Phase 3a Summary: Backtest, Baselines, Inference & Sensitivity

- **Status:** Complete (awaiting user `n_trials_prior` and authorization for Phase 3b `--freeze` + Phase 3c `--holdout`)
- **Hold-out touched:** NO (`2026-06-23`..`2026-12-19` untouched)
- **Official Mode A (`h=1`, `kelly_cont`, 2,162 days):** Total `+44.38%`, CAGR `+6.40%`, Vol `29.59%`, Sharpe **`0.357` `[-0.447, 1.162]`**, MDD `-49.73%`, Trades `1,372`, Turnover `30.99×/yr`, Costs `44.00%`, AvgExp `46.65%` (no sanity warnings).
- **Paired bootstrap (2,000 resamples, block 20):** significantly worse than Buy & Hold (`ΔSR = -0.495 [-0.891, -0.115]`), `trend_plus_vol` (`ΔSR = -0.668 [-1.251, -0.097]`), and constant equivalent exposure (`ΔSR = -0.490 [-0.892, -0.114]`).
- **Circular block shift null (500 shifts):** Strategy at **`12.4th` percentile** (null mean `0.584`, std `0.204`).
- **DSR provisional (`n_trials_prior=0`, `N=16` unique eligible, `6` stress tests excluded):** `0.533`.
- **Tests:** **23/23 passed** in 69.08s, zero warnings in `src`.
- **Report:** [reports/phase_3a_report.md](../../../reports/phase_3a_report.md)
