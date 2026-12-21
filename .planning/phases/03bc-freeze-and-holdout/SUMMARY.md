# Phases 3b & 3c Summary: Freeze & Single-Shot Hold-Out

- **Status:** Complete
- **Phase 3b (`--freeze`):** Executed with `n_trials_prior = 0`, producing `reports/config_frozen.json` (`config_hash = d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`, `data_sha256 = c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`, git commit `44e89c6`).
- **Phase 3c (`--holdout`):** Executed **exactly once**, creating `reports/holdout_executed.lock`, `reports/holdout_result.json`, `reports/holdout_oos_predictions.parquet`, and `reports/holdout_equity_curve.png`. Hold-out is NOT present in `reports/trials_log.csv`.
- **Hold-out (`2026-06-23`..`2026-12-19`, 180 calendar / 178 evaluated days, `T ≈ 0.49 yr`, `SE ≈ 1.40`):**
  - Official Mode A: Total `-14.27%`, CAGR `-27.08%`, Vol `26.93%`, Sharpe `-1.037` `[-3.777, +1.704]`, MDD `-29.91%`, AvgExp `47.62%`, `IC = -0.059 (p=0.434)`.
  - Buy & Hold BTC: Total `-27.20%`, CAGR `-47.84%`, Vol `49.32%`, Sharpe `-1.069` `[-3.823, +1.686]`, MDD `-50.27%`.
- **Final conclusion:** **No evidence of edge** — do not trade with real capital. See `reports/summary.md`.
