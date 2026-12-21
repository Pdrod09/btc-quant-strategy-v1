# Roadmap: ML_Bitcoin2026 (Prompt v2.3)

## Milestone: v2.3-research (COMPLETED)

- [x] **Phase 1: Data & Features** — `config.py`, `pytest.ini`, `src/data_loader.py`, `src/features.py`, Phase 1 tests (`1, 4-clipper, 13, 14, 15, 18`), real dataset parquet + `meta.json`, 12 features + correlation/VIF report, `reports/phase_1_report.md`. **[APPROVED]**
- [x] **Phase 2: Models & Walk-Forward** — `src/model.py`, `src/walk_forward.py`, `--freeze`/`--holdout` lock in `main.py`, Phase 2 tests (`2, 3, 4-full, 6a, 17`), OOS research predictions + predictive metrics, `reports/phase_2_report.md`. **[APPROVED]**
- [x] **Phase 3a: Backtest, Baselines, Inference & Sensitivity** — `src/backtest.py`, `src/baselines.py`, `src/evaluate.py`, Phase 3 tests (`5, 6b, 7-12, 16`), allocation sanity check, OFAT sensitivity/stress, `trials_log.csv`, PNG charts, `reports/phase_3a_report.md`. **[APPROVED, `n_trials_prior=0`]**
- [x] **Phase 3b: Freeze Configuration** — Executed `python main.py --freeze --n-trials-prior 0` producing `reports/config_frozen.json`.
- [x] **Phase 3c: Single-Shot Hold-Out & Final Report** — Executed `python main.py --holdout` once, generated `reports/holdout_equity_curve.png`, `reports/summary.md`, `README.md`, and pushed to private GitHub repo `btc-quant-strategy-v1`.

## Out of Scope
- Phase 4 (NautilusTrader paper trading adapter) — Appendix only.
