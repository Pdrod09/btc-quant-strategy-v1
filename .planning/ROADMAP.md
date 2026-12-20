# Roadmap: ML_Bitcoin2026 (Prompt v2.3)

## Milestone: v2.3-research

- [x] **Phase 1: Data & Features** — `config.py`, `pytest.ini`, `src/data_loader.py`, `src/features.py`, Phase 1 tests (`1, 4-clipper, 13, 14, 15, 18`), real dataset parquet + `meta.json`, 12 features + correlation/VIF report, `reports/phase_1_report.md`. **[HUMAN PAUSE — awaiting approval]**
- [x] **Phase 2: Models & Walk-Forward** — `src/model.py`, `src/walk_forward.py`, `--freeze`/`--holdout` lock in `main.py`, Phase 2 tests (`2, 3, 4-full, 6a, 17`), OOS research predictions + predictive metrics, `reports/phase_2_report.md`. **[HUMAN PAUSE — awaiting approval]**
- [ ] **Phase 3a: Backtest, Baselines, Inference & Sensitivity** — `src/backtest.py`, `src/baselines.py`, `src/evaluate.py`, Phase 3 tests (`5, 6b, 7-12, 16`), allocation sanity check, OFAT sensitivity/stress, `trials_log.csv`, PNG charts, `reports/phase_3a_report.md`. **[HUMAN PAUSE for `n_trials_prior` & freeze authorization]**
- [ ] **Phase 3b: Freeze Configuration** — Run `python main.py --freeze` producing `reports/config_frozen.json`.
- [ ] **Phase 3c: Single-Shot Hold-Out & Final Report** — Run `python main.py --holdout` once, generate hold-out chart and final `reports/summary.md`, update `README.md`, and push to private GitHub repository.

## Out of Scope
- Phase 4 (NautilusTrader paper trading adapter) — Appendix only.
