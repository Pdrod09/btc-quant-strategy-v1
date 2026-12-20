---
phase: 02-models-and-walk-forward
plan: 01
type: execute
wave: 1
depends_on: [01-data-and-features]
files_modified:
  - src/model.py
  - src/walk_forward.py
  - main.py
  - tests/test_no_leakage.py
  - reports/phase_2_report.md
---

# Phase 2 Plan: Models & Walk-Forward

## Tasks
1. Verify `scikit-learn==1.10.0` `LogisticRegression` signature & loss normalization (`alpha` vs `C`, `l1_ratio=0.0`, no deprecation warnings) and `CalibratedClassifierCV` / `FrozenEstimator` API.
2. Implement `src/model.py`:
   - Mode A: `TrainOnlyClipper -> StandardScaler -> Ridge(100.0)` (or `HuberRegressor`), `XGBRegressor` (frozen params), 50/50 ensemble, `mu_shrinkage=0.5` toward `train_mean` (or `zero`), causal EWMA zero-mean variance (`lambda=0.94`).
   - Mode B: `make_logreg()`, `XGBClassifier`, strict temporal calibration wrapping full `Pipeline` with `PurgedTimeSeriesSplit` (skipped if `< 1000` train obs), OOF `p0`/`p1` percentiles.
   - Predictive OOS metrics against `y_raw` (Spearman IC, MSE/MAE vs train mean, Campbell-Thompson R² OOS, directional accuracy, Newey-West SE for `h > 1`; Log-Loss, Brier, AUC for Mode B).
3. Implement `src/walk_forward.py`:
   - `PurgedTimeSeriesSplit` (sklearn-compatible splitter).
   - Expanding walk-forward enforcing `min_train_days=730` inclusive, `test_step_days=30`, `purge=h+1`, `embargo=h`, and research/hold-out barrier `last_research + h + 1 + embargo <= first_holdout`.
   - `run_holdout_walk_forward` (`continue_wf` mode, **not executed in Phase 2**).
   - Optional `train_final_production_model`.
4. Implement `main.py` with `--freeze`, `--holdout`, `--allow-synthetic`, and reusable lock helpers (`config_frozen.json`, `holdout_executed.lock`).
5. Extend `tests/test_no_leakage.py` with Tests 2, 3, 4 (complete), 6a (20-seed oracle), and 17 (hold-out lock).
6. Run pytest, run Phase 2 OOS research (Mode A official + Mode B comparative — NO hold-out), save OOS predictions & metrics, write `reports/phase_2_report.md`, commit, and PAUSE for user approval.
