# Project State

## Current Position
- **Milestone:** v2.3-research
- **Active Phase:** Phase 1 — Data & Features (**COMPLETED — paused for user approval**)
- **Next Phase:** Phase 2 — Models & Walk-Forward (blocked on explicit user approval)
- **Last Updated:** 2026-12-20

## Locked Decisions
- Workspace root is project root (`ML_Bitcoin2026/`).
- All Section 1.1 parameters from `prompt_v2_3_pipeline_quantitativo_btc_usdt.md` are frozen *a priori* (`config_hash = d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`).
- Real BTC/USDT Parquet frozen (`sha256 = c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`, 3,275 rows).
- `scikit-learn==1.10.0`, `xgboost==3.4.1`, `statsmodels==0.15.0`, `yfinance==1.9.0`.
- `n_trials_prior` is excluded from `config_hash` (defaults to `0` until user specifies before Phase 3b).
- GitHub CLI authenticated as `Pdrod09` with `repo` scope (ready for final private repo push).

## Next Step
Wait for explicit user approval of `reports/phase_1_report.md` before starting Phase 2.
