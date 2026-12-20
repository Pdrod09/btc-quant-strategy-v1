# Project State

## Current Position
- **Milestone:** v2.3-research
- **Active Phase:** Phase 2 — Models & Walk-Forward (**COMPLETED — paused for user approval**)
- **Next Phase:** Phase 3a — Backtest, Baselines, Inference & Sensitivity (blocked on explicit user approval)
- **Last Updated:** 2026-12-20

## Locked Decisions
- GitHub private repository name confirmed: **`btc-quant-strategy-v1`**.
- All Section 1.1 parameters from `prompt_v2_3_pipeline_quantitativo_btc_usdt.md` remain frozen (`config_hash = d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`).
- Real BTC/USDT Parquet frozen (`sha256 = c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`, 3,275 rows).
- `scikit-learn==1.10.0` confirmed: `LogisticRegression(l1_ratio=0.0, alpha=2.0, max_iter=1000)` == `C=0.5` with zero warnings.
- `n_trials_prior` excluded from `config_hash` (defaults to `0` until user specifies before Phase 3b).
- Hold-out strictly untouched.

## Next Step
Wait for explicit user approval of `reports/phase_2_report.md` before starting Phase 3a.
