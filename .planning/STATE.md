# Project State

## Current Position
- **Milestone:** v2.3-research
- **Active Phase:** Phase 3a — Backtest, Baselines, Inference & Sensitivity (**COMPLETED — paused for `n_trials_prior` & freeze authorization**)
- **Next Phase:** Phase 3b (`--freeze`) → Phase 3c (`--holdout` single shot) → Final report & push to private GitHub repo `btc-quant-strategy-v1`
- **Last Updated:** 2026-12-20

## Locked Decisions
- GitHub private repository name: **`btc-quant-strategy-v1`**.
- Official `config_hash` (excl. `n_trials_prior`): `d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`.
- Real BTC/USDT Parquet SHA-256: `c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`.
- Hold-out strictly UNTOUCHED.
- Full pytest suite: **23/23 passing** (zero warnings in `src`).

## Next Step
Wait for user to provide `n_trials_prior` (default `0`) and authorize Phase 3b (`--freeze`) and Phase 3c (`--holdout`).
