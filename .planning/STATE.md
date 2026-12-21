# Project State

## Current Position
- **Milestone:** v2.3-research (**COMPLETED**)
- **Active Phase:** Done (Phases 1–3c complete)
- **Last Updated:** 2026-12-21

## Locked Decisions & Final Audit
- GitHub private repository: **`btc-quant-strategy-v1`** (account: `Pdrod09`).
- Official `config_hash` (excl. `n_trials_prior`): `d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`.
- Real BTC/USDT Parquet SHA-256: `c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`.
- `n_trials_prior = 0` ("DSR assume nenhuma pesquisa prévia").
- Hold-out executed **exactly once** (`reports/holdout_executed.lock` present; excluded from `reports/trials_log.csv`).
- Final honest conclusion: **No evidence of edge** — do not operate with real capital.
