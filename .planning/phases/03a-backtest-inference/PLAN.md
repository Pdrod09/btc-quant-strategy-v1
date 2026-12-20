---
phase: 03a-backtest-baselines-inference
plan: 01
type: execute
wave: 1
depends_on: [02-models-and-walk-forward]
files_modified:
  - src/backtest.py
  - src/baselines.py
  - src/evaluate.py
  - main.py
  - tests/test_allocation.py
  - tests/test_inference.py
  - tests/test_no_leakage.py
  - reports/phase_3a_report.md
---

# Phase 3a Plan: Backtest, Baselines, Inference & Sensitivity

## Tasks
1. Implement `src/backtest.py` (Options 1/1b/2/3, causal EMA, Section 6.2 sanity checks, real-balance accounting with drift, 5% threshold, algebraic cash >= 0 guard, `overlap_mode="tranches"` with internal netting, `exec_price_mode`).
2. Implement `src/baselines.py` (all 7 mandatory baselines + circular block shift null `500` shifts).
3. Implement `src/evaluate.py` (unit conversions + `|sr_diario| > 0.5` guard, full metrics table with explicit Sortino formula, Mertens/Lo SE, paired stationary bootstrap `block=20, n_boot=2000`, full DSR with deduplicated & segregated `trials_log.csv`, regime/year breakdown, PNG plotting).
4. Write tests: `tests/test_allocation.py` (#7–#12), `tests/test_inference.py` (#16), and extend `tests/test_no_leakage.py` (#5, #6b).
5. Run full `pytest tests/` (must be 100% green).
6. Update `main.py` research mode and run full Phase 3a research pipeline (official Mode A, Mode B / Option 1b / Option 3 comparisons, all baselines, OFAT sensitivity + stress tests, `trials_log.csv`, charts).
7. Write `reports/phase_3a_report.md`, commit, and PAUSE for user (`n_trials_prior` + freeze authorization).
