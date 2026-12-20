# BTC/USDT Quantitative Pipeline (Prompt v2.3)

## Overview

A clean, modular, reproducible Python quantitative research and backtest pipeline for a systematic **long-only BTC/USDT** daily strategy, designed strictly around **leakage prevention**, **overfitting control**, and **frozen a priori configuration**.

Source specification: [prompt_v2_3_pipeline_quantitativo_btc_usdt.md](../prompt_v2_3_pipeline_quantitativo_btc_usdt.md)

## Core Non-Negotiable Principles

1. **Zero leakage & overfitting prevention** come before any return metric.
2. **"No edge" is a valid result.** Never tune hyperparameters, features, or rules after seeing OOS results.
3. **Frozen official configuration** (Section 1.1 of prompt v2.3). Sensitivity and stress tests are strictly diagnostic.
4. **Phased execution with human pauses** (Phase 1 → pause → Phase 2 → pause → Phase 3a → pause → Phase 3b freeze → Phase 3c single-shot hold-out).
5. **No invented values.** Ask the user if any required parameter is missing or ambiguous.

## Scope (This Round)

- **In scope:** Phases 1, 2, and 3 (3a Research, 3b Freeze, 3c Single-shot Hold-out).
- **Out of scope:** Phase 4 (NautilusTrader paper trading adapter — Appendix only).

## Frozen Official Parameters (Summary)

- Asset: `BTC/USDT` spot (Binance), `1d` bars (`2018-01-01` to `2026-12-19`).
- Hold-out: last `180` rows (`2026-06-23` to `2026-12-19`, 178 evaluated with `h=1`), barrier `h + 1 + embargo = 3` days.
- Features: closed set of **12 stationary features** (Section 3).
- Models: Mode A (`Ridge(alpha=100.0)` + `XGBRegressor`, 50/50 ensemble, `mu_shrinkage=0.5` toward `train_mean`); Mode B (`LogisticRegression` + `XGBClassifier`) as comparison.
- Allocation: Corrected continuous fractional Kelly (`k=0.25`, `w_max=1.0`, `ema_span=3`, `min_trade_threshold=0.05`, EWMA `lambda=0.94`).
- Execution: signal at close of `t`, execute at `open[t+1]`, cost `0.15%` per side (`0.10%` fee + `0.05%` slippage), `cash_apy=0.0` (stress: `0.04`).
- Repository target: private GitHub repository (final delivery).

## Current Milestone: v2.3-research

Build, test, validate, and execute Phases 1–3 with full statistical inference (Mertens/Lo SE, paired stationary bootstrap, DSR, circular block shift null, OFAT sensitivity/stress tests) and final honest research report.
