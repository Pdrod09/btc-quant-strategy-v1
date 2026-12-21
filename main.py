"""CLI entrypoint and hold-out single-execution lock (Prompt v2.3 Sections 5 & 10).

Modes:
- Default (no flag): run research walk-forward (Phase 2/3a; hold-out untouched).
- ``--freeze``: record ``reports/config_frozen.json`` with ``config_hash``, Parquet
  ``sha256``, ``end_date``, timestamp, and git commit hash (if available).
- ``--holdout``: single-shot hold-out execution guarded by:
  (a) ``--allow-synthetic`` forbidden;
  (b) ``config_frozen.json`` must exist;
  (c) current ``config_hash`` must match frozen hash;
  (d) current Parquet ``sha256`` must match frozen hash;
  (e) ``holdout_executed.lock`` must NOT exist.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config import (
    DEFAULT_CONFIG,
    DEFAULT_FROZEN_CONFIG_PATH,
    DEFAULT_HOLDOUT_LOCK_PATH,
    DEFAULT_HOLDOUT_RESULT_PATH,
    DEFAULT_META_PATH,
    DEFAULT_PARQUET_PATH,
    REPORTS_DIR,
    Config,
)
from src.data_loader import compute_file_sha256, load_or_download_btc
from src.model import (
    compute_predictive_metrics_mode_a,
    compute_predictive_metrics_mode_b,
)
from src.walk_forward import run_holdout_walk_forward, run_research_walk_forward

logger = logging.getLogger(__name__)


class HoldoutLockError(RuntimeError):
    """Raised when any hold-out freeze, integrity, synthetic, or single-shot guard fails."""


def _get_git_commit_hash() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip()
    except Exception:
        return None


def freeze_config(
    cfg: Config = DEFAULT_CONFIG,
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    frozen_path: Path = DEFAULT_FROZEN_CONFIG_PATH,
) -> dict[str, Any]:
    """Write ``config_frozen.json`` locking ``config_hash``, data ``sha256``, and git commit."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Cannot freeze config: Parquet not found at {parquet_path}")

    data_sha = compute_file_sha256(parquet_path)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": cfg.config_hash,
        "data_sha256": data_sha,
        "end_date": cfg.end_date,
        "holdout_days": cfg.holdout_days,
        "horizon": cfg.horizon,
        "n_trials_prior": cfg.n_trials_prior,
        "git_commit": _get_git_commit_hash(),
        "config": cfg.to_dict(include_excluded=False),
    }
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    logger.info(
        "Config frozen at %s (config_hash=%s..., data_sha256=%s...).",
        frozen_path,
        cfg.config_hash[:12],
        data_sha[:12],
    )
    return payload


def verify_holdout_guards(
    cfg: Config = DEFAULT_CONFIG,
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    frozen_path: Path = DEFAULT_FROZEN_CONFIG_PATH,
    lock_path: Path = DEFAULT_HOLDOUT_LOCK_PATH,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Validate every mandatory pre-condition before running the virgin hold-out."""
    if allow_synthetic or cfg.allow_synthetic:
        raise HoldoutLockError("--allow-synthetic is strictly forbidden with --holdout.")

    if lock_path.exists():
        raise HoldoutLockError(
            f"Hold-out lock already exists ({lock_path}). Hold-out is no longer virgin and cannot be re-run."
        )

    if not frozen_path.exists():
        raise HoldoutLockError(
            f"Frozen config not found ({frozen_path}). Run `python main.py --freeze` before `--holdout`."
        )

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if cfg.config_hash != frozen.get("config_hash"):
        raise HoldoutLockError(
            f"config_hash mismatch! Current={cfg.config_hash}, frozen={frozen.get('config_hash')}. "
            "Hold-out refuses to run on an altered configuration."
        )

    if not parquet_path.exists():
        raise HoldoutLockError(f"Frozen Parquet file missing: {parquet_path}")

    current_sha = compute_file_sha256(parquet_path)
    if current_sha != frozen.get("data_sha256"):
        raise HoldoutLockError(
            f"Parquet SHA-256 mismatch! Current={current_sha}, frozen={frozen.get('data_sha256')}."
        )

    return frozen


def execute_holdout_locked(
    cfg: Config = DEFAULT_CONFIG,
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    frozen_path: Path = DEFAULT_FROZEN_CONFIG_PATH,
    lock_path: Path = DEFAULT_HOLDOUT_LOCK_PATH,
    result_path: Path = DEFAULT_HOLDOUT_RESULT_PATH,
    allow_synthetic: bool = False,
    runner: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify guards, run hold-out ONCE, write lock file and result JSON."""
    frozen = verify_holdout_guards(
        cfg=cfg,
        parquet_path=parquet_path,
        frozen_path=frozen_path,
        lock_path=lock_path,
        allow_synthetic=allow_synthetic,
    )

    if runner is not None:
        result = runner()
    else:
        btc_df, btc_meta = load_or_download_btc(
            config=cfg,
            parquet_path=parquet_path,
            meta_path=meta_path,
            allow_synthetic=False,
        )
        if btc_meta.get("synthetic"):
            raise HoldoutLockError("Refusing to run hold-out on SYNTHETIC DATA.")
        oos_df, fold_meta, bounds = run_holdout_walk_forward(btc_df, cfg=cfg)
        pred_metrics = (
            compute_predictive_metrics_mode_a(oos_df, horizon=cfg.horizon)
            if cfg.model_mode == "A"
            else compute_predictive_metrics_mode_b(oos_df)
        )
        # Cold-start hold-out backtest: equity resets to 100 in cash, EMA starts cold on first_holdout
        from src.backtest import apply_causal_ema, compute_target_weights, run_backtest
        from src.baselines import build_buy_and_hold_weights
        from src.evaluate import compute_strategy_metrics, generate_holdout_chart

        w_raw_ho = compute_target_weights(oos_df, cfg=cfg)
        w_ema_ho = apply_causal_ema(w_raw_ho, span=cfg.ema_span)
        bt_ho = run_backtest(w_ema_ho, btc_df, cfg=cfg, initial_capital=100.0)
        m_ho = compute_strategy_metrics(bt_ho, cash_apy=cfg.cash_apy)

        bh_ho = run_backtest(build_buy_and_hold_weights(bt_ho.equity.index), btc_df, cfg=cfg, initial_capital=100.0)
        m_bh_ho = compute_strategy_metrics(bh_ho, cash_apy=cfg.cash_apy)

        chart_path = generate_holdout_chart(bt_ho, bh_ho, reports_dir=result_path.parent)
        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config_hash": cfg.config_hash,
            "data_sha256": frozen["data_sha256"],
            "n_calendar_days": int(len(oos_df)),
            "n_evaluated_days": int(oos_df["y_raw"].notna().sum()),
            "skipped_terminal_rows": int(bt_ho.skipped_terminal_rows),
            "first_date": oos_df.index.min().strftime("%Y-%m-%d"),
            "last_date": oos_df.index.max().strftime("%Y-%m-%d"),
            "first_evaluated_date": bt_ho.equity.index.min().strftime("%Y-%m-%d"),
            "last_evaluated_date": bt_ho.equity.index.max().strftime("%Y-%m-%d"),
            "n_folds": len(fold_meta),
            "low_power_note": (
                "T ≈ 0.5 yr => under normality SE(SR) ≈ sqrt(1/0.5) ≈ 1.41 (95% CI ≈ ±2.8 Sharpe points). "
                "Interpret hold-out strictly as a smoke test against catastrophic failure."
            ),
            "predictive_metrics": pred_metrics,
            "strategy_metrics": m_ho,
            "allocation_sanity": bt_ho.sanity_report,
            "buy_and_hold_metrics": m_bh_ho,
            "holdout_chart": str(chart_path),
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        oos_df.to_parquet(result_path.parent / "holdout_oos_predictions.parquet", index=True)

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)

    result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    lock_payload = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": cfg.config_hash,
        "data_sha256": frozen["data_sha256"],
        "result_path": str(result_path),
    }
    lock_path.write_text(json.dumps(lock_payload, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("Hold-out executed once. Lock created at %s.", lock_path)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BTC/USDT Quantitative Pipeline (Prompt v2.3)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze", action="store_true", help="Freeze config_hash and Parquet SHA-256.")
    group.add_argument("--holdout", action="store_true", help="Execute locked virgin hold-out once.")
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicitly allow synthetic BTC data (forbidden with --holdout).",
    )
    parser.add_argument(
        "--n-trials-prior",
        type=int,
        default=None,
        help="Prior research trials count for DSR (excluded from config_hash).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = DEFAULT_CONFIG
    if args.n_trials_prior is not None:
        cfg = cfg.with_overrides(n_trials_prior=args.n_trials_prior)
    if args.allow_synthetic:
        cfg = cfg.with_overrides(allow_synthetic=True)

    if args.freeze:
        if args.allow_synthetic:
            raise HoldoutLockError("Cannot freeze configuration with --allow-synthetic.")
        freeze_config(cfg=cfg)
        return 0

    if args.holdout:
        res = execute_holdout_locked(cfg=cfg, allow_synthetic=args.allow_synthetic)
        print(json.dumps(res, indent=2))
        return 0

    # Default mode: research walk-forward (Phase 2 baseline behavior; Phase 3 extends with backtest/eval)
    btc_df, meta = load_or_download_btc(config=cfg, allow_synthetic=args.allow_synthetic)
    if meta.get("synthetic"):
        logger.warning("=== SYNTHETIC DATA === Results are NOT real market results.")
    oos_df, fold_meta, bounds = run_research_walk_forward(btc_df, cfg=cfg)
    pred_metrics = (
        compute_predictive_metrics_mode_a(oos_df, horizon=cfg.horizon)
        if cfg.model_mode == "A"
        else compute_predictive_metrics_mode_b(oos_df)
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    oos_df.to_parquet(REPORTS_DIR / "research_oos_predictions.parquet", index=True)
    out = {
        "config_hash": cfg.config_hash,
        "synthetic": bool(meta.get("synthetic", False)),
        "n_folds": len(fold_meta),
        "n_oos_rows": int(len(oos_df)),
        "oos_start": oos_df.index.min().strftime("%Y-%m-%d"),
        "oos_end": oos_df.index.max().strftime("%Y-%m-%d"),
        "predictive_metrics": pred_metrics,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
