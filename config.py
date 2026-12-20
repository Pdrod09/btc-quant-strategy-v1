"""Centralized, immutable configuration for the BTC/USDT quantitative pipeline (Prompt v2.3).

All official a priori values from Section 1.1 are frozen in ``DEFAULT_CONFIG``.
``n_trials_prior`` is explicitly excluded from ``config_hash`` because it is
research audit metadata supplied by the user prior to Phase 3b and does not
change code execution or backtest results.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

LOADER_VERSION = "2.3.0"

ZERO_FEE_START = "2022-07-08"
ZERO_FEE_END = "2023-03-21"

CRYPTO_DAYS_PER_YEAR = 365
EQUITY_DAYS_PER_YEAR = 252

BINANCE_VISION_BASE = "https://data.binance.vision/data/spot"
BINANCE_REST_KLINES = "https://api.binance.com/api/v3/klines"

KLINE_COLUMNS: tuple[str, ...] = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "ignore",
)

BENCHMARK_TICKERS: tuple[str, ...] = ("^GSPC", "^BVSP", "USDBRL=X")

FEATURES_12: tuple[str, ...] = (
    "ret_log_1d",
    "ret_log_3d",
    "ret_log_7d",
    "ret_log_21d",
    "vol_7d",
    "vol_21d",
    "parkinson_7d",
    "dist_sma_21",
    "dist_sma_50",
    "dist_sma_200",
    "rel_volume",
    "taker_buy_ratio_7d",
)

# Fields excluded from deterministic SHA-256 config_hash
HASH_EXCLUDED_FIELDS: frozenset[str] = frozenset({"n_trials_prior"})

# Default project-relative paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_PARQUET_PATH = DATA_DIR / "btc_usdt_1d.parquet"
DEFAULT_META_PATH = DATA_DIR / "btc_usdt_1d.meta.json"
DEFAULT_BENCHMARKS_PATH = DATA_DIR / "benchmarks_1d.parquet"
DEFAULT_BENCHMARKS_META_PATH = DATA_DIR / "benchmarks_1d.meta.json"
DEFAULT_TRIALS_LOG_PATH = REPORTS_DIR / "trials_log.csv"
DEFAULT_FROZEN_CONFIG_PATH = REPORTS_DIR / "config_frozen.json"
DEFAULT_HOLDOUT_LOCK_PATH = REPORTS_DIR / "holdout_executed.lock"
DEFAULT_HOLDOUT_RESULT_PATH = REPORTS_DIR / "holdout_result.json"


def _default_xgb_params() -> tuple[tuple[str, Any], ...]:
    """Immutable key-value representation of Section 1.1 XGBoost parameters."""
    return (
        ("max_depth", 2),
        ("min_child_weight", 15),
        ("learning_rate", 0.03),
        ("n_estimators", 100),
        ("subsample", 0.75),
        ("colsample_bytree", 0.75),
        ("random_state", 42),
        ("n_jobs", 1),
        ("tree_method", "hist"),
    )


@dataclass(frozen=True)
class Config:
    """Frozen configuration container matching Prompt v2.3 Section 1.1."""

    # Data window & hold-out
    symbol: str = "BTCUSDT"
    interval: str = "1d"
    start_date: str = "2018-01-01"
    end_date: str = "2026-12-19"
    holdout_days: int = 180

    # Walk-forward & purging/embargo
    min_train_days: int = 730
    test_step_days: int = 30
    horizon: int = 1
    embargo: int | None = None  # None resolves to horizon (h)

    # Transaction costs & cash yield
    fee_per_side: float = 0.0010
    slippage_per_side: float = 0.0005
    cash_apy: float = 0.0

    # Execution
    exec_price_mode: str = "open"  # "open" | "close_t+1" | "mid_hl_t+1"

    # Target & clipping
    target_transform: str = "none"  # "none" | "winsorize"
    winsor_lower_pct: float = 0.01
    winsor_upper_pct: float = 0.99
    clip_method: str = "percentile"  # "percentile" | "mad"
    clip_lower_pct: float = 0.01
    clip_upper_pct: float = 0.99
    clip_mad_k: float = 5.0

    # Modeling
    model_mode: str = "A"  # "A" (regression) | "B" (classification)
    linear_model_a: str = "ridge"  # "ridge" | "huber"
    ridge_alpha: float = 100.0
    huber_epsilon: float = 1.35
    huber_alpha: float = 1e-4
    huber_max_iter: int = 1000
    xgb_params_items: tuple[tuple[str, Any], ...] = field(default_factory=_default_xgb_params)
    ensemble_weights: tuple[float, float] = (0.5, 0.5)
    mu_shrinkage: float = 0.5
    shrink_target: str = "train_mean"  # "train_mean" | "zero"

    # Allocation & smoothing
    kelly_fraction: float = 0.25
    w_max: float = 1.0
    c_zscore: float | None = None  # None resolves to 10.0 / sqrt(h)
    allocation_rule: str = "kelly_cont"  # "kelly_cont" | "zscore" | "prob_linear" | "kelly_binary"
    ema_span: int = 3
    min_trade_threshold: float = 0.05
    ewma_lambda: float = 0.94
    p0_pct: float = 50.0
    p1_pct: float = 90.0
    sigma_alvo_anual: float = 0.40
    overlap_mode: str = "tranches"  # "tranches" | "daily_override"

    # Statistical inference & robustness
    bootstrap_avg_block: int = 20
    n_boot: int = 2000
    null_shifts: int = 500
    null_min_shift: int = 30
    oracle_seeds: int = 20
    oracle_n_estimators: int = 30
    oracle_test_step_days: int = 90

    # Misc
    random_state: int = 42
    use_exog: bool = False
    allow_synthetic: bool = False
    sensitivity_mode: str = "ofat"
    sensitivity_horizons: tuple[int, ...] = (1, 3, 7)

    # Audit metadata — EXCLUDED from config_hash
    n_trials_prior: int = 0

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.holdout_days < self.horizon + 2:
            raise ValueError(f"holdout_days ({self.holdout_days}) too small for horizon={self.horizon}")
        if self.exec_price_mode not in {"open", "close_t+1", "mid_hl_t+1"}:
            raise ValueError(f"Invalid exec_price_mode: {self.exec_price_mode}")
        if self.target_transform not in {"none", "winsorize"}:
            raise ValueError(f"Invalid target_transform: {self.target_transform}")
        if self.clip_method not in {"percentile", "mad"}:
            raise ValueError(f"Invalid clip_method: {self.clip_method}")
        if self.model_mode not in {"A", "B"}:
            raise ValueError(f"Invalid model_mode: {self.model_mode}")
        if self.linear_model_a not in {"ridge", "huber"}:
            raise ValueError(f"Invalid linear_model_a: {self.linear_model_a}")
        if not (0.0 < self.mu_shrinkage <= 1.0):
            raise ValueError(f"mu_shrinkage must be in (0, 1], got {self.mu_shrinkage}")
        if self.shrink_target not in {"train_mean", "zero"}:
            raise ValueError(f"Invalid shrink_target: {self.shrink_target}")
        if self.allocation_rule not in {"kelly_cont", "zscore", "prob_linear", "kelly_binary"}:
            raise ValueError(f"Invalid allocation_rule: {self.allocation_rule}")
        if self.overlap_mode not in {"tranches", "daily_override"}:
            raise ValueError(f"Invalid overlap_mode: {self.overlap_mode}")
        if not (0.0 <= self.ewma_lambda < 1.0):
            raise ValueError(f"ewma_lambda must be in [0, 1), got {self.ewma_lambda}")
        if self.w_max <= 0.0:
            raise ValueError(f"w_max must be > 0, got {self.w_max}")
        if self.n_trials_prior < 0:
            raise ValueError(f"n_trials_prior must be >= 0, got {self.n_trials_prior}")
        w_sum = sum(self.ensemble_weights)
        if not math.isclose(w_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"ensemble_weights must sum to 1.0, got {self.ensemble_weights}")

    @property
    def effective_embargo(self) -> int:
        return self.horizon if self.embargo is None else self.embargo

    @property
    def purge_embargo_barrier(self) -> int:
        """Minimum gap between last_train (or last_research) and first_test (or first_holdout)."""
        return self.horizon + 1 + self.effective_embargo

    @property
    def cost_per_side(self) -> float:
        return self.fee_per_side + self.slippage_per_side

    @property
    def effective_c_zscore(self) -> float:
        return 10.0 / math.sqrt(self.horizon) if self.c_zscore is None else self.c_zscore

    @property
    def xgb_params(self) -> dict[str, Any]:
        return dict(self.xgb_params_items)

    def with_overrides(self, **kwargs: Any) -> Config:
        """Return a new Config copy with specified fields overridden."""
        if "xgb_params" in kwargs:
            xgb_dict = kwargs.pop("xgb_params")
            kwargs["xgb_params_items"] = tuple(sorted(xgb_dict.items()))
        return replace(self, **kwargs)

    def to_dict(self, include_excluded: bool = False) -> dict[str, Any]:
        """Serialize configuration deterministically for hashing and logging."""
        raw = asdict(self)
        raw["xgb_params"] = dict(raw.pop("xgb_params_items"))
        raw["effective_embargo"] = self.effective_embargo
        raw["effective_c_zscore"] = round(self.effective_c_zscore, 12)
        if not include_excluded:
            for key in HASH_EXCLUDED_FIELDS:
                raw.pop(key, None)
        return raw

    def to_canonical_json(self, include_excluded: bool = False) -> str:
        return json.dumps(
            self.to_dict(include_excluded=include_excluded),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    @property
    def config_hash(self) -> str:
        """Deterministic SHA-256 hash of configuration excluding ``n_trials_prior``."""
        payload = self.to_canonical_json(include_excluded=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


DEFAULT_CONFIG = Config()
