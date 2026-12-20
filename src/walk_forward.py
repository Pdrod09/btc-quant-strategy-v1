"""Expanding walk-forward validation with strict purging and embargo (Prompt v2.3 Section 5).

Guarantees:
- Never shuffles data or uses random train/test splits.
- Reserves the final ``holdout_days`` rows (default 180) with the EXACT same
  barrier ``h + 1 + embargo`` separating research from hold-out:
  ``last_research + h + 1 + embargo <= first_holdout``.
- Every walk-forward fold enforces:
  ``last_train + h + 1 + embargo <= first_test``.
- ``PurgedTimeSeriesSplit`` is reusable inside ``CalibratedClassifierCV(cv=...)``
  so Mode B calibration is strictly temporal with purge + embargo.
- Hold-out execution uses ``continue_wf`` mode, starting the first monthly block
  exactly at ``first_holdout`` and handling terminal ``h + 1`` rows without NaN asserts.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import DEFAULT_CONFIG, FEATURES_12, Config
from src.features import build_binary_target, build_features, build_raw_target
from src.model import (
    compute_ewma_variance,
    fit_mode_a_fold,
    fit_mode_b_fold,
)

logger = logging.getLogger(__name__)


class PurgedTimeSeriesSplit:
    """Strictly temporal expanding splitter enforcing purge + embargo before every validation block.

    Compatible with ``scikit-learn``'s ``CalibratedClassifierCV(cv=...)``.
    """

    def __init__(self, n_splits: int = 3, purge: int = 2, embargo: int = 1) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        if purge < 0 or embargo < 0:
            raise ValueError("purge and embargo must be >= 0")
        self.n_splits = n_splits
        self.purge = purge
        self.embargo = embargo

    @property
    def barrier(self) -> int:
        return self.purge + self.embargo

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(X)
        fold_size = n // (self.n_splits + 1)
        if fold_size <= self.barrier:
            raise ValueError(
                f"Sample size {n} too small for n_splits={self.n_splits} and barrier={self.barrier}."
            )

        for k in range(self.n_splits):
            val_start = (k + 1) * fold_size
            val_end = n if k == self.n_splits - 1 else (k + 2) * fold_size
            train_end_excl = val_start - self.barrier + 1
            if train_end_excl <= 0 or val_end <= val_start:
                continue
            train_idx = np.arange(0, train_end_excl, dtype=np.int64)
            val_idx = np.arange(val_start, val_end, dtype=np.int64)
            assert int(train_idx[-1]) + self.barrier <= int(val_idx[0]), "Purge+embargo violated!"
            yield train_idx, val_idx


@dataclass(frozen=True)
class ResearchHoldoutBoundaries:
    """Integer positional boundaries partitioning the BTC dataset."""

    first_valid_pos: int
    last_research_pos: int
    first_holdout_pos: int
    last_holdout_pos: int
    barrier: int
    horizon: int
    embargo: int


def compute_boundaries(
    features: pd.DataFrame,
    cfg: Config = DEFAULT_CONFIG,
) -> ResearchHoldoutBoundaries:
    """Compute exact positional boundaries between valid features, research, barrier, and hold-out."""
    valid_mask = features.notna().all(axis=1)
    if not valid_mask.any():
        raise ValueError("No valid rows remain after feature burn-in.")
    first_valid_pos = int(np.argmax(valid_mask.to_numpy()))

    n = len(features)
    first_holdout_pos = n - cfg.holdout_days
    last_holdout_pos = n - 1
    barrier = cfg.purge_embargo_barrier
    last_research_pos = first_holdout_pos - barrier

    if last_research_pos < first_valid_pos + cfg.min_train_days - 1 + barrier:
        raise ValueError(
            f"Not enough research rows ({last_research_pos - first_valid_pos + 1}) "
            f"for min_train_days={cfg.min_train_days} and barrier={barrier}."
        )
    assert last_research_pos + barrier <= first_holdout_pos, "Hold-out barrier violated!"

    return ResearchHoldoutBoundaries(
        first_valid_pos=first_valid_pos,
        last_research_pos=last_research_pos,
        first_holdout_pos=first_holdout_pos,
        last_holdout_pos=last_holdout_pos,
        barrier=barrier,
        horizon=cfg.horizon,
        embargo=cfg.effective_embargo,
    )


def generate_expanding_folds(
    start_valid_pos: int,
    eval_start_pos: int,
    eval_end_pos_incl: int,
    min_train_days: int,
    test_step_days: int,
    barrier: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding walk-forward ``(train_idx, test_idx)`` arrays.

    Every fold strictly satisfies ``last_train + barrier <= first_test`` and
    ``len(train_idx) >= min_train_days``.
    """
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    first_test = eval_start_pos

    while first_test <= eval_end_pos_incl:
        last_test = min(first_test + test_step_days - 1, eval_end_pos_incl)
        last_train = first_test - barrier
        train_len = last_train - start_valid_pos + 1
        if train_len < min_train_days:
            raise ValueError(
                f"Fold starting at pos={first_test} has only {train_len} train rows "
                f"(< min_train_days={min_train_days})."
            )
        train_idx = np.arange(start_valid_pos, last_train + 1, dtype=np.int64)
        test_idx = np.arange(first_test, last_test + 1, dtype=np.int64)

        assert int(train_idx[-1]) < int(test_idx[0]), "Overlap between train and test!"
        assert int(train_idx[-1]) + barrier <= int(test_idx[0]), "Purge+embargo violated!"
        folds.append((train_idx, test_idx))
        first_test = last_test + 1

    return folds


def _prepare_dataset(
    btc_df: pd.DataFrame,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, ResearchHoldoutBoundaries]:
    features = build_features(btc_df)
    y_raw = build_raw_target(btc_df, horizon=cfg.horizon)
    y_bin = build_binary_target(y_raw)
    ewma_var = compute_ewma_variance(features["ret_log_1d"], lam=cfg.ewma_lambda, horizon=cfg.horizon)
    bounds = compute_boundaries(features, cfg=cfg)
    return features, y_raw, y_bin, ewma_var, bounds


def _run_folds(
    btc_df: pd.DataFrame,
    features: pd.DataFrame,
    y_raw: pd.Series,
    y_bin: pd.Series,
    ewma_var: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    cfg: Config,
    return_fold_artifacts: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    X_all = features.loc[:, list(FEATURES_12)].to_numpy(dtype=np.float64)
    y_raw_all = y_raw.to_numpy(dtype=np.float64)
    y_bin_all = y_bin.to_numpy(dtype=np.float64)
    var_all = ewma_var.to_numpy(dtype=np.float64)
    dates = btc_df.index

    records: list[pd.DataFrame] = []
    fold_meta: list[dict[str, Any]] = []

    for fold_id, (tr_idx, te_idx) in enumerate(folds):
        tr_valid = tr_idx[~np.isnan(y_raw_all[tr_idx])]
        assert not np.isnan(X_all[tr_valid]).any(), "NaN in training features!"
        assert not np.isnan(X_all[te_idx]).any(), "NaN in test features!"

        sample_weight = (
            np.full(len(tr_valid), 1.0 / cfg.horizon, dtype=np.float64)
            if cfg.horizon > 1
            else None
        )

        frame = pd.DataFrame(
            {
                "fold_id": fold_id,
                "y_raw": y_raw_all[te_idx],
                "ewma_var_h": var_all[te_idx],
                "close": btc_df["close"].to_numpy(dtype=np.float64)[te_idx],
                "open": btc_df["open"].to_numpy(dtype=np.float64)[te_idx],
                "is_zero_fee_regime": (
                    btc_df["is_zero_fee_regime"].to_numpy(dtype=bool)[te_idx]
                    if "is_zero_fee_regime" in btc_df.columns
                    else np.zeros(len(te_idx), dtype=bool)
                ),
            },
            index=dates[te_idx],
        )
        frame.index.name = "date"

        meta_entry: dict[str, Any] = {
            "fold_id": fold_id,
            "train_start_idx": int(tr_valid[0]),
            "train_end_idx": int(tr_valid[-1]),
            "test_start_idx": int(te_idx[0]),
            "test_end_idx": int(te_idx[-1]),
            "train_start_date": dates[tr_valid[0]].strftime("%Y-%m-%d"),
            "train_end_date": dates[tr_valid[-1]].strftime("%Y-%m-%d"),
            "test_start_date": dates[te_idx[0]].strftime("%Y-%m-%d"),
            "test_end_date": dates[te_idx[-1]].strftime("%Y-%m-%d"),
            "n_train": int(len(tr_valid)),
            "n_test": int(len(te_idx)),
        }

        if cfg.model_mode == "A":
            art = fit_mode_a_fold(
                X_all[tr_valid],
                y_raw_all[tr_valid],
                cfg=cfg,
                sample_weight=sample_weight,
            )
            preds = art.predict(X_all[te_idx])
            for k, v in preds.items():
                frame[k] = v
            frame["train_mean_raw"] = art.train_mean_raw
            if return_fold_artifacts:
                meta_entry["artifact"] = art
        else:
            splitter = PurgedTimeSeriesSplit(
                n_splits=3,
                purge=cfg.horizon + 1,
                embargo=cfg.effective_embargo,
            )
            art_b = fit_mode_b_fold(
                X_all[tr_valid],
                y_bin_all[tr_valid],
                cfg=cfg,
                cv_splitter=splitter,
            )
            probs = art_b.predict_proba_pos(X_all[te_idx])
            for k, v in probs.items():
                frame[k] = v
            frame["train_base_rate"] = art_b.base_rate
            frame["p0"] = art_b.p0
            frame["p1"] = art_b.p1
            frame["calibrated"] = art_b.calibrated
            if return_fold_artifacts:
                meta_entry["artifact"] = art_b
                meta_entry["cv_splitter"] = splitter

        records.append(frame)
        fold_meta.append(meta_entry)

    oos_df = pd.concat(records, axis=0)
    oos_df = oos_df.sort_index()
    assert not oos_df.index.has_duplicates, "Duplicate dates in walk-forward OOS output!"
    return oos_df, fold_meta


def run_research_walk_forward(
    btc_df: pd.DataFrame,
    cfg: Config = DEFAULT_CONFIG,
    return_fold_artifacts: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]], ResearchHoldoutBoundaries]:
    """Run expanding walk-forward strictly over the research window (hold-out UNTOUCHED)."""
    features, y_raw, y_bin, ewma_var, bounds = _prepare_dataset(btc_df, cfg)
    eval_start_pos = bounds.first_valid_pos + cfg.min_train_days - 1 + bounds.barrier
    folds = generate_expanding_folds(
        start_valid_pos=bounds.first_valid_pos,
        eval_start_pos=eval_start_pos,
        eval_end_pos_incl=bounds.last_research_pos,
        min_train_days=cfg.min_train_days,
        test_step_days=cfg.test_step_days,
        barrier=bounds.barrier,
    )
    logger.info(
        "Running research walk-forward (mode=%s, h=%d, folds=%d, OOS %s..%s, barrier=%d).",
        cfg.model_mode,
        cfg.horizon,
        len(folds),
        btc_df.index[eval_start_pos].strftime("%Y-%m-%d"),
        btc_df.index[bounds.last_research_pos].strftime("%Y-%m-%d"),
        bounds.barrier,
    )
    oos_df, fold_meta = _run_folds(
        btc_df,
        features,
        y_raw,
        y_bin,
        ewma_var,
        folds,
        cfg,
        return_fold_artifacts=return_fold_artifacts,
    )
    return oos_df, fold_meta, bounds


def run_holdout_walk_forward(
    btc_df: pd.DataFrame,
    cfg: Config = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, list[dict[str, Any]], ResearchHoldoutBoundaries]:
    """Generate hold-out predictions in ``continue_wf`` mode (call ONLY under hold-out lock)."""
    features, y_raw, y_bin, ewma_var, bounds = _prepare_dataset(btc_df, cfg)
    folds = generate_expanding_folds(
        start_valid_pos=bounds.first_valid_pos,
        eval_start_pos=bounds.first_holdout_pos,
        eval_end_pos_incl=bounds.last_holdout_pos,
        min_train_days=cfg.min_train_days,
        test_step_days=cfg.test_step_days,
        barrier=bounds.barrier,
    )
    logger.info(
        "Running HOLD-OUT continue_wf (mode=%s, h=%d, folds=%d, %s..%s).",
        cfg.model_mode,
        cfg.horizon,
        len(folds),
        btc_df.index[bounds.first_holdout_pos].strftime("%Y-%m-%d"),
        btc_df.index[bounds.last_holdout_pos].strftime("%Y-%m-%d"),
    )
    oos_df, fold_meta = _run_folds(btc_df, features, y_raw, y_bin, ewma_var, folds, cfg)
    return oos_df, fold_meta, bounds


def train_final_production_model(
    btc_df: pd.DataFrame,
    cfg: Config = DEFAULT_CONFIG,
    output_path: str = "models/final_ensemble.joblib",
) -> dict[str, Any]:
    """Optional helper: fit on all labeled rows and persist model + metadata via joblib."""
    import joblib

    features = build_features(btc_df)
    y_raw = build_raw_target(btc_df, horizon=cfg.horizon)
    valid = features.notna().all(axis=1) & y_raw.notna()
    X = features.loc[valid, list(FEATURES_12)].to_numpy(dtype=np.float64)
    y = y_raw.loc[valid].to_numpy(dtype=np.float64)

    art = fit_mode_a_fold(X, y, cfg=cfg)
    payload = {
        "artifact": art,
        "features": list(FEATURES_12),
        "config_hash": cfg.config_hash,
        "config": cfg.to_dict(),
        "train_first_date": features.loc[valid].index.min().strftime("%Y-%m-%d"),
        "train_last_date": features.loc[valid].index.max().strftime("%Y-%m-%d"),
        "n_train": int(valid.sum()),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, out)
    logger.info("Saved final production model to %s (%d rows).", out, payload["n_train"])
    return payload
