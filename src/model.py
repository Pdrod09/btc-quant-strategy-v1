"""Models, calibration, EWMA variance, shrinkage, and predictive OOS metrics (Prompt v2.3 Section 4).

Supports two selectable modes:
- Mode A (official default): Regression of expected log return ``y_{t,h}``
  with ``TrainOnlyClipper -> StandardScaler -> Ridge(100.0)`` (or ``HuberRegressor``)
  and ``XGBRegressor`` (frozen conservative params), 50/50 ensemble, and
  shrinkage toward ``train_mean`` (or ``zero``).
- Mode B (comparative): Probabilistic classification of ``y_raw > 0`` using
  version-aware ``make_logreg()`` and ``XGBClassifier``, wrapped in
  ``CalibratedClassifierCV`` with strictly temporal ``PurgedTimeSeriesSplit``
  (never default stratified CV). ``p0``/``p1`` are computed from out-of-fold
  probabilities strictly inside each training window.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from packaging.version import Version
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from config import DEFAULT_CONFIG, Config
from src.features import TrainOnlyClipper

logger = logging.getLogger(__name__)

MIN_TRAIN_FOR_CALIBRATION = 1000


def make_logreg(max_iter: int = 1000) -> LogisticRegression:
    """Create L2 LogisticRegression equivalent to C=0.5 without deprecation warnings.

    Verified for ``scikit-learn==1.10.0``: the objective is normalized by
    ``1 / n_samples`` on both logloss and L2 penalty:
    ``(1/n) * sum(logloss) + 0.5 * alpha * (1/n) * ||w||^2``,
    so ``alpha = 1 / C = 2.0`` is equivalent to ``C = 0.5``.
    """
    ver = Version(sklearn.__version__)
    if ver >= Version("1.10"):
        return LogisticRegression(l1_ratio=0.0, alpha=2.0, max_iter=max_iter)
    if ver >= Version("1.8"):
        return LogisticRegression(l1_ratio=0.0, C=0.5, max_iter=max_iter)
    return LogisticRegression(penalty="l2", C=0.5, max_iter=max_iter)


def make_linear_regressor_pipeline(cfg: Config = DEFAULT_CONFIG) -> Pipeline:
    """Build causal Mode A linear anchor Pipeline: clipper -> scaler -> Ridge/Huber."""
    clipper = TrainOnlyClipper(
        method=cfg.clip_method,
        lower_pct=cfg.clip_lower_pct,
        upper_pct=cfg.clip_upper_pct,
        mad_k=cfg.clip_mad_k,
    )
    if cfg.linear_model_a == "ridge":
        est = Ridge(alpha=cfg.ridge_alpha)
    elif cfg.linear_model_a == "huber":
        est = HuberRegressor(
            epsilon=cfg.huber_epsilon,
            alpha=cfg.huber_alpha,
            max_iter=cfg.huber_max_iter,
        )
    else:
        raise ValueError(f"Unsupported linear_model_a: {cfg.linear_model_a!r}")

    return Pipeline([("clipper", clipper), ("scaler", StandardScaler()), ("model", est)])


def make_logreg_pipeline(cfg: Config = DEFAULT_CONFIG, max_iter: int = 1000) -> Pipeline:
    """Build causal Mode B linear anchor Pipeline: clipper -> scaler -> LogisticRegression."""
    clipper = TrainOnlyClipper(
        method=cfg.clip_method,
        lower_pct=cfg.clip_lower_pct,
        upper_pct=cfg.clip_upper_pct,
        mad_k=cfg.clip_mad_k,
    )
    return Pipeline(
        [("clipper", clipper), ("scaler", StandardScaler()), ("model", make_logreg(max_iter=max_iter))]
    )


def make_xgb_regressor(
    cfg: Config = DEFAULT_CONFIG,
    objective: str | None = None,
    huber_slope: float | None = None,
) -> XGBRegressor:
    """Create deterministic regularized XGBRegressor from frozen config."""
    params = cfg.xgb_params
    if objective is not None:
        params["objective"] = objective
        if objective == "reg:pseudohubererror":
            if huber_slope is None:
                raise ValueError("huber_slope should be scaled (~0.03-0.05) when using reg:pseudohubererror.")
            params["huber_slope"] = huber_slope
    return XGBRegressor(**params)


def make_xgb_classifier(cfg: Config = DEFAULT_CONFIG) -> XGBClassifier:
    """Create deterministic regularized XGBClassifier from frozen config."""
    params = cfg.xgb_params
    params.setdefault("eval_metric", "logloss")
    return XGBClassifier(**params)


def compute_ewma_variance(
    daily_log_returns: pd.Series,
    lam: float = 0.94,
    horizon: int = 1,
) -> pd.Series:
    """Compute strictly causal RiskMetrics zero-mean EWMA variance scaled to horizon ``h``.

    Recursion: ``sigma2_1d[t] = lam * sigma2_1d[t-1] + (1 - lam) * r_t^2``.
    Horizon scaling (linear variance approximation): ``sigma2_h[t] = h * sigma2_1d[t]``.
    """
    if not (0.0 <= lam < 1.0):
        raise ValueError(f"lam must be in [0, 1), got {lam}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    rets = daily_log_returns.astype(np.float64)
    out = np.full(len(rets), np.nan, dtype=np.float64)
    arr = rets.to_numpy(dtype=np.float64)

    var_prev: float | None = None
    for i, r in enumerate(arr):
        if np.isnan(r):
            continue
        r2 = r * r
        if var_prev is None:
            var_prev = r2
        else:
            var_prev = lam * var_prev + (1.0 - lam) * r2
        out[i] = var_prev * horizon

    return pd.Series(out, index=daily_log_returns.index, name=f"ewma_var_h{horizon}")


def apply_mu_shrinkage(
    mu_hat: np.ndarray | float,
    train_mean: float,
    shrinkage: float = 0.5,
    shrink_target: str = "train_mean",
) -> np.ndarray | float:
    """Shrink predicted log return toward ``train_mean`` (or ``0.0``) prior to Kelly sizing."""
    if not (0.0 < shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in (0, 1], got {shrinkage}")
    if shrink_target == "train_mean":
        m = train_mean
    elif shrink_target == "zero":
        m = 0.0
    else:
        raise ValueError(f"Invalid shrink_target: {shrink_target!r}")
    return m + shrinkage * (mu_hat - m)


@dataclass(frozen=True)
class ModeAFitArtifacts:
    """Fitted estimators and metadata for a single Mode A training window."""

    linear_pipeline: Pipeline
    xgb_model: XGBRegressor
    train_mean_raw: float
    target_winsor_bounds: tuple[float, float] | None
    target_mean_bias: float
    weights: tuple[float, float]
    mu_shrinkage: float
    shrink_target: str

    def predict(self, X: np.ndarray | pd.DataFrame) -> dict[str, np.ndarray]:
        mu_lin = np.asarray(self.linear_pipeline.predict(X), dtype=np.float64)
        mu_xgb = np.asarray(self.xgb_model.predict(X), dtype=np.float64)
        w0, w1 = self.weights
        mu_ens = w0 * mu_lin + w1 * mu_xgb
        mu_shrunk = np.asarray(
            apply_mu_shrinkage(
                mu_ens,
                train_mean=self.train_mean_raw,
                shrinkage=self.mu_shrinkage,
                shrink_target=self.shrink_target,
            ),
            dtype=np.float64,
        )
        return {
            "pred_linear": mu_lin,
            "pred_xgb": mu_xgb,
            "pred_ensemble": mu_ens,
            "pred_shrunk": mu_shrunk,
        }


@dataclass(frozen=True)
class ModeBFitArtifacts:
    """Fitted estimators and OOF calibration percentiles for a single Mode B training window."""

    linear_estimator: Any
    xgb_estimator: Any
    calibrated: bool
    base_rate: float
    p0: float
    p1: float
    weights: tuple[float, float]

    def predict_proba_pos(self, X: np.ndarray | pd.DataFrame) -> dict[str, np.ndarray]:
        p_lin = np.asarray(self.linear_estimator.predict_proba(X)[:, 1], dtype=np.float64)
        p_xgb = np.asarray(self.xgb_estimator.predict_proba(X)[:, 1], dtype=np.float64)
        w0, w1 = self.weights
        p_ens = w0 * p_lin + w1 * p_xgb
        return {
            "prob_linear": p_lin,
            "prob_xgb": p_xgb,
            "prob_ensemble": p_ens,
        }


def fit_mode_a_fold(
    X_train: np.ndarray,
    y_train_raw: np.ndarray,
    cfg: Config = DEFAULT_CONFIG,
    sample_weight: np.ndarray | None = None,
) -> ModeAFitArtifacts:
    """Fit Mode A linear anchor + XGBoost strictly on a single purged training fold."""
    from src.features import winsorize_train_target

    train_mean_raw = float(np.mean(y_train_raw))
    if cfg.target_transform == "winsorize":
        y_fit, lo, hi, bias = winsorize_train_target(
            y_train_raw,
            lower_pct=cfg.winsor_lower_pct,
            upper_pct=cfg.winsor_upper_pct,
        )
        winsor_bounds: tuple[float, float] | None = (lo, hi)
    else:
        y_fit = np.asarray(y_train_raw, dtype=np.float64)
        winsor_bounds = None
        bias = 0.0

    lin_pipe = make_linear_regressor_pipeline(cfg)
    if sample_weight is not None:
        lin_pipe.fit(X_train, y_fit, model__sample_weight=sample_weight)
    else:
        lin_pipe.fit(X_train, y_fit)

    xgb_model = make_xgb_regressor(cfg)
    xgb_model.fit(X_train, y_fit, sample_weight=sample_weight)

    return ModeAFitArtifacts(
        linear_pipeline=lin_pipe,
        xgb_model=xgb_model,
        train_mean_raw=train_mean_raw,
        target_winsor_bounds=winsor_bounds,
        target_mean_bias=bias,
        weights=cfg.ensemble_weights,
        mu_shrinkage=cfg.mu_shrinkage,
        shrink_target=cfg.shrink_target,
    )


def fit_mode_b_fold(
    X_train: np.ndarray,
    y_train_bin: np.ndarray,
    cfg: Config = DEFAULT_CONFIG,
    cv_splitter: Any = None,
) -> ModeBFitArtifacts:
    """Fit Mode B classifiers with strictly temporal calibration and OOF ``p0``/``p1``.

    Always wraps the full Pipeline (clipper + scaler + model) inside
    ``CalibratedClassifierCV(cv=PurgedTimeSeriesSplit(...))`` when ``n >= 1000``.
    Never uses default stratified/shuffled CV.
    """
    y_int = np.asarray(y_train_bin, dtype=np.int64)
    base_rate = float(np.mean(y_int))
    n = len(y_int)

    lin_pipe = make_logreg_pipeline(cfg)
    xgb_pipe = Pipeline(
        [
            (
                "clipper",
                TrainOnlyClipper(
                    method=cfg.clip_method,
                    lower_pct=cfg.clip_lower_pct,
                    upper_pct=cfg.clip_upper_pct,
                    mad_k=cfg.clip_mad_k,
                ),
            ),
            ("model", make_xgb_classifier(cfg)),
        ]
    )

    if cv_splitter is None:
        raise ValueError("Mode B requires an explicit temporal cv_splitter (e.g., PurgedTimeSeriesSplit).")

    # Compute out-of-fold probabilities strictly temporally for p0/p1 (no in-sample overfit)
    oof_probs: list[np.ndarray] = []
    w0, w1 = cfg.ensemble_weights
    for tr_idx, va_idx in cv_splitter.split(X_train):
        if len(np.unique(y_int[tr_idx])) < 2:
            continue
        m_lin = make_logreg_pipeline(cfg).fit(X_train[tr_idx], y_int[tr_idx])
        m_xgb = make_xgb_classifier(cfg).fit(X_train[tr_idx], y_int[tr_idx])
        p_va = w0 * m_lin.predict_proba(X_train[va_idx])[:, 1] + w1 * m_xgb.predict_proba(X_train[va_idx])[:, 1]
        oof_probs.append(p_va)

    if oof_probs:
        oof_all = np.concatenate(oof_probs)
        p0 = float(np.percentile(oof_all, cfg.p0_pct))
        p1 = float(np.percentile(oof_all, cfg.p1_pct))
    else:
        logger.warning("Mode B OOF probability buffer empty (single-class splits); falling back to base rate.")
        p0 = base_rate
        p1 = base_rate

    calibrated = n >= MIN_TRAIN_FOR_CALIBRATION
    if calibrated:
        lin_est: Any = CalibratedClassifierCV(estimator=lin_pipe, method="sigmoid", cv=cv_splitter)
        xgb_est: Any = CalibratedClassifierCV(estimator=xgb_pipe, method="sigmoid", cv=cv_splitter)
        lin_est.fit(X_train, y_int)
        xgb_est.fit(X_train, y_int)
    else:
        logger.info("Skipping Mode B probability calibration: train size %d < %d.", n, MIN_TRAIN_FOR_CALIBRATION)
        lin_est = lin_pipe.fit(X_train, y_int)
        xgb_est = xgb_pipe.fit(X_train, y_int)

    return ModeBFitArtifacts(
        linear_estimator=lin_est,
        xgb_estimator=xgb_est,
        calibrated=calibrated,
        base_rate=base_rate,
        p0=p0,
        p1=p1,
        weights=cfg.ensemble_weights,
    )


def _newey_west_mean_se(series: np.ndarray, maxlags: int) -> float:
    """Compute Newey-West HAC standard error of the sample mean using statsmodels."""
    import statsmodels.api as sm

    y = np.asarray(series, dtype=np.float64)
    if len(y) <= maxlags + 2 or np.allclose(y, y[0]):
        return float("nan")
    res = sm.OLS(y, np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return float(res.bse[0])


def compute_predictive_metrics_mode_a(
    oos_df: pd.DataFrame,
    horizon: int = 1,
) -> dict[str, Any]:
    """Evaluate Mode A OOS predictions strictly against raw ``y_raw`` (never winsorized)."""
    df = oos_df.dropna(subset=["y_raw"]).copy()
    y = df["y_raw"].to_numpy(dtype=np.float64)
    baseline = df["train_mean_raw"].to_numpy(dtype=np.float64)

    mse_base = float(np.mean((y - baseline) ** 2))
    mae_base = float(np.mean(np.abs(y - baseline)))
    dir_base = float(np.mean((y > 0) == (baseline > 0)))

    results: dict[str, Any] = {
        "n_eval": int(len(df)),
        "horizon": int(horizon),
        "baseline_const_train_mean": {
            "mse": mse_base,
            "mae": mae_base,
            "r2_oos": 0.0,
            "spearman_ic": 0.0,
            "dir_acc": dir_base,
        },
    }

    for col, label in [
        ("pred_linear", "linear"),
        ("pred_xgb", "xgb"),
        ("pred_ensemble", "ensemble"),
        ("pred_shrunk", "ensemble_shrunk"),
    ]:
        if col not in df.columns:
            continue
        p = df[col].to_numpy(dtype=np.float64)
        mse = float(np.mean((y - p) ** 2))
        mae = float(np.mean(np.abs(y - p)))
        r2_oos = float(1.0 - mse / mse_base) if mse_base > 0 else float("nan")
        if np.std(p) > 0 and np.std(y) > 0:
            ic_res = stats.spearmanr(p, y)
            ic = float(ic_res.statistic)
            ic_pval = float(ic_res.pvalue)
        else:
            ic, ic_pval = 0.0, 1.0
        dir_acc = float(np.mean(np.sign(p) == np.sign(y)))

        entry: dict[str, float] = {
            "mse": mse,
            "mae": mae,
            "r2_oos": r2_oos,
            "spearman_ic": ic,
            "spearman_pval": ic_pval,
            "dir_acc": dir_acc,
            "delta_mse_vs_base": mse - mse_base,
            "delta_mae_vs_base": mae - mae_base,
        }
        if horizon > 1:
            loss_diff = (y - baseline) ** 2 - (y - p) ** 2
            entry["hac_se_loss_diff"] = _newey_west_mean_se(loss_diff, maxlags=max(1, horizon - 1))
        results[label] = entry

    return results


def compute_predictive_metrics_mode_b(oos_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate Mode B OOS probability predictions against binary ``y_raw > 0``."""
    df = oos_df.dropna(subset=["y_raw"]).copy()
    y_bin = (df["y_raw"].to_numpy(dtype=np.float64) > 0.0).astype(np.int64)
    base_prob = np.clip(df["train_base_rate"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)

    ll_base = float(log_loss(y_bin, base_prob, labels=[0, 1]))
    brier_base = float(brier_score_loss(y_bin, base_prob))
    auc_base = float(roc_auc_score(y_bin, base_prob)) if len(np.unique(y_bin)) > 1 else float("nan")

    results: dict[str, Any] = {
        "n_eval": int(len(df)),
        "baseline_const_base_rate": {
            "log_loss": ll_base,
            "brier": brier_base,
            "auc": auc_base,
        },
    }

    for col, label in [
        ("prob_linear", "linear"),
        ("prob_xgb", "xgb"),
        ("prob_ensemble", "ensemble"),
    ]:
        if col not in df.columns:
            continue
        p = np.clip(df[col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        results[label] = {
            "log_loss": float(log_loss(y_bin, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y_bin, p)),
            "auc": float(roc_auc_score(y_bin, p)) if len(np.unique(y_bin)) > 1 else float("nan"),
        }

    return results
