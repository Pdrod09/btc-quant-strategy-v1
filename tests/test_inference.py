"""Statistical inference unit tests (Prompt v2.3 Section 9, Test #16)."""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from config import CRYPTO_DAYS_PER_YEAR
from src.evaluate import (
    EULER_MASCHERONI,
    annual_to_daily_sharpe,
    daily_to_annual_sharpe,
    deflated_sharpe_ratio,
    expected_max_sharpe_daily,
    mertens_lo_sharpe_se,
    probabilistic_sharpe_ratio,
)
from scipy import stats


def test_16_unit_conversion_roundtrip() -> None:
    """Annual <-> daily Sharpe conversion is exact."""
    for sr_ann in (-1.5, 0.0, 0.85, 2.3):
        sr_d = annual_to_daily_sharpe(sr_ann, CRYPTO_DAYS_PER_YEAR)
        assert daily_to_annual_sharpe(sr_d, CRYPTO_DAYS_PER_YEAR) == pytest.approx(sr_ann, rel=1e-12)


def test_16_mertens_lo_se_special_cases_and_hand_calc() -> None:
    """Verify SR_d=0, normal returns (Lo formula), and hand-calculated non-normal example."""
    n_obs = 365 * 4  # T_years = 4.0

    # With SR_d = 0, SE_anual == 1 / sqrt(T_years) regardless of skew/kurtosis
    for skew, kurt in ((-3.0, 12.0), (0.0, 3.0), (2.5, 25.0)):
        se, ok = mertens_lo_sharpe_se(0.0, skew, kurt, n_obs=n_obs, annualization=365)
        assert ok is True
        assert se == pytest.approx(1.0 / math.sqrt(4.0), rel=1e-12)

    # Normal returns (skew=0, kurt=3): Lo formula sqrt((1 + 0.5 * SR_d^2) / T_years)
    sr_d = 0.05
    se_norm, ok = mertens_lo_sharpe_se(sr_d, 0.0, 3.0, n_obs=n_obs, annualization=365)
    assert ok is True
    assert se_norm == pytest.approx(math.sqrt((1.0 + 0.5 * sr_d ** 2) / 4.0), rel=1e-12)

    # Hand-calculated non-normal example:
    # sr_d = 0.08, skew = -0.5, kurt = 6.0, T_years = 2.0
    # radicand = 1 - (-0.5)*(0.08) + ((6 - 1)/4)*(0.08^2) = 1 + 0.04 + 1.25*0.0064 = 1.048
    # SE = sqrt(1.048 / 2.0) = sqrt(0.524)
    se_hand, ok = mertens_lo_sharpe_se(0.08, -0.5, 6.0, n_obs=730, annualization=365)
    assert ok is True
    assert se_hand == pytest.approx(math.sqrt(1.048 / 2.0), rel=1e-12)


def test_16_unit_guard_rejects_annualized_sharpe() -> None:
    """SE/PSR/DSR functions raise ValueError if |sr_diario| > 0.5."""
    with pytest.raises(ValueError, match="daily unit guard"):
        mertens_lo_sharpe_se(1.2, 0.0, 3.0, n_obs=1000)
    with pytest.raises(ValueError, match="daily unit guard"):
        probabilistic_sharpe_ratio(-0.9, 0.0, 0.0, 3.0, n_obs=1000)
    with pytest.raises(ValueError, match="daily unit guard"):
        deflated_sharpe_ratio(0.75, 0.0, 3.0, n_obs=1000, n_trials=5, var_sr_daily=0.001)


def test_16_dsr_monotonic_and_n_lt_2_logs_warning(caplog) -> None:
    """DSR decreases in N and Var[SR_d]; N < 2 emits logging.warning and returns PSR(0)."""
    sr_d = 0.06
    n_obs = 2000

    # Decreasing in N
    d_5 = deflated_sharpe_ratio(sr_d, 0.0, 3.0, n_obs, n_trials=5, var_sr_daily=0.0005)["dsr"]
    d_50 = deflated_sharpe_ratio(sr_d, 0.0, 3.0, n_obs, n_trials=50, var_sr_daily=0.0005)["dsr"]
    assert d_50 < d_5

    # Decreasing in Var[SR_d]
    d_lo_v = deflated_sharpe_ratio(sr_d, 0.0, 3.0, n_obs, n_trials=20, var_sr_daily=0.0002)["dsr"]
    d_hi_v = deflated_sharpe_ratio(sr_d, 0.0, 3.0, n_obs, n_trials=20, var_sr_daily=0.0020)["dsr"]
    assert d_hi_v < d_lo_v

    # Check exact SR_0 formula
    sr0 = expected_max_sharpe_daily(10, 0.001)
    expected_sr0 = math.sqrt(0.001) * (
        (1.0 - EULER_MASCHERONI) * stats.norm.ppf(1.0 - 1.0 / 10.0)
        + EULER_MASCHERONI * stats.norm.ppf(1.0 - 1.0 / (10.0 * math.e))
    )
    assert sr0 == pytest.approx(expected_sr0, rel=1e-12)

    # N < 2 must emit logging.warning (NOT warnings.warn) and fall back to PSR vs 0
    with caplog.at_level(logging.WARNING, logger="src.evaluate"):
        res_1 = deflated_sharpe_ratio(sr_d, 0.0, 3.0, n_obs, n_trials=1, var_sr_daily=0.0)
    assert res_1["is_psr_fallback"] is True
    psr0 = probabilistic_sharpe_ratio(sr_d, 0.0, 0.0, 3.0, n_obs)
    assert res_1["dsr"] == pytest.approx(psr0, rel=1e-12)
    assert any("N >= 2" in rec.message for rec in caplog.records)
