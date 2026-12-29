"""Tests for the numerical building blocks."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lie_detector import metrics


def test_sharpe_ratio_basic() -> None:
    returns = [0.01, -0.005, 0.02, 0.0, 0.01]
    expected = np.mean(returns) / np.std(returns, ddof=1)
    assert metrics.sharpe_ratio(returns) == pytest.approx(expected)


def test_sharpe_ratio_annualizes_with_periods_per_year() -> None:
    returns = [0.01, -0.005, 0.02, 0.0, 0.01]
    assert metrics.sharpe_ratio(returns, per_year=12.0) == pytest.approx(metrics.sharpe_ratio(returns) * math.sqrt(12.0))


def test_sharpe_ratio_edge_cases() -> None:
    assert math.isnan(metrics.sharpe_ratio([0.01]))
    assert math.isnan(metrics.sharpe_ratio([0.01, 0.01, 0.01]))


def test_sharpe_standard_error_normal_case() -> None:
    # Lo (2002) with zero skew and zero excess kurtosis: SE = sqrt((1 + 0.5*SR^2) / (n-1)).
    returns = np.array([0.01, -0.01, 0.02, -0.02, 0.015, -0.005, 0.0, 0.01])
    sr = np.mean(returns) / np.std(returns, ddof=1)
    sym = np.concatenate([returns, -returns])  # symmetric: skew = 0
    sr_sym = np.mean(sym) / np.std(sym, ddof=1)
    se = metrics.sharpe_standard_error(sym)
    approx = math.sqrt((1 + 0.5 * sr_sym**2) / (len(sym) - 1))
    assert se == pytest.approx(approx, rel=0.15)
    assert math.isnan(metrics.sharpe_standard_error([0.01, 0.01, 0.01]))


def test_sharpe_estimate_confidence_interval() -> None:
    rng = np.random.default_rng(5)
    returns = rng.normal(0.001, 0.01, 300)
    estimate = metrics.sharpe_estimate(returns, per_year=100.0)
    assert estimate.per_period_low < estimate.per_period < estimate.per_period_high
    assert estimate.annualized_low < estimate.annualized < estimate.annualized_high
    assert estimate.annualized == pytest.approx(estimate.per_period * 10.0)
    no_annual = metrics.sharpe_estimate(returns, per_year=None)
    assert math.isnan(no_annual.annualized)


def test_max_drawdown_known_series() -> None:
    # Equity: 1.10, 0.88, 0.924 -> peak 1.10 to trough 0.88 is a 20% drawdown.
    assert metrics.max_drawdown([0.10, -0.20, 0.05]) == pytest.approx(0.20)


def test_compounded_return() -> None:
    assert metrics.compounded_return([0.10, -0.10]) == pytest.approx(0.99 - 1.0)


def test_t_statistic_and_p_value() -> None:
    rng = np.random.default_rng(1)
    returns = rng.normal(0.01, 0.02, 50)
    t_stat = metrics.t_statistic(returns)
    assert t_stat == pytest.approx(np.mean(returns) / (np.std(returns, ddof=1) / math.sqrt(50)))
    assert 0.0 < metrics.two_sided_p_value(1.96) < 0.06
    assert math.isnan(metrics.t_statistic([0.01]))


def test_min_track_record_length_matches_formula() -> None:
    sr, skew, kurt = 0.1, 0.0, 3.0
    z = 1.6448536269514722
    expected = 1.0 + (1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr * sr) * (z / sr) ** 2
    assert metrics.min_track_record_length(sr, skew, kurt) == pytest.approx(expected)
    assert math.isinf(metrics.min_track_record_length(0.0, 0.0, 3.0))
    assert math.isinf(metrics.min_track_record_length(-0.1, 0.0, 3.0))


def test_monthly_returns_compound_within_month() -> None:
    dates = pd.Series(pd.to_datetime(["2021-01-05", "2021-01-20", "2021-02-03"]))
    monthly = metrics.monthly_returns([0.10, 0.10, -0.50], dates)
    assert len(monthly) == 2
    assert monthly.iloc[0] == pytest.approx(0.21)
    assert monthly.iloc[1] == pytest.approx(-0.50)


def test_r_squared_of_trend() -> None:
    straight = np.array([1.0, 1.1, 1.21, 1.331, 1.4641])  # constant 10% growth
    assert metrics.r_squared_of_trend(straight) == pytest.approx(1.0)
    noisy = np.array([1.0, 1.5, 0.8, 1.6, 0.9])
    assert metrics.r_squared_of_trend(noisy) < 0.5
    assert math.isnan(metrics.r_squared_of_trend([1.0, -1.0, 2.0]))


def test_win_rate_payoff_and_profit_factor() -> None:
    returns = [0.10, 0.20, -0.10, -0.20, 0.0]
    assert metrics.win_rate(returns) == pytest.approx(0.4)
    assert metrics.payoff_ratio(returns) == pytest.approx(0.15 / 0.15)
    assert metrics.profit_factor(returns) == pytest.approx(0.30 / 0.30)
    assert metrics.payoff_ratio([0.1, 0.2]) is None
    assert metrics.profit_factor([0.1, 0.2]) is None
    assert metrics.payoff_ratio([-0.1, -0.2]) is None


def test_top_n_profit_share() -> None:
    pnls = [100.0, 50.0, 25.0, 25.0, -1000.0]
    assert metrics.top_n_profit_share(pnls, n=2) == pytest.approx(150.0 / 200.0)
    assert metrics.top_n_profit_share([-1.0, -2.0]) is None


def test_periods_per_year() -> None:
    dates = pd.Series(pd.to_datetime(["2021-01-01", "2021-12-31"]))
    assert metrics.periods_per_year(dates) == pytest.approx(2.0 / (364.0 / 365.25), rel=1e-3)
    short = pd.Series(pd.to_datetime(["2021-01-01", "2021-02-01"]))
    assert metrics.periods_per_year(short) is None
