"""Tests for check 6: data snooping flags."""

from __future__ import annotations

import pandas as pd
import pytest

from helpers import benchmark_from_returns, build, rows_from_monthly, rows_from_returns
from lie_detector.checks import snooping


def _bottom_benchmark() -> pd.Series:
    """Rises for 100 days, falls for 100 days, then rallies: day 200 is the bottom."""
    returns = [0.001] * 100 + [-0.005] * 100 + [0.006] * 100
    return benchmark_from_returns(returns, start="2020-01-01")


def _rising_benchmark() -> pd.Series:
    return benchmark_from_returns([0.001] * 300, start="2020-01-01")


def test_start_at_benchmark_bottom_is_flagged() -> None:
    benchmark = _bottom_benchmark()
    start = benchmark.index[200].date().isoformat()
    rows = rows_from_returns([0.01, -0.005] * 10, start=start, step_days=7)
    sub = snooping.run(build(rows, benchmark=benchmark)).subchecks[0]
    assert sub.status == "fail"
    assert sub.metrics["is_local_low"] is True
    assert sub.metrics["start_percentile"] < 0.05
    assert sub.metrics["local_percentile"] <= 0.10
    assert sub.points > 4.5
    assert "market bottom" in sub.evidence[1]


def test_start_away_from_bottom_passes() -> None:
    benchmark = _rising_benchmark()
    start = benchmark.index[200].date().isoformat()
    rows = rows_from_returns([0.01, -0.005] * 10, start=start, step_days=7)
    sub = snooping.run(build(rows, benchmark=benchmark)).subchecks[0]
    assert sub.points == 0.0
    assert sub.metrics["start_percentile"] == 1.0


def test_missing_benchmark_is_cannot_verify() -> None:
    rows = rows_from_returns([0.01, -0.005] * 10)
    sub = snooping.run(build(rows)).subchecks[0]
    assert sub.status == "cannot_verify"
    assert sub.points == 0.0
    assert "No benchmark file" in sub.evidence[0]


def test_short_benchmark_history_is_cannot_verify() -> None:
    benchmark = benchmark_from_returns([0.001] * 50, start="2020-01-01")
    rows = rows_from_returns([0.01, -0.005] * 10, start="2021-01-10", step_days=7)  # after the benchmark ends
    sub = snooping.run(build(rows, benchmark=benchmark)).subchecks[0]
    assert sub.status == "cannot_verify"


def test_best_window_cherry_picking_is_flagged() -> None:
    # 12 strong months, then 24 choppy flat months. The full window has the best Sharpe
    # of every possible start month: the start looks cherry-picked.
    monthly = [0.08] * 12 + [0.01, -0.01] * 12
    result = snooping.run(build(rows_from_monthly(monthly)))
    window = result.subchecks[1]
    assert window.metrics["window_percentile"] == 1.0
    assert window.points == pytest.approx(3.0)
    assert window.status == "fail"
    assert "cherry picking" in window.evidence[1]


STEADY_MONTHLY = [0.03, -0.02, 0.025, -0.015, 0.035, -0.025, 0.02, -0.01, 0.03, -0.02, 0.025, -0.015] * 2


def test_steady_noisy_strategy_is_not_flagged_for_cherry_picking() -> None:
    window = snooping.run(build(rows_from_monthly(STEADY_MONTHLY))).subchecks[1]
    assert window.metrics["window_percentile"] < 0.92
    assert window.points == 0.0


def test_dependence_on_best_month_is_flagged() -> None:
    # Alternating +/-3% months with one huge month: almost all of the Sharpe is that month.
    monthly = [0.03, -0.03] * 11 + [0.01, 0.60]
    drop = snooping.run(build(rows_from_monthly(monthly))).subchecks[2]
    assert drop.metrics["sharpe_drop"] > 0.8
    assert drop.points == pytest.approx(2.0)
    assert "depends heavily on one month" in drop.evidence[1]


def test_result_without_a_dominant_month_passes() -> None:
    monthly = [0.04, -0.02, 0.03, -0.01, 0.05, -0.03, 0.02, -0.015, 0.04, -0.025, 0.03, -0.02] * 2
    drop = snooping.run(build(rows_from_monthly(monthly))).subchecks[2]
    assert drop.metrics["sharpe_drop"] < 0.4
    assert drop.points == 0.0
    assert "does not depend on a single month" in drop.evidence[1]


def test_short_monthly_history_cannot_verify_window_and_month_drop() -> None:
    monthly = [0.02, -0.01, 0.03, -0.02, 0.01, -0.005]
    result = snooping.run(build(rows_from_monthly(monthly)))
    names = [sub.name for sub in result.unverified]
    assert "Best-period cherry picking" in names
    assert "Dependence on the best month" in names
    assert result.score == 0.0
