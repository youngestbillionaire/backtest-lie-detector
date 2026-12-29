"""Tests for check 4: costs."""

from __future__ import annotations

import numpy as np

from helpers import build, rows_from_returns
from lie_detector.checks import costs
from lie_detector.metrics import sharpe_ratio


def _alternating(mean: float, amplitude: float, n: int) -> list[float]:
    signs = np.ones(n)
    signs[1::2] = -1.0
    return (mean + amplitude * signs).tolist()


def test_missing_cost_column_is_flagged() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 60), step_days=7)
    result = costs.run(build(rows))
    assumption = result.subchecks[0]
    assert assumption.points == 8.0
    assert assumption.status == "fail"
    assert assumption.metrics["median_per_side_bps"] == 0.0
    assert any("gross" in item for item in assumption.evidence)


def test_zero_cost_column_is_flagged_like_missing() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 60), step_days=7, cost_bps=0.0)
    assumption = costs.run(build(rows)).subchecks[0]
    assert assumption.points == 8.0
    assert any("every cost is zero" in item for item in assumption.evidence)


def test_realistic_cost_passes_assumption() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 60), step_days=7, cost_bps=20.0)
    assumption = costs.run(build(rows)).subchecks[0]
    assert assumption.points == 0.0
    assert assumption.metrics["median_per_side_bps"] == 10.0
    assert assumption.metrics["total_recorded_cost"] > 0.0


def test_low_cost_scores_proportionally() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 60), step_days=7, cost_bps=5.0)
    assumption = costs.run(build(rows)).subchecks[0]
    assert assumption.points == 6.0  # 2.5 bps per side: 8 * (1 - 2.5/10)
    assert assumption.status == "fail"  # 6 of 8 is 75%


def test_generous_cost_scores_zero() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 60), step_days=7, cost_bps=40.0)
    assert costs.run(build(rows)).subchecks[0].points == 0.0


def test_scenario_sharpes_are_ordered() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 120), step_days=7, cost_bps=20.0)
    result = costs.run(build(rows))
    metrics = result.subchecks[1].metrics
    assert metrics["gross_sharpe"] > metrics["sharpe_10bps"] > metrics["sharpe_25bps"] > metrics["sharpe_50bps"]


def test_scenario_sharpes_match_recomputation() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 120), step_days=7, cost_bps=20.0)
    analysis = build(rows)
    metrics = costs.run(analysis).subchecks[1].metrics
    per_year = metrics["trades_per_year"]
    gross = analysis.trades["gross_return"].to_numpy()
    assert metrics["gross_sharpe"] == sharpe_ratio(gross, per_year)
    assert metrics["sharpe_25bps"] == sharpe_ratio(gross - 25.0 / 10_000.0, per_year)
    assert metrics["sharpe_50bps"] == sharpe_ratio(gross - 50.0 / 10_000.0, per_year)


def test_edge_that_dies_at_25_bps_is_full_fail() -> None:
    # Mean gross 20 bps per trade, 300 trades over 2.5 years: gross Sharpe is positive,
    # at 25 bps round trip the mean turns negative.
    rows = rows_from_returns(_alternating(0.002, 0.02, 300), step_days=3)
    result = costs.run(build(rows))
    scenario = result.subchecks[1]
    assert scenario.metrics["gross_sharpe"] > 0.0
    assert scenario.metrics["sharpe_25bps"] < 0.0
    assert scenario.points == 12.0
    assert scenario.status == "fail"
    assert "does not survive" in scenario.evidence[-1]
    assert result.score == 20.0


def test_robust_edge_loses_no_scenario_points() -> None:
    rows = rows_from_returns(_alternating(0.012, 0.02, 120), step_days=7, cost_bps=20.0)
    scenario = costs.run(build(rows)).subchecks[1]
    assert scenario.points < 1.0
    assert scenario.metrics["sharpe_25bps"] > 0.0


def test_short_span_cannot_annualize() -> None:
    rows = rows_from_returns(_alternating(0.004, 0.02, 5), step_days=7, cost_bps=20.0)
    result = costs.run(build(rows))
    assert result.subchecks[1].status == "cannot_verify"
    assert result.score == 0.0
