"""Tests for check 5: statistics honesty."""

from __future__ import annotations

import pytest

from helpers import build, rows_from_returns
from lie_detector.checks import statistics


def _alternating(mean: float, amplitude: float, n: int) -> list[float]:
    signs = [1.0 if i % 2 == 0 else -1.0 for i in range(n)]
    return [mean + amplitude * s for s in signs]


def test_headline_numbers_are_reported_and_not_scored() -> None:
    rows = rows_from_returns(_alternating(0.01, 0.03, 60), cost_bps=20.0)
    headline = statistics.run(build(rows)).subchecks[0]
    assert headline.points == 0.0
    assert headline.max_points == 0.0
    text = " ".join(headline.evidence)
    assert "Annualized Sharpe" in text
    assert "95% CI" in text
    assert "Max drawdown" in text
    assert "Mean trade return" in text


def test_profit_concentration_is_flagged() -> None:
    # 5 large winners, 15 small losers: the top 5 trades are 100% of gross profit.
    returns = [-0.01] * 15 + [0.10] * 5
    concentration = statistics.run(build(rows_from_returns(returns))).subchecks[1]
    assert concentration.metrics["top_n_share"] == 1.0
    assert concentration.points == 4.0
    assert concentration.status == "fail"
    assert "top 5 trades" in concentration.evidence[0]


def test_spread_profit_is_not_flagged() -> None:
    returns = _alternating(0.005, 0.02, 80)
    concentration = statistics.run(build(rows_from_returns(returns))).subchecks[1]
    assert concentration.metrics["top_n_share"] < 0.35
    assert concentration.points == 0.0


def test_no_losing_trades_is_flagged_as_unverifiable_claim() -> None:
    returns = [0.01 + 0.001 * (i % 5) for i in range(30)]
    win_payoff = statistics.run(build(rows_from_returns(returns))).subchecks[3]
    assert win_payoff.points == 2.0
    assert win_payoff.status == "fail"
    assert win_payoff.metrics["payoff_ratio"] is None
    assert any("100% win rate is not credible" in item for item in win_payoff.evidence)


def test_high_win_rate_with_small_wins_is_flagged() -> None:
    # 80% win rate, but wins are 10x smaller than losses: profit factor below 1.
    returns = [0.001] * 16 + [-0.01] * 4
    win_payoff = statistics.run(build(rows_from_returns(returns))).subchecks[3]
    assert win_payoff.metrics["win_rate"] == 0.8
    assert win_payoff.metrics["profit_factor"] < 1.0
    assert win_payoff.points == 2.0
    assert any("profit factor is below 1" in item for item in win_payoff.evidence)


def test_healthy_win_rate_and_payoff_pass() -> None:
    returns = [0.03] * 12 + [-0.02] * 8  # 60% win rate, payoff 1.5, break-even 40%
    win_payoff = statistics.run(build(rows_from_returns(returns))).subchecks[3]
    assert win_payoff.points == 0.0
    assert win_payoff.metrics["breakeven_win_rate"] == pytest.approx(0.4)
    assert "break-even win rate 40%" in win_payoff.evidence[0]


def test_sharpe_interval_including_zero_is_flagged() -> None:
    # Tiny mean, big noise: positive Sharpe but not distinguishable from zero.
    returns = _alternating(0.002, 0.028, 30)
    significance = statistics.run(build(rows_from_returns(returns))).subchecks[2]
    assert significance.metrics["ci_low"] <= 0.0
    assert significance.points == 2.0
    assert "includes zero" in significance.evidence[1]


def test_significant_sharpe_passes() -> None:
    returns = _alternating(0.03, 0.02, 60)
    significance = statistics.run(build(rows_from_returns(returns))).subchecks[2]
    assert significance.metrics["ci_low"] > 0.0
    assert significance.points == 0.0


def test_weak_t_stat_is_flagged() -> None:
    returns = _alternating(0.001, 0.02, 12)
    t_sub = statistics.run(build(rows_from_returns(returns))).subchecks[4]
    assert t_sub.metrics["t_stat"] < 1.645
    assert 1.5 < t_sub.points <= 2.0
    assert "not significant" in t_sub.evidence[1]


def test_strong_t_stat_passes() -> None:
    returns = _alternating(0.03, 0.02, 60)
    t_sub = statistics.run(build(rows_from_returns(returns))).subchecks[4]
    assert t_sub.metrics["t_stat"] > 1.645
    assert t_sub.points == 0.0


def test_too_few_trades_cannot_be_scored() -> None:
    result = statistics.run(build(rows_from_returns([0.01, -0.01, 0.02, 0.01])))
    assert result.score == 0.0
    names = [sub.name for sub in result.unverified]
    assert "Return concentration" in names
    assert "Win rate vs payoff ratio" in names
    assert "t-statistic of mean return" in names
