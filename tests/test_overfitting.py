"""Tests for check 3: overfitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import build, rows_from_returns
from lie_detector.checks import overfitting


def _alternating(mean: float, amplitude: float, n: int) -> np.ndarray:
    """Returns with mean ``mean`` and a stable standard deviation near ``amplitude``."""
    signs = np.ones(n)
    signs[1::2] = -1.0
    return mean + amplitude * signs


def test_min_track_record_shortfall_is_flagged() -> None:
    # 30 trades, per-trade Sharpe ~0.05 -> needs more than 1000 trades at 95% confidence.
    returns = _alternating(0.001, 0.02, 30)
    sub = overfitting._minimum_track_record(returns)
    assert sub.metrics["min_track_record"] > 500
    assert sub.points == 8.0
    assert sub.status == "fail"
    assert "needs at least" in sub.evidence[0]


def test_min_track_record_supported_is_not_flagged() -> None:
    returns = _alternating(0.001, 0.005, 500)  # per-trade Sharpe 0.2, needs ~70 trades
    sub = overfitting._minimum_track_record(returns)
    assert sub.points == 0.0
    assert sub.metrics["trades"] == 500
    assert sub.metrics["min_track_record"] < 500


def test_min_track_record_without_positive_sharpe_passes_with_note() -> None:
    sub = overfitting._minimum_track_record(np.array([-0.01, 0.005] * 20))
    assert sub.points == 0.0
    assert "nothing to flag" in sub.evidence[0]


def test_smooth_curve_is_flagged() -> None:
    # 48 trades every 15 days with steady positive returns: 24 positive months, near-straight curve.
    result = overfitting.run(build(rows_from_returns([0.02] * 48, step_days=15)))
    shape = result.subchecks[1]
    assert shape.metrics["positive_month_share"] == 1.0
    assert shape.metrics["log_equity_r2"] > 0.95
    assert shape.points == 6.0
    assert shape.status == "fail"


NOISY_RETURNS = [0.04, -0.04, 0.05, -0.05, 0.03, -0.03]


def test_noisy_curve_is_not_flagged() -> None:
    returns = NOISY_RETURNS * 8
    result = overfitting.run(build(rows_from_returns(returns, step_days=15)))
    shape = result.subchecks[1]
    assert shape.metrics["positive_month_share"] < 0.75
    assert shape.metrics["log_equity_r2"] < 0.6
    assert shape.points == 0.0


def test_short_history_cannot_judge_curve_shape() -> None:
    result = overfitting.run(build(rows_from_returns([0.02] * 6, step_days=10)))
    shape = result.subchecks[1]
    assert shape.status == "cannot_verify"
    assert shape.points == 0.0


def test_parameter_load() -> None:
    returns = _alternating(0.01, 0.02, 100)
    heavy = overfitting._parameter_load(returns, params=50)  # 2 trades per parameter
    assert heavy.points == 3.0
    assert heavy.metrics["trades_per_param"] == 2.0
    light = overfitting._parameter_load(returns, params=5)  # 20 trades per parameter
    assert light.points == 0.0
    missing = overfitting._parameter_load(returns, params=None)
    assert missing.status == "cannot_verify"


def _with_sample(returns: list[float], labels: list[str]) -> list[dict[str, object]]:
    rows = rows_from_returns(returns)
    for row, label in zip(rows, labels):
        row["sample"] = label
    return rows


def test_in_sample_only_is_flagged() -> None:
    returns = _alternating(0.01, 0.02, 60).tolist()
    rows = _with_sample(returns, ["in-sample"] * 60)
    split = overfitting.run(build(rows)).subchecks[3]
    assert split.points == 3.0
    assert split.status == "fail"
    assert "none are out-of-sample" in split.evidence[0]


def test_out_of_sample_decay_is_flagged() -> None:
    in_sample = _alternating(0.01, 0.02, 60)  # per-trade Sharpe 0.5
    out_sample = _alternating(0.0, 0.02, 60)  # per-trade Sharpe 0.0
    rows = _with_sample(
        in_sample.tolist() + out_sample.tolist(),
        ["in-sample"] * 60 + ["out-of-sample"] * 60,
    )
    split = overfitting.run(build(rows)).subchecks[3]
    assert split.points == 3.0
    assert split.metrics["out_of_sample_sharpe"] == pytest.approx(0.0)
    assert "keeps only 0%" in split.evidence[1]


def test_out_of_sample_holds_up_is_not_flagged() -> None:
    in_sample = _alternating(0.01, 0.02, 60)
    out_sample = _alternating(0.009, 0.02, 60)
    rows = _with_sample(
        in_sample.tolist() + out_sample.tolist(),
        ["in-sample"] * 60 + ["oos"] * 60,
    )
    split = overfitting.run(build(rows)).subchecks[3]
    assert split.points == 0.0


def test_oos_start_date_split() -> None:
    returns = _alternating(0.01, 0.02, 60).tolist() + _alternating(0.0, 0.02, 60).tolist()
    rows = rows_from_returns(returns, step_days=7)
    split_date = pd.Timestamp(rows[60]["date"])
    split = overfitting.run(build(rows, oos_start=split_date, oos_start_label=str(split_date.date()))).subchecks[3]
    assert split.points == 3.0
    assert "proxy" in split.evidence[0]


def test_no_split_information_is_cannot_verify() -> None:
    rows = rows_from_returns(NOISY_RETURNS * 8, step_days=15)
    result = overfitting.run(build(rows, params=2))  # 24 trades per parameter
    assert result.subchecks[2].points == 0.0
    assert [sub.name for sub in result.unverified] == ["Walk-forward split"]
    assert result.score == 0.0
    assert result.status == "cannot_verify"
