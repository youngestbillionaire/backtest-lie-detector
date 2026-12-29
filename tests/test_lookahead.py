"""Tests for check 1: lookahead bias."""

from __future__ import annotations

import pandas as pd

from helpers import build, rows_from_returns
from lie_detector.checks import lookahead


def _late(rows: list[dict[str, object]], indices: list[int], days: int = 2) -> None:
    for i in indices:
        entry = pd.Timestamp(rows[i]["date"])
        rows[i]["signal_date"] = (entry + pd.Timedelta(days=days)).date().isoformat()


def test_clean_signals_score_zero() -> None:
    result = lookahead.run(build(rows_from_returns([0.01, -0.02, 0.03] * 10)))
    assert result.score == 0.0
    assert result.status == "pass"
    assert result.unverified == ()


def test_signal_after_entry_is_flagged() -> None:
    rows = rows_from_returns([0.01] * 20)
    _late(rows, [0, 1, 2, 3])  # 20% of trades signal after entry
    result = lookahead.run(build(rows))
    late = result.subchecks[0]
    assert late.status == "fail"
    assert late.points == 17.0
    assert late.metrics["late_trades"] == 4
    assert any("did not exist yet" in item for item in late.evidence)
    assert result.status == "fail"


def test_small_late_fraction_scores_proportionally() -> None:
    rows = rows_from_returns([0.01] * 100)
    _late(rows, [0, 1, 2, 3, 4])  # 5% late -> full 17 points
    assert lookahead.run(build(rows)).subchecks[0].points == 17.0
    rows = rows_from_returns([0.01] * 200)
    _late(rows, [0, 1])  # 1% late -> 17 * 0.2 = 3.4 points
    assert lookahead.run(build(rows)).subchecks[0].points == 3.4


def test_all_same_day_signals_flagged() -> None:
    rows = rows_from_returns([0.01] * 10)
    for row in rows:
        row["signal_date"] = row["date"]
    result = lookahead.run(build(rows))
    same_day = result.subchecks[1]
    assert same_day.points == 5.0
    assert same_day.metrics["same_day_trades"] == 10
    assert "same close" in " ".join(same_day.evidence)


def test_partial_same_day_signals_score_proportionally() -> None:
    rows = rows_from_returns([0.01] * 20)
    for i in [0, 1, 2, 3, 4]:  # 25% -> full 5 points
        rows[i]["signal_date"] = rows[i]["date"]
    assert lookahead.run(build(rows)).subchecks[1].points == 5.0


def test_missing_exit_date_is_cannot_verify() -> None:
    rows = rows_from_returns([0.01] * 10)
    for row in rows:
        del row["exit_date"]
    result = lookahead.run(build(rows))
    assert result.score == 0.0
    assert result.status == "cannot_verify"
    names = [sub.name for sub in result.unverified]
    assert names == ["Trade chronology"]
    assert "cannot be checked" in result.unverified[0].evidence[0]


def test_exit_before_entry_is_flagged() -> None:
    rows = rows_from_returns([0.01] * 20)
    entry = pd.Timestamp(rows[5]["date"])
    rows[5]["exit_date"] = (entry - pd.Timedelta(days=1)).date().isoformat()
    result = lookahead.run(build(rows))
    chronology = result.subchecks[2]
    assert chronology.metrics["impossible_timelines"] == 1
    assert chronology.points == 3.0
    assert "entered" in " ".join(chronology.evidence) and "exited" in " ".join(chronology.evidence)


def test_exit_before_signal_is_flagged() -> None:
    rows = rows_from_returns([0.01] * 40)
    entry = pd.Timestamp(rows[2]["date"])
    rows[2]["exit_date"] = (entry + pd.Timedelta(days=1)).date().isoformat()
    rows[2]["signal_date"] = (entry + pd.Timedelta(days=2)).date().isoformat()
    chronology = lookahead.run(build(rows)).subchecks[2]
    assert chronology.metrics["impossible_timelines"] == 1
    assert chronology.status == "fail"
