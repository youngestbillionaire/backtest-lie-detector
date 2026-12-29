"""Tests for check 2: survivorship bias."""

from __future__ import annotations

from collections.abc import Sequence

from helpers import build, rows_from_returns
from lie_detector.checks import survivorship


def _rows(per_symbol: dict[str, Sequence[float]], step_days: int = 30) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for symbol, returns in per_symbol.items():
        rows.extend(
            rows_from_returns(list(returns), symbols=[symbol] * len(returns), step_days=step_days)
        )
    return rows


def test_all_winners_all_alive_is_flagged() -> None:
    per_symbol = {f"W{i}": [0.02] * 12 for i in range(6)}
    result = survivorship.run(build(_rows(per_symbol)))
    assert result.subchecks[0].points == 8.0
    assert result.subchecks[0].metrics["profitable_share"] == 1.0
    assert result.subchecks[1].points == 4.0
    assert result.subchecks[1].metrics["early_stop_share"] == 0.0
    assert result.score == 12.0
    assert result.status == "fail"
    assert any("delisted" in item.lower() for item in result.subchecks[1].evidence)


def test_mixed_winners_and_early_stoppers_pass() -> None:
    per_symbol: dict[str, Sequence[float]] = {}
    for i in range(3):
        per_symbol[f"W{i}"] = [0.02] * 12
    for i in range(3):
        per_symbol[f"L{i}"] = [-0.02] * 12
    # One symbol stops trading halfway: its last trade is far before the period end.
    per_symbol["GONE"] = [0.02] * 5
    frame = build_analysis = build(_rows(per_symbol))
    result = survivorship.run(frame)
    winner = result.subchecks[0]
    early = result.subchecks[1]
    assert winner.points == 0.0
    assert winner.metrics["profitable_share"] == 4 / 7
    assert early.points == 0.0
    assert early.metrics["early_stop_share"] == 1 / 7
    assert result.score == 0.0


def test_universe_claim_gap_is_flagged() -> None:
    per_symbol = {f"S{i}": ([0.02, -0.02] * 6) for i in range(6)}
    rows = _rows(per_symbol)
    small_claim = survivorship.run(build(rows, universe_size=60))
    claim = small_claim.subchecks[2]
    assert claim.status == "fail"
    assert claim.points == 3.0
    assert claim.metrics["coverage"] == 0.1

    close_claim = survivorship.run(build(rows, universe_size=7))
    assert close_claim.subchecks[2].points == 0.0

    impossible = survivorship.run(build(rows, universe_size=3))
    assert impossible.subchecks[2].points == 3.0
    assert "inconsistent" in impossible.subchecks[2].evidence[0]


def test_missing_universe_claim_is_cannot_verify() -> None:
    per_symbol: dict[str, Sequence[float]] = {f"S{i}": ([0.02, -0.02] * 6) for i in range(5)}
    per_symbol["GONE"] = [0.02] * 5  # one symbol stops trading early
    result = survivorship.run(build(_rows(per_symbol)))
    names = [sub.name for sub in result.unverified]
    assert names == ["Universe claim"]
    assert result.score == 0.0
    assert result.status == "cannot_verify"


def test_too_few_symbols_is_cannot_verify() -> None:
    rows = _rows({"AAA": [0.02] * 12, "BBB": [0.02] * 12})
    result = survivorship.run(build(rows))
    assert result.score == 0.0
    names = [sub.name for sub in result.unverified]
    assert "Winner share across symbols" in names
    assert "Symbols that stop trading early" in names
