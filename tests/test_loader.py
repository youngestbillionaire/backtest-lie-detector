"""Tests for input reading and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from helpers import build, rows_from_returns
from lie_detector.loader import (
    DataError,
    build_analysis,
    read_benchmark_csv,
    read_trades_csv,
)


def test_read_trades_csv_missing_file(tmp_path) -> None:
    with pytest.raises(DataError, match="not found"):
        read_trades_csv(tmp_path / "missing.csv")


def test_read_trades_csv_missing_column(tmp_path) -> None:
    path = tmp_path / "trades.csv"
    pd.DataFrame({"date": ["2021-01-04"], "symbol": ["AAA"]}).to_csv(path, index=False)
    with pytest.raises(DataError, match="missing required columns"):
        read_trades_csv(path)


def test_bad_date_raises() -> None:
    rows = rows_from_returns([0.01, 0.01])
    rows[1]["signal_date"] = "not-a-date"
    with pytest.raises(DataError, match="empty or non-numeric"):
        build(rows)


def test_non_positive_price_raises() -> None:
    rows = rows_from_returns([0.01, 0.01])
    rows[0]["entry_price"] = 0.0
    with pytest.raises(DataError, match="zero or negative"):
        build(rows)


def test_negative_cost_raises() -> None:
    rows = rows_from_returns([0.01, 0.01], cost_bps=10.0)
    rows[0]["cost"] = -5.0
    with pytest.raises(DataError, match="negative"):
        build(rows)


def test_cost_arithmetic() -> None:
    rows = rows_from_returns([0.02], cost_bps=50.0)  # 50 bps round trip on 10,000 notional
    analysis = build(rows)
    trade = analysis.trades.iloc[0]
    assert trade["gross_return"] == pytest.approx(0.02)
    assert trade["cost_total"] == pytest.approx(50.0)
    assert trade["cost_ratio"] == pytest.approx(0.005)
    assert trade["net_return"] == pytest.approx(0.015)
    assert trade["net_pnl"] == pytest.approx(150.0)


def test_missing_cost_column_means_zero_cost() -> None:
    analysis = build(rows_from_returns([0.02, -0.01]))
    assert (analysis.trades["cost_total"] == 0.0).all()
    assert (analysis.trades["net_return"] == analysis.trades["gross_return"]).all()


def test_zero_cost_column_is_dropped_with_note() -> None:
    rows = rows_from_returns([0.02, 0.01], cost_bps=0.0)
    analysis = build(rows)
    assert "cost" not in analysis.trades.columns
    assert any("all zero" in note for note in analysis.notes)


def test_duplicate_rows_are_removed_with_note() -> None:
    rows = rows_from_returns([0.02, 0.01])
    analysis = build(rows + [dict(rows[0])])
    assert len(analysis.trades) == 2
    assert any("duplicate" in note for note in analysis.notes)


def test_rows_sorted_by_exit_date() -> None:
    rows = rows_from_returns([0.01, 0.02, 0.03], step_days=7, exit_lag_days=2)
    rows[2]["exit_date"] = "2021-01-05"  # closed before the first trade
    analysis = build(rows)
    assert list(analysis.trades["exit_price"])[0] == pytest.approx(round(100.0 * 1.03, 4))


def test_read_benchmark_from_returns(tmp_path) -> None:
    path = tmp_path / "bench.csv"
    pd.DataFrame({"date": ["2021-01-04", "2021-01-05"], "return": [0.01, -0.02]}).to_csv(path, index=False)
    series = read_benchmark_csv(path)
    assert list(series.to_numpy()) == pytest.approx([0.01, -0.02])


def test_read_benchmark_from_close(tmp_path) -> None:
    path = tmp_path / "bench.csv"
    pd.DataFrame({"date": ["2021-01-04", "2021-01-05", "2021-01-06"], "close": [100.0, 110.0, 99.0]}).to_csv(path, index=False)
    series = read_benchmark_csv(path)
    assert list(series.to_numpy()) == pytest.approx([0.10, -0.10])


def test_read_benchmark_errors(tmp_path) -> None:
    with pytest.raises(DataError, match="not found"):
        read_benchmark_csv(tmp_path / "missing.csv")
    no_price = tmp_path / "no_price.csv"
    pd.DataFrame({"date": ["2021-01-04"], "foo": [1.0]}).to_csv(no_price, index=False)
    with pytest.raises(DataError, match="needs one of these columns"):
        read_benchmark_csv(no_price)
    bad_date = tmp_path / "bad_date.csv"
    pd.DataFrame({"date": ["nope"], "return": [0.01]}).to_csv(bad_date, index=False)
    with pytest.raises(DataError, match="invalid date"):
        read_benchmark_csv(bad_date)


def test_build_analysis_requires_columns() -> None:
    with pytest.raises(DataError, match="missing required columns"):
        build_analysis(pd.DataFrame({"date": ["2021-01-04"]}))
