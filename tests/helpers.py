"""Shared test builders: small, explicit trades frames."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from lie_detector.loader import build_analysis
from lie_detector.models import Analysis, AuditOptions


def rows_from_returns(
    returns: Sequence[float],
    *,
    symbols: Sequence[str] | None = None,
    start: str = "2021-01-04",
    step_days: int = 7,
    signal_lag_days: int = 1,
    exit_lag_days: int = 3,
    entry_price: float = 100.0,
    quantity: int = 100,
    cost_bps: float | None = None,
) -> list[dict[str, object]]:
    """Build trade rows where ``exit_price`` reflects the given gross return.

    ``cost_bps`` is the round-trip cost in basis points of entry notional.
    When it is ``None`` the row has no ``cost`` key at all.
    """
    rows: list[dict[str, object]] = []
    for i, gross in enumerate(returns):
        date = pd.Timestamp(start) + pd.Timedelta(days=step_days * i)
        row: dict[str, object] = {
            "date": date.date().isoformat(),
            "symbol": symbols[i] if symbols is not None else "AAA",
            "entry_price": entry_price,
            "exit_price": round(entry_price * (1.0 + gross), 4),
            "quantity": quantity,
            "signal_date": (date - pd.Timedelta(days=signal_lag_days)).date().isoformat(),
            "exit_date": (date + pd.Timedelta(days=exit_lag_days)).date().isoformat(),
        }
        if cost_bps is not None:
            row["cost"] = round(entry_price * quantity * cost_bps / 10_000.0, 4)
        rows.append(row)
    return rows


def rows_from_monthly(
    monthly: Sequence[float],
    *,
    trades_per_month: int = 2,
    symbol: str = "AAA",
    entry_price: float = 100.0,
    quantity: int = 100,
) -> list[dict[str, object]]:
    """Build trade rows whose compounded return in each calendar month equals ``monthly[m]``."""
    rows: list[dict[str, object]] = []
    for month, month_return in enumerate(monthly):
        per_trade = (1.0 + month_return) ** (1.0 / trades_per_month) - 1.0
        for k in range(trades_per_month):
            date = pd.Timestamp("2021-01-10") + pd.DateOffset(months=month, days=k * 12)
            rows.append(
                {
                    "date": date.date().isoformat(),
                    "symbol": symbol,
                    "entry_price": entry_price,
                    "exit_price": round(entry_price * (1.0 + per_trade), 4),
                    "quantity": quantity,
                    "signal_date": (date - pd.Timedelta(days=1)).date().isoformat(),
                    "exit_date": (date + pd.Timedelta(days=2)).date().isoformat(),
                }
            )
    return rows


def build(
    rows: list[dict[str, object]],
    benchmark: pd.Series | None = None,
    **options: object,
) -> Analysis:
    """Turn row dicts into an Analysis with the given audit options."""
    frame = pd.DataFrame(rows)
    return build_analysis(frame, benchmark=benchmark, options=AuditOptions(**options), source="test.csv")


def benchmark_from_returns(returns: Sequence[float], start: str = "2020-01-01") -> pd.Series:
    """Build a daily benchmark return Series from a list of returns."""
    dates = pd.bdate_range(start=start, periods=len(returns))
    return pd.Series(list(returns), index=dates, name="benchmark")
