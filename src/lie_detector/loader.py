"""Read and validate input CSVs.

Any input problem raises :class:`DataError` with a message that says what to fix.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .models import Analysis, AuditOptions

REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "entry_price",
    "exit_price",
    "quantity",
    "signal_date",
)
OPTIONAL_COLUMNS: tuple[str, ...] = ("exit_date", "cost", "sample")
BENCHMARK_RETURN_COLUMNS: tuple[str, ...] = ("return", "returns", "ret", "daily_return")
BENCHMARK_PRICE_COLUMNS: tuple[str, ...] = ("close", "adj_close", "price", "level")


class DataError(ValueError):
    """Raised when an input file is missing, malformed, or inconsistent."""


def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Lower-case column names and turn spaces into underscores."""
    out = frame.copy()
    out.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in out.columns]
    return out


def read_trades_csv(path: str | Path) -> pd.DataFrame:
    """Read a trades CSV and check that the required columns exist."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DataError(f"Trades file not found: {file_path}")
    try:
        frame = pd.read_csv(file_path)
    except Exception as exc:  # pandas raises several unrelated types on bad CSV
        raise DataError(f"Could not read {file_path} as CSV: {exc}") from exc
    frame = _normalise_columns(frame)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise DataError(
            f"{file_path.name} is missing required columns: {', '.join(missing)}. "
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}."
        )
    if frame.empty:
        raise DataError(f"{file_path.name} has no rows.")
    return frame


def read_benchmark_csv(path: str | Path) -> pd.Series:
    """Read a benchmark CSV with a ``date`` column and either returns or a price column.

    Returns a daily simple-return Series indexed by date.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise DataError(f"Benchmark file not found: {file_path}")
    try:
        frame = pd.read_csv(file_path)
    except Exception as exc:
        raise DataError(f"Could not read {file_path} as CSV: {exc}") from exc
    frame = _normalise_columns(frame)
    if "date" not in frame.columns:
        raise DataError(f"{file_path.name} needs a 'date' column.")
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise DataError(f"{file_path.name}: {int(dates.isna().sum())} rows have an invalid date.")

    return_col = next((c for c in BENCHMARK_RETURN_COLUMNS if c in frame.columns), None)
    price_col = next((c for c in BENCHMARK_PRICE_COLUMNS if c in frame.columns), None)
    if return_col is not None:
        values = pd.to_numeric(frame[return_col], errors="coerce")
        if values.isna().any():
            raise DataError(f"{file_path.name}: {int(values.isna().sum())} rows have a non-numeric {return_col}.")
        returns = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(dates), name="benchmark")
    elif price_col is not None:
        prices = pd.to_numeric(frame[price_col], errors="coerce")
        if prices.isna().any() or (prices <= 0).any():
            raise DataError(f"{file_path.name}: {price_col} must be positive and numeric on every row.")
        series = pd.Series(prices.to_numpy(), index=pd.DatetimeIndex(dates)).sort_index()
        returns = series.pct_change().dropna()
        returns.name = "benchmark"
    else:
        raise DataError(
            f"{file_path.name} needs one of these columns: "
            f"{', '.join(BENCHMARK_RETURN_COLUMNS + BENCHMARK_PRICE_COLUMNS)}."
        )

    returns = returns[~returns.index.duplicated(keep="last")].sort_index()
    returns = returns[np.isfinite(returns.to_numpy())]
    if returns.empty:
        raise DataError(f"{file_path.name} has no usable benchmark rows.")
    return returns


def build_analysis(
    raw: pd.DataFrame,
    benchmark: pd.Series | None = None,
    options: AuditOptions | None = None,
    source: str = "",
    benchmark_source: str = "",
) -> Analysis:
    """Validate a raw trades frame and add the derived columns every check needs."""
    frame = _normalise_columns(raw)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise DataError(f"Trades data is missing required columns: {', '.join(missing)}.")
    if frame.empty:
        raise DataError("Trades data has no rows.")

    notes: list[str] = []
    frame["symbol"] = frame["symbol"].astype(str).str.strip()

    for col in ("date", "signal_date"):
        frame[col] = pd.to_datetime(frame[col], errors="coerce")
    for col in ("entry_price", "exit_price", "quantity"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    bad = frame[["date", "signal_date", "entry_price", "exit_price", "quantity"]].isna().any(axis=1)
    if bad.any():
        raise DataError(
            f"{int(bad.sum())} rows have an empty or non-numeric date, signal_date, price, or quantity."
        )
    if (frame["symbol"] == "").any():
        raise DataError(f"{int((frame['symbol'] == '').sum())} rows have an empty symbol.")
    non_positive = (frame["entry_price"] <= 0) | (frame["exit_price"] <= 0) | (frame["quantity"] <= 0)
    if non_positive.any():
        raise DataError(
            f"{int(non_positive.sum())} rows have a zero or negative price or quantity."
        )

    has_exit = False
    if "exit_date" in frame.columns:
        frame["exit_date"] = pd.to_datetime(frame["exit_date"], errors="coerce")
        has_exit = bool(frame["exit_date"].notna().any())
        if has_exit:
            missing_exit = int(frame["exit_date"].isna().sum())
            if missing_exit:
                notes.append(
                    f"{missing_exit} trades have no exit_date; holding period is unknown for them."
                )
        else:
            frame = frame.drop(columns=["exit_date"])
            notes.append("exit_date column is empty and was ignored.")
    if not has_exit:
        frame["exit_date"] = pd.NaT

    entry_notional = frame["entry_price"] * frame["quantity"]
    frame["gross_return"] = (frame["exit_price"] - frame["entry_price"]) / frame["entry_price"]
    frame["gross_pnl"] = (frame["exit_price"] - frame["entry_price"]) * frame["quantity"]

    if "cost" in frame.columns:
        frame["cost"] = pd.to_numeric(frame["cost"], errors="coerce")
        if frame["cost"].notna().any() and bool((frame["cost"].dropna() != 0).any()):
            missing_cost = int(frame["cost"].isna().sum())
            if missing_cost:
                notes.append(f"{missing_cost} trades have no cost value; they are treated as zero cost.")
            frame["cost"] = frame["cost"].fillna(0.0)
            if bool((frame["cost"] < 0).any()):
                raise DataError("The cost column contains negative values.")
            frame["cost_total"] = frame["cost"].astype(float)
        else:
            frame = frame.drop(columns=["cost"])
            frame["cost_total"] = 0.0
            notes.append("cost column is empty or all zero and was ignored.")
    else:
        frame["cost_total"] = 0.0

    frame["cost_ratio"] = frame["cost_total"] / entry_notional
    frame["net_return"] = frame["gross_return"] - frame["cost_ratio"]
    frame["net_pnl"] = frame["gross_pnl"] - frame["cost_total"]
    frame["entry_date"] = frame["date"]
    frame["holding_days"] = (
        (frame["exit_date"] - frame["entry_date"]).dt.days if has_exit else np.nan
    )

    heavy = int((frame["cost_ratio"] > 0.05).sum())
    if heavy:
        notes.append(
            f"{heavy} trades have recorded costs above 5% of entry notional. "
            "Check that 'cost' is the total currency cost per trade."
        )

    if "sample" in frame.columns:
        frame["sample"] = frame["sample"].astype(str).str.strip().str.lower()
        frame.loc[frame["sample"].isin(["", "nan", "none"]), "sample"] = np.nan
        if not frame["sample"].notna().any():
            frame = frame.drop(columns=["sample"])

    key_cols = ["symbol", "date", "signal_date", "entry_price", "exit_price", "quantity"]
    duplicates = int(frame.duplicated(subset=key_cols).sum())
    if duplicates:
        frame = frame.drop_duplicates(subset=key_cols)
        notes.append(f"{duplicates} exact duplicate rows were removed.")

    sort_col = "exit_date" if has_exit else "entry_date"
    if has_exit:
        frame["_sort_date"] = frame["exit_date"].fillna(frame["entry_date"])
    else:
        frame["_sort_date"] = frame["entry_date"]
    frame = frame.sort_values(["_sort_date", "symbol"], kind="mergesort").drop(columns=["_sort_date"])
    frame = frame.reset_index(drop=True)

    return Analysis(
        trades=frame,
        benchmark=benchmark,
        options=options or AuditOptions(),
        source=source,
        benchmark_source=benchmark_source,
        notes=notes,
    )
