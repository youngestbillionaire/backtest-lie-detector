"""Numerical building blocks for the audit.

Every number that appears in a report is computed here or in a check module.
No result is hardcoded.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_ANNUALIZATION_DAYS = 90
MIN_TRADES_FOR_STATS = 10
Z_95_ONE_SIDED = 1.6448536269514722
Z_95_TWO_SIDED = 1.959963984540054


def _clean(values: Iterable[float] | pd.Series | np.ndarray) -> np.ndarray:
    """Return finite values as a 1-D float array."""
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def periods_per_year(dates: pd.Series) -> float | None:
    """Estimate trades per year from the calendar span of the trade dates.

    Returns ``None`` when the span is shorter than 90 days, because annualizing
    such a short sample would be misleading.
    """
    if len(dates) < 2:
        return None
    span_days = int((dates.max() - dates.min()).days)
    if span_days < MIN_ANNUALIZATION_DAYS:
        return None
    return len(dates) / (span_days / 365.25)


def sharpe_ratio(returns: Iterable[float], per_year: float = 1.0) -> float:
    """Mean / standard deviation of ``returns``, scaled by sqrt(per_year).

    Returns NaN for fewer than two observations or zero standard deviation.
    """
    r = _clean(returns)
    if r.size < 2:
        return math.nan
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        return math.nan
    return float(r.mean() / sd * math.sqrt(per_year))


def sharpe_standard_error(returns: Iterable[float]) -> float:
    """Per-period standard error of the Sharpe ratio.

    Uses the Lo (2002) / Mertens (2002) approximation that allows for skewness
    and excess kurtosis:

        Var(SR) = (1 + 0.5*SR^2 - skew*SR + (excess_kurt/4)*SR^2) / (n - 1)
    """
    r = _clean(returns)
    n = r.size
    if n < 3:
        return math.nan
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        return math.nan
    sr = float(r.mean() / sd)
    s = pd.Series(r)
    skew = float(np.nan_to_num(s.skew(), nan=0.0)) if n >= 3 else 0.0
    excess_kurt = float(np.nan_to_num(s.kurt(), nan=0.0)) if n >= 4 else 0.0
    variance = (1.0 + 0.5 * sr * sr - skew * sr + 0.25 * excess_kurt * sr * sr) / (n - 1)
    return math.sqrt(max(variance, 0.0))


@dataclass(frozen=True)
class SharpeEstimate:
    """Sharpe ratio estimate with a normal-approximation 95% confidence interval."""

    per_period: float
    annualized: float
    per_period_low: float
    per_period_high: float
    annualized_low: float
    annualized_high: float
    periods_per_year: float | None


def sharpe_estimate(returns: Iterable[float], per_year: float | None) -> SharpeEstimate:
    """Compute Sharpe per trade, its 95% CI, and the annualized version."""
    r = _clean(returns)
    sr = sharpe_ratio(r)
    se = sharpe_standard_error(r)
    low = sr - Z_95_TWO_SIDED * se if np.isfinite(se) else math.nan
    high = sr + Z_95_TWO_SIDED * se if np.isfinite(se) else math.nan
    scale = math.sqrt(per_year) if per_year else math.nan
    return SharpeEstimate(
        per_period=sr,
        annualized=sr * scale,
        per_period_low=low,
        per_period_high=high,
        annualized_low=low * scale,
        annualized_high=high * scale,
        periods_per_year=per_year,
    )


def t_statistic(returns: Iterable[float]) -> float:
    """t-statistic of the mean return against zero. NaN if undefined."""
    r = _clean(returns)
    if r.size < 2:
        return math.nan
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        return math.nan
    return float(r.mean() / (sd / math.sqrt(r.size)))


def two_sided_p_value(t_stat: float) -> float:
    """Two-sided p-value of a t-statistic using the normal approximation."""
    if not np.isfinite(t_stat):
        return math.nan
    return float(math.erfc(abs(t_stat) / math.sqrt(2.0)))


def max_drawdown(returns: Iterable[float]) -> float:
    """Largest peak-to-trough fall of the compounded equity curve, as a positive fraction."""
    r = _clean(returns)
    if r.size == 0:
        return math.nan
    equity = np.cumprod(1.0 + r)
    peaks = np.maximum.accumulate(equity)
    return float(np.max(1.0 - equity / peaks))


def compounded_return(returns: Iterable[float]) -> float:
    """Total compounded return of a return series."""
    r = _clean(returns)
    if r.size == 0:
        return math.nan
    return float(np.prod(1.0 + r) - 1.0)


def min_track_record_length(
    sharpe_per_period: float,
    skew: float,
    kurtosis: float,
    confidence_z: float = Z_95_ONE_SIDED,
) -> float:
    """Minimum number of observations needed to support a Sharpe ratio.

    Bailey & Lopez de Prado (2012): the expected t-statistic of a strategy with a
    true Sharpe of zero and a selective search is about 1.  A Sharpe estimated
    from fewer than this many observations is not distinguishable from luck at
    the chosen confidence level.  ``kurtosis`` is the raw (non-excess) kurtosis.
    """
    sr = sharpe_per_period
    if not np.isfinite(sr) or sr <= 0.0:
        return math.inf
    factor = 1.0 - skew * sr + 0.25 * (kurtosis - 1.0) * sr * sr
    return float(1.0 + max(factor, 0.0) * (confidence_z / sr) ** 2)


def monthly_returns(returns: Iterable[float], dates: pd.Series) -> pd.Series:
    """Compound returns by calendar month. Index is month-end timestamps."""
    series = pd.Series(np.asarray(returns, dtype=float), index=pd.DatetimeIndex(dates))
    grouped = (1.0 + series).groupby(series.index.to_period("M")).prod() - 1.0
    grouped.index = grouped.index.to_timestamp()
    return grouped.sort_index()


def r_squared_of_trend(equity: Iterable[float]) -> float:
    """R^2 of a straight-line fit to log(equity). Near 1.0 means a suspiciously smooth curve."""
    values = _clean(equity)
    if values.size < 3 or np.any(values <= 0.0):
        return math.nan
    y = np.log(values)
    x = np.arange(values.size, dtype=float)
    corr = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(corr):
        return math.nan
    return corr * corr


def win_rate(returns: Iterable[float]) -> float:
    """Share of trades with a strictly positive return."""
    r = _clean(returns)
    if r.size == 0:
        return math.nan
    return float(np.mean(r > 0.0))


def payoff_ratio(returns: Iterable[float]) -> float | None:
    """Average win divided by the absolute average loss. ``None`` if one side is empty."""
    r = _clean(returns)
    wins = r[r > 0.0]
    losses = r[r < 0.0]
    if wins.size == 0 or losses.size == 0:
        return None
    return float(wins.mean() / abs(losses.mean()))


def profit_factor(pnls: Iterable[float]) -> float | None:
    """Gross profit divided by gross loss. ``None`` if there are no losing trades."""
    p = _clean(pnls)
    gains = p[p > 0.0].sum()
    losses = -p[p < 0.0].sum()
    if losses == 0.0:
        return None
    return float(gains / losses)


def top_n_profit_share(pnls: Iterable[float], n: int = 5) -> float | None:
    """Share of total gross profit that comes from the ``n`` largest winners.

    Returns ``None`` when there is no positive P&L to divide by.
    """
    p = _clean(pnls)
    positive = p[p > 0.0]
    if positive.size == 0:
        return None
    top = np.sort(positive)[::-1][:n].sum()
    return float(top / positive.sum())
