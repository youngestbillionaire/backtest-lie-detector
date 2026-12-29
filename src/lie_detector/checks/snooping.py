"""Check 6: data snooping flags.

Best-period cherry picking (the chosen window is near the best one), a start
date at a local market bottom, and results that depend on one great month.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..metrics import monthly_returns
from ..models import Analysis, CheckResult, SubCheck, clamp, scored, unverifiable

KEY = "snooping"
TITLE = "Data snooping"
WEIGHT = 10.0
BOTTOM_WINDOW_DAYS = 21
MIN_BENCHMARK_HISTORY = 20
MIN_BENCHMARK_LOCAL = 3
MIN_MONTHS_FOR_WINDOW = 24
MIN_MONTHS_FOR_DROP = 12
MIN_TAIL_MONTHS = 12


def run(analysis: Analysis) -> CheckResult:
    """Run the start-date and window-cherry-picking sub-checks."""
    frame = analysis.trades
    subchecks: tuple[SubCheck, ...] = (
        _benchmark_bottom(frame, analysis.benchmark),
        _cherry_picked_window(frame),
        _drop_best_month(frame),
    )
    return CheckResult(key=KEY, title=TITLE, weight=WEIGHT, subchecks=subchecks)


def _benchmark_bottom(frame: pd.DataFrame, benchmark: pd.Series | None) -> SubCheck:
    """Check whether the first trade date sits at a local bottom of the benchmark."""
    if benchmark is None or benchmark.empty:
        return unverifiable(
            "Start date at a market bottom",
            5.0,
            ["No benchmark file: the start date cannot be compared with a market bottom."],
        )
    start = frame["entry_date"].min()
    levels = (1.0 + benchmark).cumprod()
    history = levels[levels.index <= start]
    if len(history) < MIN_BENCHMARK_HISTORY:
        return unverifiable(
            "Start date at a market bottom",
            5.0,
            [
                f"The benchmark has only {len(history)} observations up to the first trade date "
                f"({start:%Y-%m-%d}); need {MIN_BENCHMARK_HISTORY}. Start-date timing cannot be verified."
            ],
        )
    level_at_start = float(history.iloc[-1])
    percentile = float((history <= level_at_start).mean())
    window = levels[
        (levels.index >= start - pd.Timedelta(days=BOTTOM_WINDOW_DAYS))
        & (levels.index <= start + pd.Timedelta(days=BOTTOM_WINDOW_DAYS))
    ]
    if len(window) < MIN_BENCHMARK_LOCAL:
        return unverifiable(
            "Start date at a market bottom",
            5.0,
            ["The benchmark has too few observations around the first trade date."],
        )
    local_percentile = float((window <= level_at_start).mean())
    is_local_low = local_percentile <= 0.10
    points = 5.0 * clamp((0.30 - percentile) / 0.30) if is_local_low else 0.0
    evidence = [
        f"First trade date {start:%Y-%m-%d}: benchmark level is at the {percentile:.0%} percentile "
        f"of its {len(history)} observations up to that date and at the {local_percentile:.0%} "
        f"percentile of the +/-{BOTTOM_WINDOW_DAYS} day window."
    ]
    if is_local_low and points > 0.0:
        evidence.append(
            "The benchmark is near a local bottom on the first trade date. Starting at a market bottom flatters the result."
        )
    elif is_local_low:
        evidence.append(
            "The benchmark is near a local bottom on the first trade date, but not at a low percentile of its history."
        )
    else:
        evidence.append("The benchmark is not near a local bottom on the first trade date.")
    return scored(
        "Start date at a market bottom",
        points,
        5.0,
        evidence,
        {"start_percentile": percentile, "local_percentile": local_percentile, "is_local_low": bool(is_local_low)},
    )


def _sharpe_of(values: pd.Series) -> float:
    """Mean / standard deviation of a monthly return series. NaN if undefined."""
    if len(values) < 2:
        return math.nan
    sd = float(values.std(ddof=1))
    if sd == 0.0:
        return math.nan
    return float(values.mean() / sd)


def _cherry_picked_window(frame: pd.DataFrame) -> SubCheck:
    """Compare the full-period monthly Sharpe with every later start month."""
    monthly = monthly_returns(frame["net_return"], frame["entry_date"])
    if len(monthly) < MIN_MONTHS_FOR_WINDOW:
        return unverifiable(
            "Best-period cherry picking",
            3.0,
            [f"Only {len(monthly)} months of trades; need {MIN_MONTHS_FOR_WINDOW} to compare start dates."],
        )
    full = _sharpe_of(monthly)
    if not math.isfinite(full):
        return unverifiable("Best-period cherry picking", 3.0, ["Monthly return variance is zero."])
    last_start = len(monthly) - MIN_TAIL_MONTHS
    alternatives = [_sharpe_of(monthly.iloc[i:]) for i in range(0, last_start + 1)]
    alternatives = [value for value in alternatives if math.isfinite(value)]
    percentile = float(np.mean([value <= full for value in alternatives]))
    points = 3.0 * clamp((percentile - 0.92) / 0.08) if percentile >= 0.92 else 0.0
    evidence = [
        f"Full-period monthly Sharpe ({full:.2f}) is at the {percentile:.0%} percentile of "
        f"{len(alternatives)} start months (each keeping at least {MIN_TAIL_MONTHS} months)."
    ]
    if points > 0.0:
        evidence.append(
            "The chosen start is close to the best possible start among all start months: start-date cherry picking is likely."
        )
    else:
        evidence.append("The chosen start is not among the best possible start months.")
    return scored(
        "Best-period cherry picking",
        points,
        3.0,
        evidence,
        {"window_percentile": percentile, "alternative_starts": len(alternatives)},
    )


def _drop_best_month(frame: pd.DataFrame) -> SubCheck:
    """Check how much of the monthly Sharpe depends on the single best month."""
    monthly = monthly_returns(frame["net_return"], frame["entry_date"])
    if len(monthly) < MIN_MONTHS_FOR_DROP:
        return unverifiable(
            "Dependence on the best month",
            2.0,
            [f"Only {len(monthly)} months of trades; need {MIN_MONTHS_FOR_DROP}."],
        )
    full = _sharpe_of(monthly)
    if not math.isfinite(full) or full <= 0.0:
        return scored(
            "Dependence on the best month",
            0.0,
            2.0,
            ["Monthly Sharpe is not positive, so no month is carrying an inflated result."],
        )
    best = float(monthly.max())
    without_best = _sharpe_of(monthly.drop(monthly.idxmax()))
    drop = 1.0 - without_best / full if math.isfinite(without_best) else 1.0
    points = 2.0 * clamp((drop - 0.40) / 0.40)
    evidence = [
        f"Removing the best month ({best:+.1%}) lowers the monthly Sharpe from {full:.2f} to "
        f"{without_best:.2f} (a drop of {drop:.0%})."
    ]
    if points > 0.0:
        evidence.append("The result depends heavily on one month. Above a 40% drop is a warning.")
    else:
        evidence.append("The result does not depend on a single month.")
    return scored(
        "Dependence on the best month",
        points,
        2.0,
        evidence,
        {"best_month_return": best, "sharpe_drop": drop},
    )
