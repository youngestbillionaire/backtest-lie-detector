"""Check 3: overfitting.

Tests whether the trade count, the smoothness of the curve, the parameter load,
and the in-sample / out-of-sample split can support the result.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..metrics import (
    MIN_TRADES_FOR_STATS,
    min_track_record_length,
    monthly_returns,
    periods_per_year,
    r_squared_of_trend,
    sharpe_ratio,
)
from ..models import Analysis, AuditOptions, CheckResult, SubCheck, clamp, scored, unverifiable

KEY = "overfitting"
TITLE = "Overfitting"
WEIGHT = 20.0
MIN_TRADES_PER_PARAM = 20.0
MIN_MONTHS_FOR_SHAPE = 12
MIN_OOS_TRADES = 10

_IN_LABELS = {"in-sample", "in_sample", "insample", "in sample", "is", "train"}
_OUT_LABELS = {"out-of-sample", "out_of_sample", "oos", "out of sample", "test", "walk-forward", "walk_forward"}


def run(analysis: Analysis) -> CheckResult:
    """Run the overfitting sub-checks."""
    frame = analysis.trades
    returns = frame["net_return"].to_numpy(dtype=float)
    subchecks: tuple[SubCheck, ...] = (
        _minimum_track_record(returns),
        _curve_smoothness(frame),
        _parameter_load(returns, analysis.options.params),
        _walk_forward(frame, analysis.options),
    )
    return CheckResult(key=KEY, title=TITLE, weight=WEIGHT, subchecks=subchecks)


def _minimum_track_record(returns: np.ndarray) -> SubCheck:
    """Compare the trade count with the minimum track record for the observed Sharpe."""
    n = int(returns.size)
    mean = float(returns.mean()) if n else math.nan
    sd = float(returns.std(ddof=1)) if n > 1 else 0.0
    if n < MIN_TRADES_FOR_STATS or mean <= 0.0 or sd == 0.0:
        return scored(
            "Trades vs claimed Sharpe (minimum track record)",
            0.0,
            8.0,
            [f"{n} trades and no positive Sharpe: the minimum track record test has nothing to flag."],
        )
    series = pd.Series(returns)
    sr = mean / sd
    skew = float(np.nan_to_num(series.skew(), nan=0.0))
    kurtosis = float(np.nan_to_num(series.kurt(), nan=0.0)) + 3.0
    required = min_track_record_length(sr, skew, kurtosis)
    if n >= required:
        evidence = [
            f"{n} trades support a per-trade Sharpe of {sr:.3f} at 95% confidence "
            f"(minimum {required:.0f} trades needed)."
        ]
        points = 0.0
    else:
        shortfall = (required - n) / required
        points = 8.0 * min(1.0, shortfall / 0.75)
        evidence = [
            f"A per-trade Sharpe of {sr:.3f} needs at least {required:.0f} trades to be "
            f"distinguishable from luck at 95% confidence, but the backtest has {n}.",
            f"Shortfall: {shortfall:.0%} of the required track record.",
        ]
    return scored(
        "Trades vs claimed Sharpe (minimum track record)",
        points,
        8.0,
        evidence,
        {"trades": n, "min_track_record": required, "per_trade_sharpe": sr},
    )


def _curve_smoothness(frame: pd.DataFrame) -> SubCheck:
    """Flag a curve that rises too steadily: too many positive months or too straight a line."""
    monthly = monthly_returns(frame["net_return"], frame["entry_date"])
    if len(monthly) < MIN_MONTHS_FOR_SHAPE:
        return unverifiable(
            "Equity curve shape",
            6.0,
            [f"Only {len(monthly)} months of trades: too few to judge whether the curve is suspiciously smooth."],
        )
    positive_share = float((monthly > 0.0).mean())
    equity = (1.0 + monthly).cumprod()
    r2 = float(r_squared_of_trend(equity.to_numpy()))
    shape_points = 3.0 * clamp((positive_share - 0.70) / 0.15)
    line_points = 3.0 * clamp((r2 - 0.85) / 0.10)
    points = shape_points + line_points
    per_year = periods_per_year(frame["entry_date"])
    annual = sharpe_ratio(frame["net_return"], per_year) if per_year else math.nan
    evidence = [
        f"{positive_share:.0%} of {len(monthly)} months are positive; "
        f"R^2 of log equity against a straight line is {r2:.3f}.",
        f"Annualized Sharpe (net): {annual:.2f}." if math.isfinite(annual) else "Annualized Sharpe: cannot verify (span under 90 days).",
    ]
    if shape_points > 0.0:
        evidence.append("More than 70% positive months is unusually steady for a market strategy.")
    if line_points > 0.0:
        evidence.append("An R^2 above 0.85 means the curve is almost a straight line from month to month.")
    if points == 0.0:
        evidence.append("The curve is noisy enough to look like a normal trading result.")
    return scored(
        "Equity curve shape",
        points,
        6.0,
        evidence,
        {"positive_month_share": positive_share, "log_equity_r2": r2},
    )


def _parameter_load(returns: np.ndarray, params: int | None) -> SubCheck:
    """Compare trades per parameter with the common minimum of 20."""
    n = int(returns.size)
    if params is None:
        return unverifiable(
            "Parameter count vs trades",
            3.0,
            ["No --params given: parameters per trade cannot be checked from a trade list."],
        )
    trades_per_param = n / params
    if trades_per_param >= MIN_TRADES_PER_PARAM:
        points = 0.0
        evidence = [
            f"{n} trades / {params} parameters = {trades_per_param:.1f} trades per parameter "
            f"(at or above the common minimum of {MIN_TRADES_PER_PARAM:.0f})."
        ]
    else:
        points = 3.0 * clamp((MIN_TRADES_PER_PARAM - trades_per_param) / 15.0)
        evidence = [
            f"Only {trades_per_param:.1f} trades per parameter ({n} trades, {params} parameters).",
            f"Fewer than {MIN_TRADES_PER_PARAM:.0f} trades per parameter is a common sign of overfitting.",
        ]
    return scored(
        "Parameter count vs trades",
        points,
        3.0,
        evidence,
        {"trades": n, "params": params, "trades_per_param": trades_per_param},
    )


def _group_sharpe(frame: pd.DataFrame, fallback_per_year: float | None) -> float:
    """Annualized Sharpe of a trade subset, using its own span when long enough."""
    per_year = periods_per_year(frame["entry_date"]) or fallback_per_year
    return sharpe_ratio(frame["net_return"], per_year) if per_year else math.nan


def _compare_samples(
    in_sample: pd.DataFrame,
    out_sample: pd.DataFrame,
    fallback_per_year: float | None,
    origin: str,
) -> SubCheck:
    """Compare in-sample and out-of-sample Sharpe ratios."""
    is_sr = _group_sharpe(in_sample, fallback_per_year)
    oos_sr = _group_sharpe(out_sample, fallback_per_year)
    if not (math.isfinite(is_sr) and math.isfinite(oos_sr)):
        return unverifiable(
            "Walk-forward split",
            3.0,
            [f"{origin}: Sharpe cannot be computed for both sides (zero variance or too few trades)."],
        )
    if is_sr <= 0.0:
        ratio = 0.0
        decay = 0.0
        points = 0.0
        verdict = "In-sample Sharpe is not positive, so there is no in-sample edge to decay."
    else:
        ratio = oos_sr / is_sr
        decay = 1.0 - ratio
        points = 3.0 * clamp((0.5 - ratio) / 0.5) if ratio < 0.5 else 0.0
        if ratio < 0.5:
            verdict = (
                f"Out-of-sample Sharpe keeps only {ratio:.0%} of the in-sample Sharpe. "
                "More than 50% decay is a warning."
            )
        else:
            verdict = "Out-of-sample Sharpe keeps at least half of the in-sample Sharpe."
    evidence = [
        f"{origin}: in-sample Sharpe {is_sr:.2f} ({len(in_sample)} trades) vs out-of-sample Sharpe "
        f"{oos_sr:.2f} ({len(out_sample)} trades).",
        verdict,
    ]
    return scored(
        "Walk-forward split",
        points,
        3.0,
        evidence,
        {"in_sample_sharpe": is_sr, "out_of_sample_sharpe": oos_sr, "decay": decay},
    )


def _walk_forward(frame: pd.DataFrame, options: AuditOptions) -> SubCheck:
    """Check for an out-of-sample split via a 'sample' column or --oos-start."""
    fallback = periods_per_year(frame["entry_date"])
    if "sample" in frame.columns and frame["sample"].notna().any():
        labels = frame["sample"].astype(str)
        in_mask = labels.isin(_IN_LABELS)
        out_mask = labels.isin(_OUT_LABELS)
        if in_mask.any() and not out_mask.any():
            return scored(
                "Walk-forward split",
                3.0,
                3.0,
                [
                    f"All {int(in_mask.sum())} labelled trades are in-sample and none are out-of-sample.",
                    "A rule that was only tested on the data it was fitted to has no out-of-sample evidence.",
                ],
            )
        if out_mask.any() and not in_mask.any():
            return scored(
                "Walk-forward split",
                0.0,
                3.0,
                [f"All {int(out_mask.sum())} labelled trades are out-of-sample."],
            )
        if not in_mask.any() and not out_mask.any():
            return unverifiable(
                "Walk-forward split",
                3.0,
                ["The 'sample' column has no recognised labels. Use 'in-sample' and 'out-of-sample'."],
            )
        if int(out_mask.sum()) < MIN_OOS_TRADES or int(in_mask.sum()) < MIN_OOS_TRADES:
            return unverifiable(
                "Walk-forward split",
                3.0,
                [
                    f"Too few trades on one side of the split (in-sample {int(in_mask.sum())}, "
                    f"out-of-sample {int(out_mask.sum())}; need {MIN_OOS_TRADES} each)."
                ],
            )
        return _compare_samples(frame[in_mask], frame[out_mask], fallback, "sample column")

    if options.oos_start is not None:
        start = options.oos_start
        label = options.oos_start_label or f"{start:%Y-%m-%d}"
        in_sample = frame[frame["entry_date"] < start]
        out_sample = frame[frame["entry_date"] >= start]
        if len(in_sample) < MIN_OOS_TRADES or len(out_sample) < MIN_OOS_TRADES:
            return unverifiable(
                "Walk-forward split",
                3.0,
                [
                    f"Date split at {label} leaves {len(in_sample)} trades before and "
                    f"{len(out_sample)} after; need {MIN_OOS_TRADES} on each side."
                ],
            )
        return _compare_samples(
            in_sample, out_sample, fallback, f"Date split at {label} (a proxy, not a confirmed walk-forward test)"
        )

    return unverifiable(
        "Walk-forward split",
        3.0,
        [
            "No 'sample' column and no --oos-start: whether the backtest is in-sample only cannot be verified.",
            "Add a 'sample' column with in-sample / out-of-sample labels, or pass --oos-start YYYY-MM-DD.",
        ],
    )
