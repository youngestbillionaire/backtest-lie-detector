"""Check 5: statistics honesty.

Reports Sharpe with a confidence interval, drawdown, win rate vs payoff ratio,
profit concentration, and the t-statistic of the mean trade return.
"""

from __future__ import annotations

import math

import numpy as np

from ..metrics import (
    MIN_TRADES_FOR_STATS,
    Z_95_ONE_SIDED,
    compounded_return,
    max_drawdown,
    payoff_ratio,
    periods_per_year,
    profit_factor,
    sharpe_estimate,
    t_statistic,
    top_n_profit_share,
    two_sided_p_value,
    win_rate,
)
from ..models import Analysis, CheckResult, SubCheck, clamp, scored, unverifiable

KEY = "statistics"
TITLE = "Statistics honesty"
WEIGHT = 10.0
TOP_N = 5


def run(analysis: Analysis) -> CheckResult:
    """Run the statistics sub-checks and expose the honest numbers as evidence."""
    frame = analysis.trades
    returns = frame["net_return"].to_numpy(dtype=float)
    pnls = frame["net_pnl"].to_numpy(dtype=float)
    subchecks: tuple[SubCheck, ...] = (
        _headline_numbers(frame, returns),
        _profit_concentration(pnls),
        _significance(returns),
        _win_rate_vs_payoff(returns),
        _mean_return_t_stat(returns),
    )
    return CheckResult(key=KEY, title=TITLE, weight=WEIGHT, subchecks=subchecks)


def _headline_numbers(frame, returns: np.ndarray) -> SubCheck:
    """Compute and report the honest headline statistics. Not scored."""
    n = int(returns.size)
    per_year = periods_per_year(frame["entry_date"])
    estimate = sharpe_estimate(returns, per_year)
    drawdown = max_drawdown(returns)
    total = compounded_return(returns)
    pnl_total = float(frame["net_pnl"].sum())
    first = frame["entry_date"].min()
    last = frame["entry_date"].max()

    if math.isfinite(estimate.annualized):
        sharpe_text = (
            f"Annualized Sharpe (net): {estimate.annualized:.2f}, 95% CI "
            f"[{estimate.annualized_low:.2f}, {estimate.annualized_high:.2f}] "
            f"(analytic Lo/Mertens standard error)."
        )
    else:
        sharpe_text = (
            f"Per-trade Sharpe (net): {estimate.per_period:.3f}, 95% CI "
            f"[{estimate.per_period_low:.3f}, {estimate.per_period_high:.3f}]. "
            "Annualized value: cannot verify (span under 90 days)."
        )
    evidence = [
        f"Period {first:%Y-%m-%d} to {last:%Y-%m-%d}: {n} trades, {frame['symbol'].nunique()} symbols, "
        f"total net P&L {pnl_total:,.0f}, compounded net return {total:.1%}.",
        sharpe_text,
        f"Max drawdown (trade sequence, compounded): {drawdown:.1%}.",
        f"Mean trade return (net): {float(np.mean(returns)) * 10_000:.1f} bps, "
        f"median: {float(np.median(returns)) * 10_000:.1f} bps.",
    ]
    return scored("Headline numbers", 0.0, 0.0, evidence)


def _profit_concentration(pnls: np.ndarray) -> SubCheck:
    """Flag results where the top 5 trades carry most of the gross profit."""
    if pnls.size < MIN_TRADES_FOR_STATS:
        return unverifiable(
            "Return concentration",
            4.0,
            [f"Only {pnls.size} trades: profit concentration is not meaningful."],
        )
    share = top_n_profit_share(pnls, TOP_N)
    if share is None:
        return scored(
            "Return concentration",
            0.0,
            4.0,
            ["No profitable trades: there is no gross profit to concentrate."],
        )
    points = 4.0 * clamp((share - 0.35) / 0.45)
    evidence = [f"The top {TOP_N} trades are {share:.0%} of gross profit."]
    if share >= 0.80:
        evidence.append("80% or more of the profit comes from a few trades: the edge is not broad.")
    elif share > 0.35:
        evidence.append("Profit depends on a handful of trades more than a broad edge would suggest.")
    else:
        evidence.append("Profit is spread across many trades, not a few outliers.")
    return scored("Return concentration", points, 4.0, evidence, {"top_n_share": share})


def _significance(returns: np.ndarray) -> SubCheck:
    """Flag a positive Sharpe whose 95% confidence interval includes zero."""
    if returns.size < MIN_TRADES_FOR_STATS:
        return unverifiable(
            "Sharpe significance",
            2.0,
            [f"Only {returns.size} trades: Sharpe confidence interval is not meaningful."],
        )
    estimate = sharpe_estimate(returns, None)
    if not math.isfinite(estimate.per_period) or estimate.per_period <= 0.0:
        return scored(
            "Sharpe significance",
            0.0,
            2.0,
            ["Sharpe is not positive: there is no significance claim to support."],
        )
    includes_zero = estimate.per_period_low <= 0.0
    points = 2.0 if includes_zero else 0.0
    evidence = [
        f"Per-trade Sharpe {estimate.per_period:.3f}, 95% CI "
        f"[{estimate.per_period_low:.3f}, {estimate.per_period_high:.3f}]."
    ]
    if includes_zero:
        evidence.append(
            "The confidence interval includes zero: the result is not distinguishable from luck at 95% confidence."
        )
    else:
        evidence.append("The confidence interval excludes zero at 95% confidence.")
    return scored("Sharpe significance", points, 2.0, evidence, {"ci_low": estimate.per_period_low})


def _win_rate_vs_payoff(returns: np.ndarray) -> SubCheck:
    """Check that a high win rate is not hiding small wins and large losses."""
    if returns.size < MIN_TRADES_FOR_STATS:
        return unverifiable(
            "Win rate vs payoff ratio",
            2.0,
            [f"Only {returns.size} trades: win rate and payoff ratio are not meaningful."],
        )
    rate = win_rate(returns)
    payoff = payoff_ratio(returns)
    pf = profit_factor(returns)
    n_losses = int(np.sum(returns < 0.0))
    if payoff is None or pf is None:
        return scored(
            "Win rate vs payoff ratio",
            2.0,
            2.0,
            [
                f"{returns.size} trades with {n_losses} losing trades: payoff ratio and profit factor are undefined.",
                "A 100% win rate is not credible for a market-traded strategy. The win-rate claim cannot be checked.",
            ],
            {"win_rate": rate, "payoff_ratio": None, "profit_factor": None},
        )
    breakeven = 1.0 / (1.0 + payoff)
    evidence = [
        f"Win rate {rate:.0%}, payoff ratio {payoff:.2f} (average win / average loss), "
        f"profit factor {pf:.2f}, break-even win rate {breakeven:.0%}.",
        f"Returns needed for this payoff ratio: win rate above {breakeven:.0%} wins, below it loses.",
    ]
    if pf < 1.0 and rate >= 0.5:
        points = 2.0
        evidence.append("Win rate looks good, but profit factor is below 1: wins are smaller than losses.")
    elif rate >= 0.70 and payoff < 0.30:
        points = 2.0
        evidence.append("The high win rate comes from small wins. One large loss wipes out many wins.")
    else:
        points = 0.0
        evidence.append("Win rate and payoff ratio are consistent with the reported profit factor.")
    return scored(
        "Win rate vs payoff ratio",
        points,
        2.0,
        evidence,
        {"win_rate": rate, "payoff_ratio": payoff, "profit_factor": pf, "breakeven_win_rate": breakeven},
    )


def _mean_return_t_stat(returns: np.ndarray) -> SubCheck:
    """Flag a positive mean trade return that is not statistically significant."""
    n = int(returns.size)
    if n < MIN_TRADES_FOR_STATS:
        return unverifiable(
            "t-statistic of mean return",
            2.0,
            [f"Only {n} trades: the t-statistic is not meaningful."],
        )
    t_stat = t_statistic(returns)
    p_value = two_sided_p_value(t_stat)
    if not math.isfinite(t_stat):
        return unverifiable("t-statistic of mean return", 2.0, ["Return variance is zero: t-statistic undefined."])
    evidence = [
        f"t-statistic of the mean net return: {t_stat:.2f} (two-sided p-value {p_value:.3f}, normal approximation)."
    ]
    if t_stat > 0.0:
        points = 2.0 * clamp((Z_95_ONE_SIDED - t_stat) / Z_95_ONE_SIDED)
    else:
        points = 0.0
    if t_stat > 0.0 and t_stat < Z_95_ONE_SIDED:
        evidence.append("t is below 1.645: the mean return is not significant at 95% confidence.")
    elif t_stat <= 0.0:
        evidence.append("The mean return is not positive: there is no positive edge to be significant.")
    else:
        evidence.append("t is at or above 1.645: the mean return is significant at 95% confidence.")
    return scored(
        "t-statistic of mean return", points, 2.0, evidence, {"t_stat": t_stat, "p_value": p_value}
    )
