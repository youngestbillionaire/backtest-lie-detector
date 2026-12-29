"""Check 4: transaction costs.

Zero or low cost assumptions, and the Sharpe before and after realistic costs
(10, 25, and 50 bps round trip).
"""

from __future__ import annotations

import math

import numpy as np

from ..metrics import MIN_TRADES_FOR_STATS, periods_per_year, sharpe_ratio
from ..models import Analysis, CheckResult, SubCheck, clamp, scored, unverifiable

KEY = "costs"
TITLE = "Costs"
WEIGHT = 20.0
REALISTIC_PER_SIDE_BPS = 10.0
SCENARIOS_BPS = (10.0, 25.0, 50.0)


def run(analysis: Analysis) -> CheckResult:
    """Run the cost-assumption and cost-drag sub-checks."""
    frame = analysis.trades
    subchecks: tuple[SubCheck, ...] = (
        _recorded_costs(frame),
        _cost_scenarios(frame),
    )
    return CheckResult(key=KEY, title=TITLE, weight=WEIGHT, subchecks=subchecks)


def _recorded_costs(frame) -> SubCheck:
    """Score the cost assumption: missing or near-zero costs earn points."""
    recorded_total = float(frame["cost_total"].abs().sum()) if "cost" in frame.columns else 0.0
    cost_ratio = frame["cost_ratio"].to_numpy(dtype=float)
    round_trip_bps = float(np.median(cost_ratio) * 10_000.0)
    per_side_bps = round_trip_bps / 2.0

    if recorded_total <= 0.0:
        return scored(
            "Cost assumption",
            8.0,
            8.0,
            [
                "No recorded costs: the trades file has no cost column, or every cost is zero.",
                "The audit treats the reported returns as gross (zero commission, zero slippage).",
                "Zero costs is the most common way a backtest lies. Add a 'cost' column "
                "(total commission + slippage in currency per trade) to make this verifiable.",
            ],
            {"median_round_trip_bps": 0.0, "median_per_side_bps": 0.0, "total_recorded_cost": 0.0},
        )

    total_cost = float(frame["cost_total"].sum())
    points = 8.0 * clamp((REALISTIC_PER_SIDE_BPS - per_side_bps) / REALISTIC_PER_SIDE_BPS)
    evidence = [
        f"Median recorded round-trip cost: {round_trip_bps:.1f} bps of entry notional "
        f"({per_side_bps:.1f} bps per side).",
        f"Total recorded costs: {total_cost:,.0f} across {len(frame)} trades.",
    ]
    if round_trip_bps <= 0.0:
        evidence.append("Recorded costs are zero for every trade.")
    elif per_side_bps < REALISTIC_PER_SIDE_BPS:
        evidence.append(
            f"Per-side cost is below the {REALISTIC_PER_SIDE_BPS:.0f} bps reference used here."
        )
    else:
        evidence.append(
            f"Per-side cost is at or above the {REALISTIC_PER_SIDE_BPS:.0f} bps reference used here."
        )
    return scored(
        "Cost assumption",
        points,
        8.0,
        evidence,
        {
            "median_round_trip_bps": round_trip_bps,
            "median_per_side_bps": per_side_bps,
            "total_recorded_cost": total_cost,
        },
    )


def _cost_scenarios(frame) -> SubCheck:
    """Compare reported Sharpe with Sharpe under 10, 25, and 50 bps round-trip costs."""
    n = len(frame)
    gross = frame["gross_return"].to_numpy(dtype=float)
    net = frame["net_return"].to_numpy(dtype=float)
    per_year = periods_per_year(frame["entry_date"])

    means = {"gross": float(np.mean(gross))}
    for bps in SCENARIOS_BPS:
        means[f"net_{bps:.0f}bps"] = float(np.mean(gross - bps / 10_000.0))

    if n < MIN_TRADES_FOR_STATS or per_year is None:
        return unverifiable(
            "Sharpe before vs after realistic costs",
            12.0,
            [
                f"Cannot annualize: {n} trades and the span is under 90 days (or too few trades).",
                "Mean return per trade: gross {:.2f} bps, net at 25 bps {:.2f} bps.".format(
                    means["gross"] * 10_000.0, means["net_25bps"] * 10_000.0
                ),
            ],
        )

    gross_sr = sharpe_ratio(gross, per_year)
    reported_sr = sharpe_ratio(net, per_year)
    scenario_sr = {bps: sharpe_ratio(gross - bps / 10_000.0, per_year) for bps in SCENARIOS_BPS}
    sr_10, sr_25, sr_50 = (scenario_sr[bps] for bps in SCENARIOS_BPS)

    evidence = [
        f"Sharpe (annualized): gross {gross_sr:.2f}, reported net {reported_sr:.2f}, "
        f"+10 bps {sr_10:.2f}, +25 bps {sr_25:.2f}, +50 bps {sr_50:.2f} round trip.",
        "Mean return per trade: gross {:.1f} bps, reported net {:.1f} bps, at 25 bps {:.1f} bps.".format(
            means["gross"] * 10_000.0, float(np.mean(net)) * 10_000.0, means["net_25bps"] * 10_000.0
        ),
        f"Turnover proxy: {per_year:.1f} trades per year.",
    ]
    mean_net = float(np.mean(net))
    if mean_net > 0.0:
        evidence.append(
            f"Break-even extra cost: {mean_net * 10_000.0:.1f} bps per trade turns the mean trade return to zero."
        )

    if reported_sr <= 0.0:
        points = 0.0
        evidence.append("Reported net Sharpe is not positive, so cost drag cannot inflate it.")
    elif sr_25 <= 0.0:
        points = 12.0
        evidence.append(
            f"At 25 bps round trip the Sharpe falls from {reported_sr:.2f} to {sr_25:.2f}: the edge does not survive normal costs."
        )
    else:
        drag = 1.0 - sr_25 / reported_sr
        points = 12.0 * clamp((drag - 0.10) / 0.40)
        evidence.append(
            f"At 25 bps round trip, {drag:.0%} of the reported Sharpe is gone. "
            "Above 10% is a warning; 50% or more is a fail."
        )
        if drag <= 0.10:
            evidence.append("The edge survives realistic costs with little damage.")

    return scored(
        "Sharpe before vs after realistic costs",
        points,
        12.0,
        evidence,
        {
            "gross_sharpe": gross_sr,
            "reported_sharpe": reported_sr,
            "sharpe_10bps": sr_10,
            "sharpe_25bps": sr_25,
            "sharpe_50bps": sr_50,
            "trades_per_year": per_year,
        },
    )
