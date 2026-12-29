"""Check 1: lookahead bias.

A trade cannot use information that did not exist when the order was filled.
"""

from __future__ import annotations

from ..models import Analysis, CheckResult, SubCheck, scored, unverifiable

KEY = "lookahead"
TITLE = "Lookahead bias"
WEIGHT = 25.0


def run(analysis: Analysis) -> CheckResult:
    """Run the three lookahead sub-checks on the trade list."""
    frame = analysis.trades
    subchecks: tuple[SubCheck, ...] = (
        _signal_after_entry(frame),
        _same_day_signal(frame),
        _chronology(frame),
    )
    return CheckResult(key=KEY, title=TITLE, weight=WEIGHT, subchecks=subchecks)


def _signal_after_entry(frame) -> SubCheck:
    """Flag trades whose signal date is later than the entry date."""
    late = frame["signal_date"] > frame["entry_date"]
    fraction = float(late.mean())
    points = 17.0 * min(1.0, fraction / 0.05) if fraction > 0 else 0.0
    evidence = [
        f"{int(late.sum())} of {len(frame)} trades ({fraction:.1%}) have signal_date after the entry date."
    ]
    if late.any():
        row = frame[late].sort_values("entry_date").iloc[0]
        evidence.append(
            f"Example: {row['symbol']} signalled on {row.signal_date:%Y-%m-%d} but entered on "
            f"{row.entry_date:%Y-%m-%d}. The trade acts on a signal that did not exist yet."
        )
    else:
        evidence.append("Every signal_date is on or before its entry date.")
    return scored(
        "Signal date after entry date",
        points,
        17.0,
        evidence,
        {"late_trades": int(late.sum()), "late_fraction": fraction},
    )


def _same_day_signal(frame) -> SubCheck:
    """Flag trades where the signal and the fill are dated the same day."""
    same = frame["signal_date"] == frame["entry_date"]
    fraction = float(same.mean())
    points = 5.0 * min(1.0, fraction / 0.25) if fraction > 0 else 0.0
    if fraction > 0:
        evidence = [
            f"{int(same.sum())} of {len(frame)} trades ({fraction:.1%}) use the entry day as the signal date.",
            "If the signal is computed from that day's close, the fill price cannot be that same close.",
        ]
    else:
        evidence = ["Every signal is dated strictly before its entry date."]
    return scored(
        "Same-day signal and fill",
        points,
        5.0,
        evidence,
        {"same_day_trades": int(same.sum()), "same_day_fraction": fraction},
    )


def _chronology(frame) -> SubCheck:
    """Flag impossible trade timelines when an exit_date column is present."""
    exit_dates = frame["exit_date"]
    if exit_dates.isna().all():
        return unverifiable(
            "Trade chronology",
            3.0,
            [
                "No exit_date column: exit-before-entry and exit-before-signal cannot be checked.",
                "Add an exit_date column to enable this sub-check.",
            ],
        )
    dated = frame[exit_dates.notna()]
    bad_exit = dated["exit_date"] < dated["entry_date"]
    bad_signal = dated["exit_date"] < dated["signal_date"]
    bad = bad_exit | bad_signal
    fraction = float(bad.mean())
    points = 3.0 * min(1.0, fraction / 0.02) if fraction > 0 else 0.0
    if bad.any():
        row = dated[bad].iloc[0]
        evidence = [
            f"{int(bad.sum())} of {len(dated)} dated trades ({fraction:.1%}) close before entry or before the signal.",
            f"Example: {row['symbol']} entered {row.entry_date:%Y-%m-%d}, signalled "
            f"{row.signal_date:%Y-%m-%d}, exited {row.exit_date:%Y-%m-%d}.",
        ]
    else:
        evidence = [f"All {len(dated)} dated trades close on or after both entry and signal dates."]
    return scored("Trade chronology", points, 3.0, evidence, {"impossible_timelines": int(bad.sum())})
