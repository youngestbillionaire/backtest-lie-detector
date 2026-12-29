"""Check 2: survivorship bias.

A real universe contains losers, and delisted or dead symbols that stop trading.
"""

from __future__ import annotations

from ..models import Analysis, CheckResult, SubCheck, clamp, scored, unverifiable

KEY = "survivorship"
TITLE = "Survivorship bias"
WEIGHT = 15.0
MIN_SYMBOLS = 5
EARLY_STOP_SHARE = 0.05


def run(analysis: Analysis) -> CheckResult:
    """Run the survivorship sub-checks on per-symbol results."""
    frame = analysis.trades
    per_symbol = frame.groupby("symbol").agg(
        net_pnl=("net_pnl", "sum"),
        first_date=("entry_date", "min"),
        last_date=("entry_date", "max"),
        trades=("net_pnl", "size"),
    )
    subchecks: tuple[SubCheck, ...] = (
        _winner_share(per_symbol),
        _symbols_that_stop(per_symbol, frame),
        _universe_claim(per_symbol, analysis.options.universe_size),
    )
    return CheckResult(key=KEY, title=TITLE, weight=WEIGHT, subchecks=subchecks)


def _winner_share(per_symbol) -> SubCheck:
    """Flag a symbol list in which almost every symbol is profitable."""
    n_symbols = len(per_symbol)
    if n_symbols < MIN_SYMBOLS:
        return unverifiable(
            "Winner share across symbols",
            8.0,
            [f"Only {n_symbols} symbols: too few to judge whether losers are missing."],
        )
    winners = int((per_symbol["net_pnl"] > 0).sum())
    share = winners / n_symbols
    points = 8.0 * clamp((share - 0.75) / 0.20)
    evidence = [f"{winners} of {n_symbols} symbols are profitable ({share:.0%}) after costs."]
    if share >= 0.95:
        evidence.append(
            "Almost every symbol makes money. Losing or delisted names look removed from the sample."
        )
    elif share > 0.75:
        evidence.append(
            "More symbols win than a typical universe produces. Check whether dropped losers are missing."
        )
    else:
        evidence.append(
            "The loser share looks plausible. This does not prove the universe is complete."
        )
    return scored("Winner share across symbols", points, 8.0, evidence, {"profitable_share": share})


def _symbols_that_stop(per_symbol, frame) -> SubCheck:
    """Flag a sample in which no symbol stops trading before the end of the period."""
    n_symbols = len(per_symbol)
    first = frame["entry_date"].min()
    last = frame["entry_date"].max()
    span_days = int((last - first).days)
    if n_symbols < MIN_SYMBOLS or span_days < 180:
        return unverifiable(
            "Symbols that stop trading early",
            4.0,
            [f"Only {n_symbols} symbols over {span_days} days: too little history to judge delistings."],
        )
    cutoff = last - (last - first) * EARLY_STOP_SHARE
    early = per_symbol["last_date"] < cutoff
    share = float(early.mean())
    points = 4.0 * clamp((EARLY_STOP_SHARE - share) / EARLY_STOP_SHARE)
    evidence = [
        f"{int(early.sum())} of {n_symbols} symbols have no trade after {cutoff:%Y-%m-%d} "
        f"(the final {EARLY_STOP_SHARE:.0%} of the period)."
    ]
    if int(early.sum()) == 0:
        evidence.append(
            "No symbol stops trading early. Delisted or dead symbols may be missing from the data."
        )
    else:
        evidence.append("Some symbols stop trading early, so the sample is not only survivors.")
    return scored(
        "Symbols that stop trading early", points, 4.0, evidence, {"early_stop_share": share}
    )


def _universe_claim(per_symbol, claimed: int | None) -> SubCheck:
    """Compare the number of symbols present with the user-supplied universe size."""
    n_symbols = len(per_symbol)
    if claimed is None:
        return unverifiable(
            "Universe claim",
            3.0,
            [
                "No --universe-size given, so the symbols present cannot be compared with the claimed universe.",
            ],
        )
    coverage = n_symbols / claimed
    if coverage > 1.0:
        return scored(
            "Universe claim",
            3.0,
            3.0,
            [
                f"Data has {n_symbols} symbols but the claimed universe is {claimed}: the claim is inconsistent.",
            ],
        )
    points = 3.0 * clamp((0.70 - coverage) / 0.40)
    evidence = [
        f"Data has {n_symbols} distinct symbols; the claimed universe is {claimed} ({coverage:.0%} coverage)."
    ]
    if coverage < 0.70:
        evidence.append(
            "Much of the universe is missing from the trades. Missing symbols are often the losers."
        )
    else:
        evidence.append("Symbol coverage is reasonably close to the claimed universe.")
    return scored("Universe claim", points, 3.0, evidence, {"coverage": coverage})
