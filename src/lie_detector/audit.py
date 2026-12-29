"""Run all checks and combine them into one Lie Score from 0 to 100."""

from __future__ import annotations

from .checks import ALL_CHECKS
from .models import Analysis, AuditReport

__version__ = "0.1.0"

# Upper bound (exclusive) of each Lie Score band, its name, and what it means.
VERDICT_BANDS: tuple[tuple[float, str, str], ...] = (
    (20.0, "Low risk", "No strong sign of the listed lies in the data given."),
    (40.0, "Caution", "Several weak spots. Treat the reported results with care."),
    (65.0, "Likely misleading", "Multiple checks fail. The headline result is probably overstated."),
    (100.01, "High risk", "The backtest shows several classic lies. Do not rely on the reported result."),
)


def verdict_for(score: float) -> tuple[str, str]:
    """Return the verdict name and one-line explanation for a Lie Score."""
    for upper, name, meaning in VERDICT_BANDS:
        if score < upper:
            return name, meaning
    return VERDICT_BANDS[-1][1], VERDICT_BANDS[-1][2]


def _build_summary(analysis: Analysis) -> dict[str, str]:
    """Build the input summary table shown at the top of the report."""
    frame = analysis.trades
    has_exit = bool(frame["exit_date"].notna().any())
    has_costs = bool("cost" in frame.columns and float(frame["cost_total"].abs().sum()) > 0.0)
    benchmark = analysis.benchmark
    if benchmark is not None and len(benchmark):
        bench_text = (
            f"{analysis.benchmark_source or 'benchmark'}: {len(benchmark)} rows, "
            f"{benchmark.index.min():%Y-%m-%d} to {benchmark.index.max():%Y-%m-%d}"
        )
    else:
        bench_text = "not provided (start date vs market bottom cannot be verified)"
    if analysis.options.oos_start is not None:
        split_label = analysis.options.oos_start_label or f"{analysis.options.oos_start:%Y-%m-%d}"
        oos_text = f"date split at {split_label}"
    elif "sample" in frame.columns and frame["sample"].notna().any():
        counts = frame["sample"].value_counts()
        oos_text = "sample column: " + ", ".join(f"{k} {v}" for k, v in counts.items())
    else:
        oos_text = "not given (in-sample only cannot be verified)"
    return {
        "Trades file": analysis.source or "(in-memory data)",
        "Trades / symbols": f"{len(frame):,} / {frame['symbol'].nunique()}",
        "Period (entry dates)": f"{frame['entry_date'].min():%Y-%m-%d} to {frame['entry_date'].max():%Y-%m-%d}",
        "exit_date column": "yes" if has_exit else "no (trade chronology cannot be checked)",
        "Cost data": "yes" if has_costs else "no (returns are treated as gross)",
        "Benchmark": bench_text,
        "Universe claim": str(analysis.options.universe_size) if analysis.options.universe_size else "not given",
        "Parameter count": str(analysis.options.params) if analysis.options.params else "not given",
        "Walk-forward split": oos_text,
    }


def run_audit(analysis: Analysis) -> AuditReport:
    """Run every check on a prepared analysis and return the full report."""
    checks = tuple(check(analysis) for check in ALL_CHECKS)
    total = round(min(100.0, sum(c.score for c in checks)), 1)
    verdict, meaning = verdict_for(total)

    failed = sum(1 for c in checks if c.status == "fail")
    warned = sum(1 for c in checks if c.status == "warn")
    unverified = [(c, s) for c in checks for s in c.unverified]
    detail = f"{meaning} {failed} check(s) fail, {warned} warn, {len(unverified)} item(s) could not be verified."
    return AuditReport(
        version=__version__,
        lie_score=total,
        verdict=verdict,
        verdict_detail=detail,
        summary=_build_summary(analysis),
        checks=checks,
        notes=tuple(analysis.notes),
    )
