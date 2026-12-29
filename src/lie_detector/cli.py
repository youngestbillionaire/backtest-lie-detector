"""Command line interface: ``lie-detector audit trades.csv --benchmark bench.csv``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .audit import __version__, run_audit
from .loader import DataError, build_analysis, read_benchmark_csv, read_trades_csv
from .models import AuditOptions
from .report import render_markdown


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``lie-detector`` command."""
    parser = argparse.ArgumentParser(
        prog="lie-detector",
        description="Audit a trading backtest for lookahead bias, survivorship bias, overfitting, cost assumptions, and statistics dishonesty.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="Audit a trades CSV and print a Markdown report.")
    audit.add_argument("trades", help="Path to the trades CSV.")
    audit.add_argument(
        "--benchmark",
        metavar="PATH",
        help="Optional benchmark CSV with a 'date' column and a 'return' (or 'close') column.",
    )
    audit.add_argument(
        "--output",
        "-o",
        metavar="PATH",
        help="Also write the Markdown report to this file.",
    )
    audit.add_argument(
        "--universe-size",
        type=int,
        default=None,
        metavar="N",
        help="Number of symbols the backtest claims to cover.",
    )
    audit.add_argument(
        "--params",
        type=int,
        default=None,
        metavar="N",
        help="Number of strategy parameters that were fitted.",
    )
    audit.add_argument(
        "--oos-start",
        default=None,
        metavar="YYYY-MM-DD",
        help="Date that starts the out-of-sample period (a proxy for a walk-forward split).",
    )
    return parser


def _positive_int(value: int | None, name: str) -> int | None:
    """Reject zero or negative counts supplied on the command line."""
    if value is not None and value < 1:
        raise DataError(f"{name} must be a positive integer.")
    return value


def run_command(args: argparse.Namespace) -> int:
    """Execute the ``audit`` command and return the process exit code."""
    oos_start = None
    if args.oos_start is not None:
        try:
            oos_start = pd.Timestamp(args.oos_start)
        except (ValueError, TypeError) as exc:
            raise DataError(f"Invalid --oos-start date: {args.oos_start!r}. Use YYYY-MM-DD.") from exc
        if pd.isna(oos_start):
            raise DataError(f"Invalid --oos-start date: {args.oos_start!r}. Use YYYY-MM-DD.")

    options = AuditOptions(
        universe_size=_positive_int(args.universe_size, "--universe-size"),
        params=_positive_int(args.params, "--params"),
        oos_start=oos_start,
        oos_start_label=args.oos_start,
    )

    raw = read_trades_csv(args.trades)
    benchmark = read_benchmark_csv(args.benchmark) if args.benchmark else None
    analysis = build_analysis(
        raw,
        benchmark=benchmark,
        options=options,
        source=Path(args.trades).name,
        benchmark_source=Path(args.benchmark).name if args.benchmark else "",
    )
    report = run_audit(analysis)
    markdown = render_markdown(report)
    print(markdown)

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8", newline="\n")
        print(f"Report saved to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success and 2 on bad input."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            return run_command(args)
    except DataError as exc:
        print(f"error: {exc}")
        return 2
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
