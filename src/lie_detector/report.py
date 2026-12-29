"""Render an AuditReport as Markdown (ASCII only, so it prints on any console)."""

from __future__ import annotations

from .models import STATUS_LABEL, AuditReport, CheckResult, SubCheck

LIMITATIONS: tuple[str, ...] = (
    "The audit only sees the trades file and the optional benchmark file. "
    "It has no price history, no strategy code, and no record of what the author claimed.",
    "A low Lie Score does not prove that a backtest is honest. It means these checks "
    "found no strong sign of the listed problems in the data given.",
    "Trades are treated as long-only. Short trades and multi-leg trades are not understood.",
    "Annualized numbers use trades per calendar year as the period count. "
    "They are not computed from a daily mark-to-market equity curve, which the input does not contain.",
    "Sharpe confidence intervals use the analytic Lo (2002) / Mertens (2002) standard error, "
    "not a bootstrap.",
    "Checks that need data the file does not contain are marked CANNOT VERIFY. They score 0 points "
    "and do not count as a pass.",
)


def _points(points: float, max_points: float) -> str:
    if max_points <= 0:
        return "not scored"
    return f"{points:.1f} / {max_points:.0f}"


def _status(status: str) -> str:
    return STATUS_LABEL.get(status, status.upper())


def _render_subcheck(sub: SubCheck) -> list[str]:
    lines = [f"**{sub.name}** - {_status(sub.status)} ({_points(sub.points, sub.max_points)})", ""]
    lines.extend(f"- {item}" for item in sub.evidence)
    lines.append("")
    return lines


def _render_check(index: int, check: CheckResult) -> list[str]:
    lines = [
        f"### {index}. {check.title} - {_status(check.status)} ({check.score:.1f} / {check.weight:.0f})",
        "",
    ]
    for sub in check.subchecks:
        lines.extend(_render_subcheck(sub))
    return lines


def render_markdown(report: AuditReport) -> str:
    """Render the full audit report as a Markdown string."""
    lines: list[str] = []
    add = lines.append

    add("# Backtest Lie Detector - Audit Report")
    add("")
    add(f"**Lie Score: {report.lie_score:.1f} / 100 - {report.verdict}**")
    add("")
    add(report.verdict_detail)
    add("")

    if report.unverified:
        add("## Could not verify")
        add("")
        add("These items could not run on the given data and score 0 points. They are not passes.")
        add("")
        for check, sub in report.unverified:
            add(f"- {check.title} / {sub.name}")
        add("")

    add("## Inputs")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    for label, value in report.summary.items():
        add(f"| {label} | {value} |")
    add("")

    add("## Check summary")
    add("")
    add("| # | Check | Status | Points |")
    add("|---|---|---|---|")
    for index, check in enumerate(report.checks, start=1):
        add(f"| {index} | {check.title} | {_status(check.status)} | {_points(check.score, check.weight)} |")
    add(f"| | **Total** | **{report.verdict.upper()}** | **{report.lie_score:.1f} / 100** |")
    add("")
    add(
        "The Lie Score is the sum of check points. It is not a probability. "
        "Each sub-check scores 0 when it finds no sign, and full points when it strongly fails. "
        "CANNOT VERIFY items score 0 and are listed above."
    )
    add("")

    add("## Findings")
    add("")
    for index, check in enumerate(report.checks, start=1):
        lines.extend(_render_check(index, check))

    if report.notes:
        add("## Data notes")
        add("")
        lines.extend(f"- {note}" for note in report.notes)
        add("")

    add("## Limitations")
    add("")
    lines.extend(f"- {item}" for item in LIMITATIONS)
    add("")
    add(f"_Backtest Lie Detector {report.version}. Audit tool, not investment advice._")
    add("")
    return "\n".join(lines)
