"""Tests for scoring, verdicts, and report rendering."""

from __future__ import annotations

import pytest

from helpers import build, rows_from_returns
from lie_detector.audit import run_audit, verdict_for
from lie_detector.models import CheckResult, scored, unverifiable
from lie_detector.report import render_markdown


def test_verdict_bands() -> None:
    assert verdict_for(0.0)[0] == "Low risk"
    assert verdict_for(19.9)[0] == "Low risk"
    assert verdict_for(20.0)[0] == "Caution"
    assert verdict_for(39.9)[0] == "Caution"
    assert verdict_for(40.0)[0] == "Likely misleading"
    assert verdict_for(64.9)[0] == "Likely misleading"
    assert verdict_for(65.0)[0] == "High risk"
    assert verdict_for(100.0)[0] == "High risk"


def test_scored_subcheck_status_thresholds() -> None:
    assert scored("x", 0.0, 10.0, []).status == "pass"
    assert scored("x", 5.9, 10.0, []).status == "warn"
    assert scored("x", 6.0, 10.0, []).status == "fail"
    assert scored("x", 99.0, 10.0, []).points == 10.0  # clamped


def test_unverifiable_subcheck_scores_zero() -> None:
    sub = unverifiable("x", 8.0, ["no data"])
    assert sub.status == "cannot_verify"
    assert sub.points == 0.0
    assert sub.max_points == 8.0


def test_check_score_is_capped_at_weight() -> None:
    check = CheckResult(
        key="k",
        title="T",
        weight=10.0,
        subchecks=(scored("a", 8.0, 8.0, []), scored("b", 7.0, 7.0, [])),
    )
    assert check.score == 10.0


def test_check_status_precedence() -> None:
    fail = scored("a", 8.0, 8.0, [])
    warn = scored("b", 2.0, 8.0, [])
    unknown = unverifiable("c", 3.0, [])
    passed = scored("d", 0.0, 3.0, [])
    assert CheckResult("k", "T", 20.0, (passed, unknown)).status == "cannot_verify"
    assert CheckResult("k", "T", 20.0, (warn, unknown)).status == "warn"
    assert CheckResult("k", "T", 20.0, (fail, warn, unknown)).status == "fail"
    assert CheckResult("k", "T", 20.0, (passed,)).status == "pass"


def test_lie_score_is_sum_of_check_scores() -> None:
    rows = rows_from_returns([0.01, -0.02, 0.015, -0.01] * 15, cost_bps=20.0)
    report = run_audit(build(rows))
    assert report.lie_score == pytest.approx(sum(check.score for check in report.checks))
    assert report.lie_score <= 100.0
    assert report.verdict == verdict_for(report.lie_score)[0]
    assert len(report.checks) == 6
    assert [check.key for check in report.checks] == [
        "lookahead",
        "survivorship",
        "overfitting",
        "costs",
        "statistics",
        "snooping",
    ]


def test_report_renders_all_sections() -> None:
    rows = rows_from_returns([0.01, -0.02, 0.015, -0.01] * 15, cost_bps=20.0)
    markdown = render_markdown(run_audit(build(rows)))
    for heading in (
        "# Backtest Lie Detector - Audit Report",
        "Lie Score",
        "## Could not verify",
        "## Inputs",
        "## Check summary",
        "## Findings",
        "## Limitations",
    ):
        assert heading in markdown
    for title in (
        "Lookahead bias",
        "Survivorship bias",
        "Overfitting",
        "Costs",
        "Statistics honesty",
        "Data snooping",
    ):
        assert title in markdown
    assert "CANNOT VERIFY" in markdown
    assert markdown.isascii()


def test_unverified_items_are_listed_in_report() -> None:
    rows = rows_from_returns([0.01, -0.02, 0.015, -0.01] * 15, cost_bps=20.0)
    for row in rows:
        del row["exit_date"]
    report = run_audit(build(rows))
    markdown = render_markdown(report)
    assert "Lookahead bias / Trade chronology" in markdown
    assert any(check.key == "lookahead" for check, _ in report.unverified)
