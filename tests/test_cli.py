"""End-to-end tests: samples, CLI, and verdicts."""

from __future__ import annotations

from pathlib import Path

import pytest

from lie_detector.audit import run_audit
from lie_detector.cli import main
from lie_detector.loader import build_analysis, read_benchmark_csv, read_trades_csv
from lie_detector.models import AuditOptions

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CLEAN_TRADES = EXAMPLES / "clean_trades.csv"
CLEAN_BENCH = EXAMPLES / "clean_benchmark.csv"
LYING_TRADES = EXAMPLES / "lying_trades.csv"
LYING_BENCH = EXAMPLES / "lying_benchmark.csv"


def _audit(trades: Path, benchmark: Path | None = None, **options: object):
    raw = read_trades_csv(trades)
    bench = read_benchmark_csv(benchmark) if benchmark is not None else None
    analysis = build_analysis(raw, benchmark=bench, options=AuditOptions(**options), source=trades.name)
    return run_audit(analysis)


def test_clean_sample_is_low_risk() -> None:
    report = _audit(CLEAN_TRADES, CLEAN_BENCH)
    assert report.lie_score < 20.0
    assert report.verdict == "Low risk"
    by_key = {check.key: check for check in report.checks}
    assert by_key["lookahead"].score == 0.0
    assert by_key["costs"].score == 0.0
    assert by_key["snooping"].score == 0.0
    assert by_key["lookahead"].status == "pass"
    assert by_key["costs"].status == "pass"


def test_lying_sample_is_high_risk_with_the_expected_lies() -> None:
    report = _audit(LYING_TRADES, LYING_BENCH)
    assert report.lie_score >= 65.0
    assert report.verdict == "High risk"
    by_key = {check.key: check for check in report.checks}
    assert by_key["lookahead"].status == "fail"
    assert by_key["survivorship"].status == "fail"
    assert by_key["costs"].status == "fail"
    assert by_key["overfitting"].status == "fail"
    assert by_key["snooping"].status == "fail"
    costs = {sub.name: sub for sub in by_key["costs"].subchecks}
    assert costs["Cost assumption"].points == 8.0
    assert costs["Sharpe before vs after realistic costs"].points == 12.0
    assert any(check.key == "overfitting" for check, _ in report.unverified)


def test_clean_sample_scores_lower_than_lying_sample() -> None:
    clean = _audit(CLEAN_TRADES, CLEAN_BENCH)
    lying = _audit(LYING_TRADES, LYING_BENCH)
    assert lying.lie_score - clean.lie_score >= 50.0


def test_optional_claims_remove_unverified_items() -> None:
    report = _audit(CLEAN_TRADES, CLEAN_BENCH, universe_size=45, params=4)
    names = {(check.key, sub.name) for check, sub in report.unverified}
    assert ("survivorship", "Universe claim") not in names
    assert ("overfitting", "Parameter count vs trades") not in names
    by_key = {check.key: check for check in report.checks}
    universe = {sub.name: sub for sub in by_key["survivorship"].subchecks}["Universe claim"]
    assert universe.status == "pass"


def test_cli_audit_writes_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "report.md"
    code = main(
        [
            "audit",
            str(CLEAN_TRADES),
            "--benchmark",
            str(CLEAN_BENCH),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "Backtest Lie Detector - Audit Report" in printed
    assert "Lie Score" in printed
    assert f"Report saved to {output}" in printed
    text = output.read_text(encoding="utf-8")
    assert text.startswith("# Backtest Lie Detector - Audit Report")
    assert "Low risk" in text


def test_cli_lying_report_is_high_risk(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "lying.md"
    code = main(["audit", str(LYING_TRADES), "--benchmark", str(LYING_BENCH), "-o", str(output)])
    assert code == 0
    capsys.readouterr()
    assert "High risk" in output.read_text(encoding="utf-8")


def test_cli_optional_flags_are_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "flagged.md"
    code = main(
        [
            "audit",
            str(CLEAN_TRADES),
            "--benchmark",
            str(CLEAN_BENCH),
            "--universe-size",
            "45",
            "--params",
            "4",
            "--oos-start",
            "2023-01-01",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    capsys.readouterr()
    text = output.read_text(encoding="utf-8")
    assert "| Universe claim | 45 |" in text
    assert "| Parameter count | 4 |" in text
    assert "| Walk-forward split | date split at 2023-01-01 |" in text
    assert "Survivorship bias / Universe claim" not in text
    assert "Overfitting / Walk-forward split" not in text


def test_cli_reports_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["audit", "does_not_exist.csv"])
    assert code == 2
    assert "error:" in capsys.readouterr().out


def test_cli_rejects_bad_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["audit", str(CLEAN_TRADES), "--universe-size", "0"]) == 2
    assert main(["audit", str(CLEAN_TRADES), "--params", "-3"]) == 2
    assert main(["audit", str(CLEAN_TRADES), "--oos-start", "not-a-date"]) == 2
    assert "error:" in capsys.readouterr().out


def test_cli_requires_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_cli_benchmark_without_trades_errors() -> None:
    assert main(["audit", str(LYING_TRADES), "--benchmark", "missing_bench.csv"]) == 2
