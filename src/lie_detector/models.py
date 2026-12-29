"""Data models shared by the loader, the checks, and the report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

PASS = "pass"
WARN = "warn"
FAIL = "fail"
CANNOT_VERIFY = "cannot_verify"

STATUS_LABEL: dict[str, str] = {
    PASS: "PASS",
    WARN: "WARN",
    FAIL: "FAIL",
    CANNOT_VERIFY: "CANNOT VERIFY",
}

# Severity order used to merge sub-check statuses into one check status.
_SEVERITY = (FAIL, WARN, CANNOT_VERIFY, PASS)


@dataclass(frozen=True)
class SubCheck:
    """One small, independently scored test inside a check."""

    name: str
    status: str
    points: float
    max_points: float
    evidence: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Limit ``value`` to the range [low, high]."""
    return max(low, min(high, value))


def scored(
    name: str,
    points: float,
    max_points: float,
    evidence: list[str] | tuple[str, ...],
    metrics: dict[str, Any] | None = None,
) -> SubCheck:
    """Build a scored sub-check.

    Points are clamped to [0, max_points]. Status is PASS at 0 points, WARN below
    60% of the maximum, and FAIL at 60% or more.
    """
    pts = clamp(float(points), 0.0, float(max_points))
    if pts <= 1e-9:
        status = PASS
    elif pts < 0.6 * max_points:
        status = WARN
    else:
        status = FAIL
    return SubCheck(
        name=name,
        status=status,
        points=pts,
        max_points=float(max_points),
        evidence=tuple(evidence),
        metrics=dict(metrics or {}),
    )


def unverifiable(
    name: str,
    max_points: float,
    evidence: list[str] | tuple[str, ...],
    metrics: dict[str, Any] | None = None,
) -> SubCheck:
    """Build a sub-check that cannot run on the given data. It scores 0 points."""
    return SubCheck(
        name=name,
        status=CANNOT_VERIFY,
        points=0.0,
        max_points=float(max_points),
        evidence=tuple(evidence),
        metrics=dict(metrics or {}),
    )


@dataclass(frozen=True)
class CheckResult:
    """Result of one of the six checks."""

    key: str
    title: str
    weight: float
    subchecks: tuple[SubCheck, ...]

    @property
    def score(self) -> float:
        """Points earned by the check, capped at its weight."""
        return round(min(self.weight, sum(s.points for s in self.subchecks)), 1)

    @property
    def status(self) -> str:
        """Worst sub-check status, with FAIL > WARN > CANNOT VERIFY > PASS."""
        present = {s.status for s in self.subchecks}
        for status in _SEVERITY:
            if status in present:
                return status
        return PASS

    @property
    def unverified(self) -> tuple[SubCheck, ...]:
        """Sub-checks that could not run on the given data."""
        return tuple(s for s in self.subchecks if s.status == CANNOT_VERIFY)


@dataclass(frozen=True)
class AuditOptions:
    """Optional facts the user can supply about the backtest under audit."""

    universe_size: int | None = None
    params: int | None = None
    oos_start: pd.Timestamp | None = None
    oos_start_label: str | None = None


@dataclass
class Analysis:
    """Validated, enriched inputs shared by every check."""

    trades: pd.DataFrame
    benchmark: pd.Series | None
    options: AuditOptions
    source: str = ""
    benchmark_source: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AuditReport:
    """Final audit output: score, verdict, checks, and supporting notes."""

    version: str
    lie_score: float
    verdict: str
    verdict_detail: str
    summary: dict[str, str]
    checks: tuple[CheckResult, ...]
    notes: tuple[str, ...]

    @property
    def unverified(self) -> tuple[tuple[CheckResult, SubCheck], ...]:
        """All (check, sub-check) pairs that could not be verified."""
        return tuple((c, s) for c in self.checks for s in c.unverified)
