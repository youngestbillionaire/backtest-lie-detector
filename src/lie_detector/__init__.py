"""Backtest Lie Detector: audit a trading backtest for the ways it can lie."""

from .audit import __version__, run_audit
from .models import Analysis, AuditOptions, AuditReport, CheckResult, SubCheck

__all__ = [
    "__version__",
    "Analysis",
    "AuditOptions",
    "AuditReport",
    "CheckResult",
    "SubCheck",
    "run_audit",
]
