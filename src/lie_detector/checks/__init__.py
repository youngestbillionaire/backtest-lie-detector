"""The six audit checks. Each module exposes ``run(analysis) -> CheckResult``."""

from . import costs, lookahead, overfitting, snooping, statistics, survivorship

ALL_CHECKS = (
    lookahead.run,
    survivorship.run,
    overfitting.run,
    costs.run,
    statistics.run,
    snooping.run,
)

__all__ = ["ALL_CHECKS", "costs", "lookahead", "overfitting", "snooping", "statistics", "survivorship"]
