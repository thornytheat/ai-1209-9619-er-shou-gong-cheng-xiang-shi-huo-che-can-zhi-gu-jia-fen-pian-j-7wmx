"""Residual-value ranking gradient accumulator, norm clipping, and version isolation."""

from .contracts import (
    AccumState,
    GradientContribution,
    StaleRuleVersionError,
    StepUpdateResult,
)
from .service import DepreciationAccumulator

__all__ = [
    "AccumState",
    "DepreciationAccumulator",
    "GradientContribution",
    "StaleRuleVersionError",
    "StepUpdateResult",
]
