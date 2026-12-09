"""Contracts for version-bound depreciation gradient accumulation and clipping."""

from dataclasses import dataclass
from typing import Tuple


class StaleRuleVersionError(RuntimeError):
    """Raised when accumulating gradients tagged with a stale depreciation rule."""


@dataclass(frozen=True)
class GradientContribution:
    """Per-lot residual ranking gradient vector."""

    lot_id: str
    region_code: str
    shard_id: str
    rule_version: str
    lock_rev: int
    grad_vec: Tuple[float, float, float]

    @property
    def canonical_key(self) -> Tuple[str, str, str]:
        """Canonical ordering key matching regional shard reduction."""
        return (self.region_code, self.shard_id, self.lot_id)


@dataclass(frozen=True)
class AccumState:
    """Snapshot of pending and applied accumulator state bound to a rule revision."""

    rule_version: str
    lock_rev: int
    step_count: int
    pending_count: int
    params: Tuple[float, float, float]


@dataclass(frozen=True)
class StepUpdateResult:
    """Result of flushing accumulated ranking gradients with norm clipping and decay."""

    rule_version: str
    lock_rev: int
    step_index: int
    applied_lot_count: int
    raw_norm: float
    clipped_norm: float
    effective_lr: float
    clipped: bool
    raw_grad: Tuple[float, float, float]
    applied_grad: Tuple[float, float, float]
    updated_params: Tuple[float, float, float]
