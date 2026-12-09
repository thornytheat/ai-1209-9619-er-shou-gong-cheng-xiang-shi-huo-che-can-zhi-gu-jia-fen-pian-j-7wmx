"""Public contracts and domain exceptions for the SQLite WAL auction ledger."""

from dataclasses import dataclass
from typing import Tuple


class OptimisticLockError(RuntimeError):
    """Raised when a mutation carries a stale lock revision."""


class RuleNotFoundError(KeyError):
    """Raised when referencing an unregistered depreciation rule version."""


class InvalidRuleError(ValueError):
    """Raised when depreciation rule parameters violate numerical bounds."""


@dataclass(frozen=True)
class DepreciationRule:
    """Versioned depreciation parameter set governing box-van salvage scoring."""

    version_id: str
    base_salvage_ratio: float
    mileage_decay_rate: float
    axle_age_penalty: float
    skew_threshold: float
    clip_norm: float
    lr_step: float
    lr_decay: float

    def validate(self) -> None:
        """Verify parameter ranges before persisting or scoring."""
        if not self.version_id or not self.version_id.strip():
            raise InvalidRuleError("version_id must be non-empty")
        if not (0.0 < self.base_salvage_ratio <= 1.0):
            raise InvalidRuleError("base_salvage_ratio must be in (0, 1]")
        if self.mileage_decay_rate < 0.0 or self.axle_age_penalty < 0.0:
            raise InvalidRuleError("decay and penalty coefficients must be non-negative")
        if self.skew_threshold <= 0.0 or self.clip_norm <= 0.0:
            raise InvalidRuleError("skew_threshold and clip_norm must be positive")
        if self.lr_step <= 0.0 or self.lr_decay < 0.0:
            raise InvalidRuleError("lr_step must be positive and lr_decay non-negative")


@dataclass(frozen=True)
class LedgerEntry:
    """Deterministic fixed-point lot evaluation record stored in SQLite WAL."""

    lot_id: str
    region_code: str
    score_fp: int
    weight_fp: int
    payload_hash: str


@dataclass(frozen=True)
class LedgerWriteResult:
    """Receipt returned after an idempotent optimistic-locked ledger write."""

    idempotency_key: str
    shard_id: str
    rule_version: str
    lock_rev: int
    inserted_count: int
    idempotent_replay: bool


@dataclass(frozen=True)
class RetractReceipt:
    """Receipt returned when a late or invalid shard is retracted."""

    shard_id: str
    lock_rev: int
    retracted_count: int
    retracted_lot_ids: Tuple[str, ...]
    retracted_score_fp: int
    retracted_weight_fp: int


@dataclass(frozen=True)
class RollbackReceipt:
    """Receipt returned when active depreciation rules are rolled back."""

    previous_version: str
    active_version: str
    lock_rev: int
    stale_checkpoints_marked: int


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted gradient accumulation checkpoint tagged by rule version and lock rev."""

    checkpoint_id: str
    rule_version: str
    lock_rev: int
    step_count: int
    total_weight_fp: int
    grad_vector: Tuple[float, ...]
    status: str


@dataclass(frozen=True)
class LedgerSummary:
    """Aggregated view of currently active APPLIED entries in the ledger."""

    active_version: str
    lock_rev: int
    applied_count: int
    retracted_count: int
    total_score_fp: int
    total_weight_fp: int
