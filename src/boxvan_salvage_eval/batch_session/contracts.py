"""Contracts for durable split-batch valuation sessions and admission adjudication."""

from dataclasses import dataclass, field
from typing import Any, Dict, Sequence, Tuple


# Admission statuses for individual lots inside a valuation session.
ADMITTED = "ADMITTED"          # Quote may enter the ledger (stable residual price)
HELD = "HELD"                  # Coverage policy not satisfied yet; kept out of ledger
MASKED = "MASKED"              # Unsold pad / missing or invalid feature: zero contribution
QUARANTINED = "QUARANTINED"    # Future auction timestamp isolated at intake
REJECTED = "REJECTED"          # Hard-invalid record rejected by policy


class BatchSessionError(RuntimeError):
    """Base class for split-batch session failures."""


class SessionNotFoundError(BatchSessionError, KeyError):
    """Raised when referencing an unknown valuation session."""


class SessionNotCompleteError(BatchSessionError):
    """Raised when authoritative finalization is attempted before coverage is complete."""

    def __init__(self, session_id: str, missing_regions: Sequence[str]) -> None:
        self.session_id = session_id
        self.missing_regions = tuple(missing_regions)
        super().__init__(
            f"Session {session_id} coverage incomplete; missing regions: "
            f"{', '.join(self.missing_regions) or '?'}"
        )


class SessionStateError(BatchSessionError):
    """Raised when a session operation conflicts with its persisted state."""


@dataclass(frozen=True)
class AdmissionPolicy:
    """System adjudication policy deciding which quotes may enter the ledger.

    ``expected_regions`` is the auction coverage manifest (片区清单). When empty the
    coverage gate is disabled and every valid lot is adjudicated immediately.

    ``min_region_coverage`` is the fraction of expected regions that must have delivered
    at least one accepted lot before coverage is considered ready (``1.0`` = all regions).

    ``ledger_before_coverage`` controls whether valid lots arriving while coverage is
    incomplete are booked as stable price quotes immediately (their global ranking stays
    provisional until 齐批) or held until the coverage threshold is reached.
    """

    expected_regions: Tuple[str, ...] = ()
    min_region_coverage: float = 1.0
    ledger_before_coverage: bool = True

    def validate(self) -> None:
        if not (0.0 < float(self.min_region_coverage) <= 1.0):
            raise ValueError("min_region_coverage must be in (0, 1]")
        cleaned: list[str] = []
        for region in self.expected_regions:
            text = str(region).strip()
            if text and text not in cleaned:
                cleaned.append(text)
        object.__setattr__(self, "expected_regions", tuple(cleaned))


@dataclass(frozen=True)
class CoverageSnapshot:
    """Cumulative regional coverage of a session across all arrivals so far."""

    expected_regions: Tuple[str, ...]
    arrived_regions: Tuple[str, ...]
    missing_regions: Tuple[str, ...]
    coverage_ratio: float
    complete: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expected_regions": list(self.expected_regions),
            "arrived_regions": list(self.arrived_regions),
            "missing_regions": list(self.missing_regions),
            "coverage_ratio": round(float(self.coverage_ratio), 9),
            "complete": bool(self.complete),
        }


@dataclass(frozen=True)
class AdmissionDecision:
    """Per-lot adjudication result returned by the system."""

    lot_id: str
    region_code: str
    shard_id: str
    mask: int
    admission_status: str
    reason: str
    rule_version: str
    lock_rev: int
    score_fp: int = 0
    provisional_weight_fp: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "region_code": self.region_code,
            "shard_id": self.shard_id,
            "mask": self.mask,
            "admission_status": self.admission_status,
            "reason": self.reason,
            "rule_version": self.rule_version,
            "lock_rev": self.lock_rev,
            "score_fp": self.score_fp,
            "provisional_weight_fp": self.provisional_weight_fp,
        }


@dataclass(frozen=True)
class BatchSubmissionReceipt:
    """Receipt for one idempotent batch arrival into a session."""

    session_id: str
    batch_id: str
    idempotency_key: str
    shard_tag: str
    replay: bool
    arrival_seq: int
    pinned_rule_version: str
    pinned_lock_rev: int
    received_count: int
    stored_count: int
    duplicate_count: int
    admitted_count: int
    held_count: int
    masked_count: int
    quarantined_count: int
    coverage: CoverageSnapshot
    decisions: Tuple[AdmissionDecision, ...] = field(default_factory=tuple)
    provisional_digest_sha256: str = ""
    ledger_inserted_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "batch_id": self.batch_id,
            "idempotency_key": self.idempotency_key,
            "shard_tag": self.shard_tag,
            "replay": self.replay,
            "arrival_seq": self.arrival_seq,
            "pinned_rule_version": self.pinned_rule_version,
            "pinned_lock_rev": self.pinned_lock_rev,
            "received_count": self.received_count,
            "stored_count": self.stored_count,
            "duplicate_count": self.duplicate_count,
            "admitted_count": self.admitted_count,
            "held_count": self.held_count,
            "masked_count": self.masked_count,
            "quarantined_count": self.quarantined_count,
            "coverage": self.coverage.to_dict(),
            "decisions": [d.to_dict() for d in self.decisions],
            "provisional_digest_sha256": self.provisional_digest_sha256,
            "ledger_inserted_count": self.ledger_inserted_count,
        }


@dataclass(frozen=True)
class SessionFinalizationReport:
    """Authoritative 齐批 result: global fold, ranking, ledger reconciliation, and step."""

    session_id: str
    status: str
    replayed: bool
    rule_version: str
    lock_rev: int
    digest_sha256: str
    active_count: int
    masked_count: int
    stored_lot_count: int
    coverage: CoverageSnapshot
    total_salvage_fp: int
    total_salvage_cny: float
    ranked_lots: Tuple[Dict[str, Any], ...]
    step_update: Dict[str, Any]
    skew_assessment: Dict[str, Any]
    attenuated_total_salvage_cny: float
    ledger_commit: Dict[str, Any]
    admission_counts: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status,
            "replayed": self.replayed,
            "rule_version": self.rule_version,
            "lock_rev": self.lock_rev,
            "digest_sha256": self.digest_sha256,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "stored_lot_count": self.stored_lot_count,
            "coverage": self.coverage.to_dict(),
            "total_salvage_fp": self.total_salvage_fp,
            "total_salvage_cny": self.total_salvage_cny,
            "ranked_lots": list(self.ranked_lots),
            "step_update": self.step_update,
            "skew_assessment": self.skew_assessment,
            "attenuated_total_salvage_cny": self.attenuated_total_salvage_cny,
            "ledger_commit": self.ledger_commit,
            "admission_counts": self.admission_counts,
        }


@dataclass(frozen=True)
class SessionResumeReport:
    """Recovered session state after a process restart."""

    session_id: str
    status: str
    replayed_finalization: bool
    committed_batch_ids: Tuple[str, ...]
    batch_count: int
    lot_count: int
    admission_counts: Dict[str, int]
    coverage: CoverageSnapshot
    progress: Dict[str, Any] | None
    finalization: Dict[str, Any] | None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status,
            "replayed_finalization": self.replayed_finalization,
            "committed_batch_ids": list(self.committed_batch_ids),
            "batch_count": self.batch_count,
            "lot_count": self.lot_count,
            "admission_counts": dict(self.admission_counts),
            "coverage": self.coverage.to_dict(),
            "progress": self.progress,
            "finalization": self.finalization,
        }


@dataclass(frozen=True)
class SplitBatchBenchReport:
    """Paired whole-batch vs out-of-order split-batch performance and parity probe."""

    items: int
    split_batches: int
    whole_elapsed_sec: float
    split_elapsed_sec: float
    time_ratio: float
    whole_peak_kb: float
    split_peak_kb: float
    memory_ratio: float
    whole_max_rss_kb: int
    split_max_rss_kb: int
    digest_matches: bool
    fp_maps_match: bool
    ranking_order_matches: bool
    step_params_match: bool
    whole_digest_sha256: str
    split_digest_sha256: str
    passed: bool
    time_bound: float = 2.0
    memory_bound: float = 2.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "items": self.items,
            "split_batches": self.split_batches,
            "whole_elapsed_sec": round(self.whole_elapsed_sec, 6),
            "split_elapsed_sec": round(self.split_elapsed_sec, 6),
            "time_ratio": round(self.time_ratio, 4),
            "whole_peak_kb": round(self.whole_peak_kb, 2),
            "split_peak_kb": round(self.split_peak_kb, 2),
            "memory_ratio": round(self.memory_ratio, 4),
            "whole_max_rss_kb": self.whole_max_rss_kb,
            "split_max_rss_kb": self.split_max_rss_kb,
            "digest_matches": self.digest_matches,
            "fp_maps_match": self.fp_maps_match,
            "ranking_order_matches": self.ranking_order_matches,
            "step_params_match": self.step_params_match,
            "whole_digest_sha256": self.whole_digest_sha256,
            "split_digest_sha256": self.split_digest_sha256,
            "passed": self.passed,
            "time_bound": self.time_bound,
            "memory_bound": self.memory_bound,
        }
