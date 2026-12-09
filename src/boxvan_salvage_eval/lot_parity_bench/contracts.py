"""Contracts for parity audits, O(N) memory probes, and fault-replay summaries."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ParityCheckReport:
    """Comparison summary across single-item, micro-batch, full-batch, and shuffles."""

    passed: bool
    active_count: int
    masked_count: int
    quarantined_count: int
    shuffle_trials: int
    full_digest_sha256: str
    single_digest_sha256: str
    micro_digest_sha256: str
    shard_digest_sha256: str
    max_weight_diff: float
    max_param_diff: float
    all_digests_matched: bool


@dataclass(frozen=True)
class MemoryBenchReport:
    """Throughput and bounded-memory report captured with stdlib tracemalloc."""

    items_processed: int
    active_count: int
    elapsed_sec: float
    items_per_sec: float
    current_memory_kb: float
    peak_memory_kb: float
    kb_per_1k_items: float
    digest_sha256: str


@dataclass(frozen=True)
class FaultReplayReport:
    """Structured outcomes from adversarial fault-injection replay."""

    all_passed: bool
    scenarios: Dict[str, bool]
    details: Tuple[str, ...]
