"""Contracts for order-invariant salvage shard folding and Boltzmann ranking."""

from dataclasses import dataclass
from typing import Tuple

from boxvan_salvage_eval.odometer_pad_mask.contracts import ScaledLotFeature

FP_SCALE = 1_000_000_000


class ShardRuleMismatchError(RuntimeError):
    """Raised when shard partials from incompatible rule versions are merged."""


@dataclass(frozen=True)
class ShardFoldPartial:
    """Associative partial fold state over a shard or micro-batch."""

    shard_tag: str
    rule_version: str
    lock_rev: int
    active_count: int
    masked_count: int
    total_salvage_fp: int
    max_logit: float
    active_features: Tuple[ScaledLotFeature, ...]
    masked_features: Tuple[ScaledLotFeature, ...]


@dataclass(frozen=True)
class RankedLotResult:
    """Final ranked salvage output for an individual auction lot."""

    lot_id: str
    region_code: str
    shard_id: str
    mask: int
    salvage_logit: float
    ranking_weight: float
    weight_fp: int
    estimated_salvage_cny: float
    score_fp: int


@dataclass(frozen=True)
class SalvageFoldResult:
    """Order-invariant global fold result across all regional shards."""

    rule_version: str
    lock_rev: int
    active_count: int
    masked_count: int
    total_salvage_cny: float
    total_salvage_fp: int
    log_partition: float
    digest_sha256: str
    ranked_lots: Tuple[RankedLotResult, ...]
