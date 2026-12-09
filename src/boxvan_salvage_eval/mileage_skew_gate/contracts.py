"""Contracts for tampered-odometer attenuation and version consistency fencing."""

from dataclasses import dataclass
from typing import Tuple


class StaleDepreciationFenceError(RuntimeError):
    """Raised when downstream shard or accumulator state violates active rule fence."""


@dataclass(frozen=True)
class SkewAssessment:
    """Cohort-level mileage dispersion metrics used for anomaly detection."""

    active_count: int
    median_km_per_month: float
    mad_km_per_month: float
    tampered_count: int
    extreme_outlier_count: int


@dataclass(frozen=True)
class GatedLotAdjustment:
    """Per-lot skew classification and bounded attenuation multiplier."""

    lot_id: str
    region_code: str
    shard_id: str
    mask: int
    km_per_month: float
    robust_z: float
    attenuation_weight: float
    adjusted_salvage_cny: float
    flagged_reason: str


@dataclass(frozen=True)
class SkewGateReport:
    """Full cohort anomaly gate summary bound to active depreciation rule."""

    rule_version: str
    lock_rev: int
    assessment: SkewAssessment
    adjustments: Tuple[GatedLotAdjustment, ...]
    attenuated_total_salvage_cny: float
