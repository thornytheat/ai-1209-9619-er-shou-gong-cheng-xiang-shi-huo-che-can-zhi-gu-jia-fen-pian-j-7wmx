"""Contracts for masked odometer normalization and variance-guarded feature scaling."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class CohortMileageStats:
    """Stabilized mileage and box-volume moments computed strictly over active slots."""

    active_count: int
    masked_count: int
    anchor_km: float
    mean_km: float
    variance_km2: float
    std_km: float
    zero_variance_guarded: bool


@dataclass(frozen=True)
class ScaledLotFeature:
    """Normalized salvage feature vector for a single auction lot."""

    lot_id: str
    region_code: str
    shard_id: str
    rule_version: str
    mask: int
    odometer_km: float
    age_months: int
    axle_count: int
    box_volume_m3: float
    reserve_price_cny: float
    odometer_z: float
    depreciation_factor: float
    salvage_logit: float
    estimated_salvage_cny: float

    @property
    def canonical_key(self) -> Tuple[str, str, str]:
        """Deterministic sorting key across shards."""
        return (self.region_code, self.shard_id, self.lot_id)


@dataclass(frozen=True)
class ScalingBatchOutput:
    """Complete feature scaling output bound to a specific depreciation rule version."""

    rule_version: str
    lock_rev: int
    stats: CohortMileageStats
    features: Tuple[ScaledLotFeature, ...]
