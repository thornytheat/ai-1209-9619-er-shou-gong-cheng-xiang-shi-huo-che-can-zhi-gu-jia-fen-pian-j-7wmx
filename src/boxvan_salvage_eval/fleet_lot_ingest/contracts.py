"""Contracts for regional box-van auction intake and time-window isolation."""

from dataclasses import dataclass
from typing import Optional, Tuple


class FutureAuctionLeakError(ValueError):
    """Raised when a lot timestamp exceeds the valuation cutoff boundary."""


@dataclass(frozen=True)
class AuctionLotRecord:
    """Raw regional auction lot record for a commercial box-van truck."""

    lot_id: str
    region_code: str
    shard_id: str
    axle_count: int
    box_volume_m3: float
    odometer_km: Optional[float]
    age_months: int
    reserve_price_cny: float
    auction_ts: int
    slot_status: str = "ACTIVE"


@dataclass(frozen=True)
class MaskedLotSlot:
    """Sanitized lot entry with binary active mask and canonical ordering key."""

    lot_id: str
    region_code: str
    shard_id: str
    axle_count: int
    box_volume_m3: float
    odometer_clean_km: float
    age_months: int
    reserve_price_cny: float
    auction_ts: int
    mask: int
    mask_reason: str

    @property
    def canonical_key(self) -> Tuple[str, str, str]:
        """Deterministic key ordering independent of upstream arrival sequence."""
        return (self.region_code, self.shard_id, self.lot_id)


@dataclass(frozen=True)
class IngestBatchResult:
    """Intake summary separating masked slots from quarantined future-window lots."""

    valuation_cutoff_ts: int
    slots: Tuple[MaskedLotSlot, ...]
    active_count: int
    masked_count: int
    quarantined_lot_ids: Tuple[str, ...]
    quarantine_reasons: Tuple[str, ...]
