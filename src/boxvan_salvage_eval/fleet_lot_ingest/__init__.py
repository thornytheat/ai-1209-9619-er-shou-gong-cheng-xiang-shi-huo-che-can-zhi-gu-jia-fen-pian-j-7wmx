"""Regional box-van auction lot intake, unsold-pad masking, and window guard."""

from .contracts import (
    AuctionLotRecord,
    FutureAuctionLeakError,
    IngestBatchResult,
    MaskedLotSlot,
)
from .service import FleetLotIngestor

__all__ = [
    "AuctionLotRecord",
    "FleetLotIngestor",
    "FutureAuctionLeakError",
    "IngestBatchResult",
    "MaskedLotSlot",
]
