"""Regional auction intake service with unsold-pad masking and future-window guard."""

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from .contracts import (
    AuctionLotRecord,
    FutureAuctionLeakError,
    IngestBatchResult,
    MaskedLotSlot,
)


class FleetLotIngestor:
    """Sanitizes incoming box-van auction lots, masks unsold pads, and slices batches."""

    ACTIVE_STATUS = "ACTIVE"

    def ingest(
        self,
        lots: Iterable[AuctionLotRecord],
        valuation_cutoff_ts: int,
        strict_future_reject: bool = False,
    ) -> IngestBatchResult:
        """Validate lot records against cutoff timestamp and assign binary masks."""
        slots: List[MaskedLotSlot] = []
        quarantined_ids: List[str] = []
        quarantine_reasons: List[str] = []
        active_count = 0
        masked_count = 0

        for idx, lot in enumerate(lots):
            if lot.auction_ts > valuation_cutoff_ts:
                if strict_future_reject:
                    raise FutureAuctionLeakError(
                        f"Lot {lot.lot_id} auction_ts={lot.auction_ts} exceeds cutoff={valuation_cutoff_ts}"
                    )
                quarantined_ids.append(lot.lot_id or f"FUTURE_SLOT_{idx}")
                quarantine_reasons.append("FUTURE_AUCTION_CUTOFF")
                continue

            mask, reason, clean_odo, clean_vol, clean_price = self._evaluate_slot(lot)
            if mask == 1:
                active_count += 1
            else:
                masked_count += 1

            slots.append(
                MaskedLotSlot(
                    lot_id=lot.lot_id.strip() if lot.lot_id else f"PAD_{idx:05d}",
                    region_code=lot.region_code.strip() or "UNKNOWN_REGION",
                    shard_id=lot.shard_id.strip() or "SHARD_0",
                    axle_count=max(2, int(lot.axle_count)),
                    box_volume_m3=clean_vol,
                    odometer_clean_km=clean_odo,
                    age_months=max(0, int(lot.age_months)),
                    reserve_price_cny=clean_price,
                    auction_ts=int(lot.auction_ts),
                    mask=mask,
                    mask_reason=reason,
                )
            )

        return IngestBatchResult(
            valuation_cutoff_ts=int(valuation_cutoff_ts),
            slots=tuple(slots),
            active_count=active_count,
            masked_count=masked_count,
            quarantined_lot_ids=tuple(quarantined_ids),
            quarantine_reasons=tuple(quarantine_reasons),
        )

    def _evaluate_slot(self, lot: AuctionLotRecord) -> Tuple[int, str, float, float, float]:
        if not lot.lot_id or not lot.lot_id.strip():
            return 0, "EMPTY_LOT_ID", 0.0, 0.0, 0.0
        status_upper = (lot.slot_status or "").strip().upper()
        if status_upper != self.ACTIVE_STATUS:
            return 0, f"SLOT_STATUS_{status_upper or 'BLANK'}", 0.0, 0.0, 0.0
        if lot.age_months < 0:
            return 0, "INVALID_AGE_MONTHS", 0.0, 0.0, 0.0
        if lot.odometer_km is None or not math.isfinite(lot.odometer_km) or lot.odometer_km < 0.0:
            return 0, "MISSING_OR_INVALID_ODOMETER", 0.0, 0.0, 0.0
        if not math.isfinite(lot.box_volume_m3) or lot.box_volume_m3 <= 0.0:
            return 0, "INVALID_BOX_VOLUME", 0.0, 0.0, 0.0
        if not math.isfinite(lot.reserve_price_cny) or lot.reserve_price_cny <= 0.0:
            return 0, "NON_POSITIVE_RESERVE", 0.0, 0.0, 0.0
        return (
            1,
            "OK",
            float(lot.odometer_km),
            float(lot.box_volume_m3),
            float(lot.reserve_price_cny),
        )

    def slice_micro_batches(
        self,
        slots: Sequence[MaskedLotSlot],
        batch_size: int,
    ) -> Tuple[Tuple[MaskedLotSlot, ...], ...]:
        """Split sanitized slots into deterministic micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not slots:
            return ()
        return tuple(
            tuple(slots[i : i + batch_size]) for i in range(0, len(slots), batch_size)
        )

    def group_by_shard(
        self,
        slots: Sequence[MaskedLotSlot],
    ) -> Dict[str, Tuple[MaskedLotSlot, ...]]:
        """Partition slots by shard_id while preserving deterministic order within each shard."""
        buckets: Dict[str, List[MaskedLotSlot]] = {}
        for slot in slots:
            buckets.setdefault(slot.shard_id, []).append(slot)
        return {shard: tuple(items) for shard, items in sorted(buckets.items())}

    def canonical_sort(self, slots: Sequence[MaskedLotSlot]) -> Tuple[MaskedLotSlot, ...]:
        """Sort slots by canonical regional lot key to guarantee permutation invariance."""
        return tuple(sorted(slots, key=lambda s: s.canonical_key))

    def summarize_intake(self, result: IngestBatchResult) -> Dict[str, Dict[str, int]]:
        """Summarize active and masked slot counts broken down by regional auction code."""
        summary: Dict[str, Dict[str, int]] = {}
        for slot in result.slots:
            bucket = summary.setdefault(slot.region_code, {"active": 0, "masked": 0})
            if slot.mask == 1:
                bucket["active"] += 1
            else:
                bucket["masked"] += 1
        return {region: summary[region] for region in sorted(summary)}

    def parse_lot_dicts(self, records: Iterable[Mapping[str, object]]) -> Tuple[AuctionLotRecord, ...]:
        """Convert raw JSON-like mapping entries into typed AuctionLotRecord objects."""
        parsed: List[AuctionLotRecord] = []
        for row in records:
            odo_raw = row.get("odometer_km")
            odo_val = float(odo_raw) if odo_raw is not None else None
            parsed.append(
                AuctionLotRecord(
                    lot_id=str(row.get("lot_id", "")),
                    region_code=str(row.get("region_code", "")),
                    shard_id=str(row.get("shard_id", "SHARD_0")),
                    axle_count=int(row.get("axle_count", 2)),
                    box_volume_m3=float(row.get("box_volume_m3", 0.0)),
                    odometer_km=odo_val,
                    age_months=int(row.get("age_months", 0)),
                    reserve_price_cny=float(row.get("reserve_price_cny", 0.0)),
                    auction_ts=int(row.get("auction_ts", 0)),
                    slot_status=str(row.get("slot_status", "ACTIVE")),
                )
            )
        return tuple(parsed)
