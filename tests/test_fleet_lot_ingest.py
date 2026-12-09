"""Unit tests for regional box-van auction intake, masking, and window guard."""

import math
import unittest

from boxvan_salvage_eval.fleet_lot_ingest import (
    AuctionLotRecord,
    FleetLotIngestor,
    FutureAuctionLeakError,
)


class TestFleetLotIngest(unittest.TestCase):
    """Tests for FleetLotIngestor validation, masking, and slicing."""

    def setUp(self) -> None:
        self.ingestor = FleetLotIngestor()
        self.cutoff = 1_750_000_000

    def test_active_lots_retained_with_mask_one(self) -> None:
        lots = [
            AuctionLotRecord("BV-101", "华东-宁波", "S1", 2, 32.0, 88000.0, 24, 120000.0, self.cutoff - 100, "ACTIVE"),
            AuctionLotRecord("BV-102", "华北-沧州", "S2", 3, 45.0, 142000.0, 36, 165000.0, self.cutoff, "ACTIVE"),
        ]
        res = self.ingestor.ingest(lots, valuation_cutoff_ts=self.cutoff)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.masked_count, 0)
        self.assertEqual(len(res.quarantined_lot_ids), 0)
        self.assertTrue(all(slot.mask == 1 for slot in res.slots))

    def test_unsold_pad_and_missing_odometer_masked_to_zero(self) -> None:
        lots = [
            AuctionLotRecord("BV-PAD", "华东-宁波", "S1", 2, 30.0, 50000.0, 18, 90000.0, self.cutoff - 50, "UNSOLD_PAD"),
            AuctionLotRecord("BV-NONE", "华东-宁波", "S1", 2, 30.0, None, 18, 90000.0, self.cutoff - 50, "ACTIVE"),
            AuctionLotRecord("BV-NEG", "华东-宁波", "S1", 2, 30.0, -12.0, 18, 90000.0, self.cutoff - 50, "ACTIVE"),
            AuctionLotRecord("BV-NAN", "华东-宁波", "S1", 2, 30.0, math.nan, 18, 90000.0, self.cutoff - 50, "ACTIVE"),
            AuctionLotRecord("", "华东-宁波", "S1", 2, 30.0, 40000.0, 18, 90000.0, self.cutoff - 50, "ACTIVE"),
        ]
        res = self.ingestor.ingest(lots, valuation_cutoff_ts=self.cutoff)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.masked_count, 5)
        for slot in res.slots:
            self.assertEqual(slot.mask, 0)
            self.assertEqual(slot.odometer_clean_km, 0.0)
            self.assertEqual(slot.reserve_price_cny, 0.0)

    def test_future_auction_leakage_quarantined(self) -> None:
        lots = [
            AuctionLotRecord("BV-OK", "华东-宁波", "S1", 2, 32.0, 72000.0, 24, 115000.0, self.cutoff - 1, "ACTIVE"),
            AuctionLotRecord("BV-FUTURE", "华东-宁波", "S1", 2, 32.0, 72000.0, 24, 115000.0, self.cutoff + 1, "ACTIVE"),
        ]
        res = self.ingestor.ingest(lots, valuation_cutoff_ts=self.cutoff)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.quarantined_lot_ids, ("BV-FUTURE",))
        self.assertEqual([s.lot_id for s in res.slots], ["BV-OK"])

    def test_strict_future_reject_raises_error(self) -> None:
        lots = [
            AuctionLotRecord("BV-FUTURE", "华北-沧州", "S2", 2, 28.0, 50000.0, 12, 100000.0, self.cutoff + 60, "ACTIVE"),
        ]
        with self.assertRaises(FutureAuctionLeakError):
            self.ingestor.ingest(lots, valuation_cutoff_ts=self.cutoff, strict_future_reject=True)

    def test_micro_batch_slicing_and_shard_grouping(self) -> None:
        lots = [
            AuctionLotRecord(f"BV-{i}", "华东-宁波", f"SHARD_{i % 2}", 2, 30.0, 50000.0 + i * 1000, 20, 110000.0, self.cutoff - i)
            for i in range(5)
        ]
        res = self.ingestor.ingest(lots, valuation_cutoff_ts=self.cutoff)
        batches = self.ingestor.slice_micro_batches(res.slots, batch_size=2)
        self.assertEqual(tuple(len(b) for b in batches), (2, 2, 1))
        shards = self.ingestor.group_by_shard(res.slots)
        self.assertEqual(sorted(shards.keys()), ["SHARD_0", "SHARD_1"])
        self.assertEqual(len(shards["SHARD_0"]), 3)
        self.assertEqual(len(shards["SHARD_1"]), 2)

    def test_parse_lot_dicts_and_canonical_sort(self) -> None:
        raw = [
            {"lot_id": "BV-B", "region_code": "华南-佛山", "shard_id": "S2", "box_volume_m3": 36, "odometer_km": 60000, "age_months": 24, "reserve_price_cny": 130000, "auction_ts": self.cutoff - 5},
            {"lot_id": "BV-A", "region_code": "华东-宁波", "shard_id": "S1", "box_volume_m3": 32, "odometer_km": 40000, "age_months": 18, "reserve_price_cny": 110000, "auction_ts": self.cutoff - 10},
        ]
        parsed = self.ingestor.parse_lot_dicts(raw)
        res = self.ingestor.ingest(parsed, valuation_cutoff_ts=self.cutoff)
        ordered = self.ingestor.canonical_sort(res.slots)
        self.assertEqual([s.lot_id for s in ordered], ["BV-A", "BV-B"])
