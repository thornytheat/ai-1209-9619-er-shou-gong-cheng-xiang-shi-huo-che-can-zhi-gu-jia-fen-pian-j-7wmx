"""Unit tests for masked odometer scaling, offset stabilization, and zero-variance guard."""

import unittest

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.fleet_lot_ingest import AuctionLotRecord, FleetLotIngestor
from boxvan_salvage_eval.odometer_pad_mask import OdometerPadScaler


class TestOdometerPadMask(unittest.TestCase):
    """Tests for OdometerPadScaler numerical invariants."""

    def setUp(self) -> None:
        self.ingestor = FleetLotIngestor()
        self.scaler = OdometerPadScaler()
        self.rule = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)
        self.cutoff = 1_750_000_000

    def test_unsold_pad_and_missing_odometer_zero_contribution(self) -> None:
        base_lots = [
            AuctionLotRecord("BV-1", "华东-宁波", "S1", 2, 32.0, 60000.0, 24, 120000.0, self.cutoff - 20, "ACTIVE"),
            AuctionLotRecord("BV-2", "华东-宁波", "S1", 2, 34.0, 100000.0, 30, 140000.0, self.cutoff - 10, "ACTIVE"),
        ]
        padded_lots = base_lots + [
            AuctionLotRecord("BV-PAD1", "华东-宁波", "S1", 2, 32.0, 999999.0, 24, 120000.0, self.cutoff - 5, "UNSOLD_PAD"),
            AuctionLotRecord("BV-MISS1", "华东-宁波", "S1", 2, 32.0, None, 24, 120000.0, self.cutoff - 5, "ACTIVE"),
        ]
        ing_base = self.ingestor.ingest(base_lots, self.cutoff)
        ing_pad = self.ingestor.ingest(padded_lots, self.cutoff)

        out_base = self.scaler.scale_lots(ing_base.slots, self.rule)
        out_pad = self.scaler.scale_lots(ing_pad.slots, self.rule)

        self.assertEqual(out_base.stats.active_count, out_pad.stats.active_count)
        self.assertAlmostEqual(out_base.stats.mean_km, out_pad.stats.mean_km, places=12)
        self.assertAlmostEqual(out_base.stats.variance_km2, out_pad.stats.variance_km2, places=12)
        masked_feats = [f for f in out_pad.features if f.mask == 0]
        self.assertEqual(len(masked_feats), 2)
        for feat in masked_feats:
            self.assertEqual(feat.odometer_z, 0.0)
            self.assertEqual(feat.estimated_salvage_cny, 0.0)
            self.assertEqual(feat.salvage_logit, 0.0)

    def test_large_offset_and_constant_lot_variance_guard(self) -> None:
        offset = 1_000_000_000.0
        offset_lots = [
            AuctionLotRecord("BV-O1", "华北-沧州", "S1", 2, 30.0, offset + 10.0, 24, 100000.0, self.cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-O2", "华北-沧州", "S1", 2, 30.0, offset + 20.0, 24, 100000.0, self.cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-O3", "华北-沧州", "S1", 2, 30.0, offset + 30.0, 24, 100000.0, self.cutoff - 10, "ACTIVE"),
        ]
        ing_off = self.ingestor.ingest(offset_lots, self.cutoff)
        stats_off = self.scaler.compute_cohort_stats(ing_off.slots)
        self.assertAlmostEqual(stats_off.mean_km, offset + 20.0, places=6)
        self.assertAlmostEqual(stats_off.variance_km2, 200.0 / 3.0, places=9)
        self.assertFalse(stats_off.zero_variance_guarded)

        constant_lots = [
            AuctionLotRecord(f"BV-C{i}", "华北-沧州", "S1", 2, 30.0, 80000.0, 24, 100000.0, self.cutoff - 10, "ACTIVE")
            for i in range(3)
        ]
        ing_const = self.ingestor.ingest(constant_lots, self.cutoff)
        out_const = self.scaler.scale_lots(ing_const.slots, self.rule)
        self.assertTrue(out_const.stats.zero_variance_guarded)
        self.assertEqual(out_const.stats.variance_km2, 0.0)
        self.assertTrue(all(f.odometer_z == 0.0 for f in out_const.features))

    def test_empty_and_single_lot_bucket_safe_guard(self) -> None:
        ing_empty = self.ingestor.ingest([], self.cutoff)
        out_empty = self.scaler.scale_lots(ing_empty.slots, self.rule)
        self.assertEqual(out_empty.stats.active_count, 0)
        self.assertTrue(out_empty.stats.zero_variance_guarded)

        single = [AuctionLotRecord("BV-S1", "华南-佛山", "S1", 2, 32.0, 55000.0, 12, 110000.0, self.cutoff - 5, "ACTIVE")]
        ing_single = self.ingestor.ingest(single, self.cutoff)
        out_single = self.scaler.scale_lots(ing_single.slots, self.rule)
        self.assertEqual(out_single.stats.active_count, 1)
        self.assertTrue(out_single.stats.zero_variance_guarded)
        self.assertEqual(out_single.features[0].odometer_z, 0.0)

    def test_rule_parameter_change_updates_salvage_estimate(self) -> None:
        lots = [
            AuctionLotRecord("BV-1", "华东-宁波", "S1", 2, 32.0, 80000.0, 24, 120000.0, self.cutoff - 5, "ACTIVE"),
        ]
        ing = self.ingestor.ingest(lots, self.cutoff)
        rule_v2 = DepreciationRule("dep-v2", 0.60, 0.0030, 0.0090, 3.5, 2.5, 0.04, 0.02)
        out_v1 = self.scaler.scale_lots(ing.slots, self.rule)
        out_v2 = self.scaler.scale_lots(ing.slots, rule_v2)
        self.assertGreater(out_v1.features[0].estimated_salvage_cny, out_v2.features[0].estimated_salvage_cny)
        self.assertEqual(out_v2.rule_version, "dep-v2")

    def test_order_invariance_of_cohort_stats(self) -> None:
        lots = [
            AuctionLotRecord(f"BV-{i}", "华东-宁波", "S1", 2, 32.0, 42000.0 + i * 7500.0, 24, 120000.0, self.cutoff - i, "ACTIVE")
            for i in range(6)
        ]
        ing_fwd = self.ingestor.ingest(lots, self.cutoff)
        ing_rev = self.ingestor.ingest(list(reversed(lots)), self.cutoff)
        s_fwd = self.scaler.compute_cohort_stats(ing_fwd.slots)
        s_rev = self.scaler.compute_cohort_stats(ing_rev.slots)
        self.assertEqual(s_fwd.mean_km, s_rev.mean_km)
        self.assertEqual(s_fwd.variance_km2, s_rev.variance_km2)

    def test_axle_count_increases_decay_penalty(self) -> None:
        lot_2axle = AuctionLotRecord("BV-2A", "华东-宁波", "S1", 2, 32.0, 80000.0, 36, 150000.0, self.cutoff - 5, "ACTIVE")
        lot_4axle = AuctionLotRecord("BV-4A", "华东-宁波", "S1", 4, 32.0, 80000.0, 36, 150000.0, self.cutoff - 5, "ACTIVE")
        ing = self.ingestor.ingest([lot_2axle, lot_4axle], self.cutoff)
        out = self.scaler.scale_lots(ing.slots, self.rule)
        by_id = {f.lot_id: f for f in out.features}
        self.assertGreater(by_id["BV-2A"].depreciation_factor, by_id["BV-4A"].depreciation_factor)
