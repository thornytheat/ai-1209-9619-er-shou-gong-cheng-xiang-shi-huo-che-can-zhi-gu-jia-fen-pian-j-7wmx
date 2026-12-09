"""Unit tests for tampered-odometer attenuation gate and version fence."""

import math
import unittest

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.depreciation_accum import AccumState
from boxvan_salvage_eval.fleet_lot_ingest import AuctionLotRecord, FleetLotIngestor
from boxvan_salvage_eval.mileage_skew_gate import (
    MileageSkewGate,
    StaleDepreciationFenceError,
)
from boxvan_salvage_eval.odometer_pad_mask import OdometerPadScaler
from boxvan_salvage_eval.salvage_shard_fold import SalvageShardFolder


class TestMileageSkewGate(unittest.TestCase):
    """Tests for MileageSkewGate anomaly detection and version fencing."""

    def setUp(self) -> None:
        self.rule = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)
        self.ingestor = FleetLotIngestor()
        self.scaler = OdometerPadScaler()
        self.folder = SalvageShardFolder()
        self.gate = MileageSkewGate(min_monthly_km=450.0, max_monthly_km=18000.0)
        self.cutoff = 1_750_000_000

    def test_tampered_odometer_attenuated_without_poisoning(self) -> None:
        lots = [
            AuctionLotRecord("BV-N1", "华东", "S1", 2, 32.0, 96000.0, 24, 120000.0, self.cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-N2", "华东", "S1", 2, 32.0, 108000.0, 24, 120000.0, self.cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-N3", "华东", "S1", 2, 32.0, 114000.0, 24, 120000.0, self.cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-TAMPER", "华东", "S1", 2, 32.0, 1800.0, 36, 120000.0, self.cutoff - 5, "ACTIVE"),
        ]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule, lock_rev=1)
        rep = self.gate.evaluate_mileage_skew(sc.features, self.rule, lock_rev=1)

        self.assertEqual(rep.assessment.tampered_count, 1)
        by_id = {a.lot_id: a for a in rep.adjustments}
        self.assertEqual(by_id["BV-TAMPER"].flagged_reason, "SUSPECTED_ROLLBACK")
        self.assertLess(by_id["BV-TAMPER"].attenuation_weight, 0.5)
        self.assertGreaterEqual(by_id["BV-TAMPER"].attenuation_weight, 0.15)
        self.assertEqual(by_id["BV-N1"].attenuation_weight, 1.0)
        self.assertTrue(math.isfinite(rep.attenuated_total_salvage_cny))

    def test_extreme_high_mileage_outlier_attenuated(self) -> None:
        lots = [
            AuctionLotRecord("BV-N1", "华北", "S1", 2, 30.0, 72000.0, 24, 110000.0, self.cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-N2", "华北", "S1", 2, 30.0, 76000.0, 24, 110000.0, self.cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-EXTREME", "华北", "S1", 2, 30.0, 950000.0, 12, 110000.0, self.cutoff - 5, "ACTIVE"),
        ]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule, lock_rev=1)
        rep = self.gate.evaluate_mileage_skew(sc.features, self.rule, lock_rev=1)

        self.assertEqual(rep.assessment.extreme_outlier_count, 1)
        by_id = {a.lot_id: a for a in rep.adjustments}
        self.assertEqual(by_id["BV-EXTREME"].flagged_reason, "EXTREME_MILEAGE_OUTLIER")
        self.assertLess(by_id["BV-EXTREME"].attenuation_weight, 0.4)

    def test_stale_rule_version_fence_rejects_mismatch(self) -> None:
        lots = [AuctionLotRecord("BV-1", "华东", "S1", 2, 32.0, 60000.0, 24, 120000.0, self.cutoff - 5, "ACTIVE")]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule, lock_rev=1)
        fold = self.folder.fold_all(sc.features, rule_version="dep-v1", lock_rev=1)

        rule_v2 = DepreciationRule("dep-v2", 0.68, 0.0020, 0.0070, 3.5, 2.5, 0.04, 0.02)
        with self.assertRaises(StaleDepreciationFenceError):
            self.gate.verify_version_fence(rule_v2, active_lock_rev=2, fold_result=fold)

    def test_stale_accum_lock_rev_fence_rejects_mismatch(self) -> None:
        lots = [AuctionLotRecord("BV-1", "华东", "S1", 2, 32.0, 60000.0, 24, 120000.0, self.cutoff - 5, "ACTIVE")]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule, lock_rev=2)
        fold = self.folder.fold_all(sc.features, rule_version="dep-v1", lock_rev=2)
        stale_acc = AccumState("dep-v1", lock_rev=1, step_count=1, pending_count=0, params=(0.72, 0.0018, 0.0065))

        with self.assertRaises(StaleDepreciationFenceError):
            self.gate.verify_version_fence(self.rule, active_lock_rev=2, fold_result=fold, accum_state=stale_acc)

    def test_masked_slots_pass_through_with_zero_attenuation(self) -> None:
        lots = [
            AuctionLotRecord("BV-PAD", "华东", "S1", 2, 32.0, None, 24, 120000.0, self.cutoff - 5, "UNSOLD_PAD"),
        ]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule, lock_rev=1)
        rep = self.gate.evaluate_mileage_skew(sc.features, self.rule, lock_rev=1)
        self.assertEqual(rep.assessment.active_count, 0)
        self.assertEqual(rep.attenuated_total_salvage_cny, 0.0)
        self.assertEqual(rep.adjustments[0].flagged_reason, "MASKED_ZERO")

    def test_feature_rule_mismatch_raises_fence_error(self) -> None:
        lots = [AuctionLotRecord("BV-1", "华东", "S1", 2, 32.0, 60000.0, 24, 120000.0, self.cutoff - 5, "ACTIVE")]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule, lock_rev=1)
        rule_v2 = DepreciationRule("dep-v2", 0.68, 0.0020, 0.0070, 3.5, 2.5, 0.04, 0.02)
        with self.assertRaises(StaleDepreciationFenceError):
            self.gate.evaluate_mileage_skew(sc.features, rule_v2, lock_rev=2)
