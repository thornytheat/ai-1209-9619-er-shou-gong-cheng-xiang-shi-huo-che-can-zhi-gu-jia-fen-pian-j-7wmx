"""Unit tests for residual-value gradient accumulation, clipping, and rollback reset."""

import math
import unittest

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.depreciation_accum import (
    DepreciationAccumulator,
    GradientContribution,
    StaleRuleVersionError,
)
from boxvan_salvage_eval.fleet_lot_ingest import AuctionLotRecord, FleetLotIngestor
from boxvan_salvage_eval.odometer_pad_mask import OdometerPadScaler
from boxvan_salvage_eval.salvage_shard_fold import SalvageShardFolder


class TestDepreciationAccum(unittest.TestCase):
    """Tests for DepreciationAccumulator numerical parity and version isolation."""

    def setUp(self) -> None:
        self.rule = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)
        self.ingestor = FleetLotIngestor()
        self.scaler = OdometerPadScaler()
        self.folder = SalvageShardFolder()
        self.cutoff = 1_750_000_000

    def test_micro_batch_vs_full_batch_gradient_parity(self) -> None:
        lots = [
            AuctionLotRecord(f"BV-{i}", "华东", f"S{i % 2}", 2, 32.0, 50000.0 + i * 5500.0, 24, 120000.0 + i * 4000.0, self.cutoff - i, "ACTIVE")
            for i in range(6)
        ]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule)
        fold = self.folder.fold_all(sc.features, rule_version=self.rule.version_id, lock_rev=1)

        acc_full = DepreciationAccumulator(self.rule, lock_rev=1)
        acc_full.accumulate_fold(fold)
        step_full = acc_full.flush_step()

        acc_single = DepreciationAccumulator(self.rule, lock_rev=1)
        for lot in reversed(fold.ranked_lots):
            acc_single.accumulate_lot(acc_single.compute_lot_gradient(lot, "dep-v1", 1))
        step_single = acc_single.flush_step()

        self.assertEqual(step_full.applied_lot_count, step_single.applied_lot_count)
        for a, b in zip(step_full.updated_params, step_single.updated_params):
            self.assertAlmostEqual(a, b, places=14)

    def test_gradient_norm_clipping_enforced(self) -> None:
        tight_rule = DepreciationRule("dep-tight", 0.72, 0.0018, 0.0065, 3.5, 0.05, 0.04, 0.02)
        acc = DepreciationAccumulator(tight_rule, lock_rev=1)
        acc.accumulate_lot(GradientContribution("BV-1", "华东", "S1", "dep-tight", 1, (3.0, 4.0, 0.0)))
        res = acc.flush_step()
        self.assertTrue(res.clipped)
        self.assertAlmostEqual(res.raw_norm, 5.0, places=12)
        self.assertAlmostEqual(res.clipped_norm, 0.05, places=12)
        applied_norm = math.sqrt(sum(v * v for v in res.applied_grad))
        self.assertAlmostEqual(applied_norm, 0.05, places=12)

    def test_step_decay_reduces_effective_lr(self) -> None:
        acc = DepreciationAccumulator(self.rule, lock_rev=1)
        acc.accumulate_lot(GradientContribution("BV-1", "华东", "S1", "dep-v1", 1, (0.2, 0.1, 0.05)))
        step1 = acc.flush_step()
        acc.accumulate_lot(GradientContribution("BV-2", "华东", "S1", "dep-v1", 1, (0.2, 0.1, 0.05)))
        step2 = acc.flush_step()
        self.assertGreater(step1.effective_lr, step2.effective_lr)
        self.assertEqual(step2.step_index, 2)

    def test_stale_rule_version_rejected_and_reset_clears_buffer(self) -> None:
        acc = DepreciationAccumulator(self.rule, lock_rev=2)
        acc.accumulate_lot(GradientContribution("BV-1", "华东", "S1", "dep-v1", 2, (0.2, 0.1, 0.05)))
        with self.assertRaises(StaleRuleVersionError):
            acc.accumulate_lot(GradientContribution("BV-2", "华东", "S1", "dep-v2", 2, (0.2, 0.1, 0.05)))

        rule_v0 = DepreciationRule("dep-v0", 0.75, 0.0015, 0.0055, 3.5, 2.5, 0.04, 0.02)
        acc.reset_for_rule(rule_v0, lock_rev=3)
        st = acc.state()
        self.assertEqual(st.rule_version, "dep-v0")
        self.assertEqual(st.lock_rev, 3)
        self.assertEqual(st.pending_count, 0)

    def test_retract_lot_ids_removes_pending_contributions(self) -> None:
        acc = DepreciationAccumulator(self.rule, lock_rev=1)
        acc.accumulate_lot(GradientContribution("BV-KEEP", "华东", "S1", "dep-v1", 1, (0.2, 0.0, 0.0)))
        acc.accumulate_lot(GradientContribution("BV-DROP", "华东", "S2", "dep-v1", 1, (0.8, 0.0, 0.0)))
        dropped = acc.retract_lot_ids(["BV-DROP"])
        self.assertEqual(dropped, 1)
        step = acc.flush_step()
        self.assertEqual(step.applied_lot_count, 1)
        self.assertAlmostEqual(step.raw_grad[0], 0.2, places=12)

    def test_empty_flush_preserves_params_cleanly(self) -> None:
        acc = DepreciationAccumulator(self.rule, lock_rev=1)
        before = acc.state().params
        res = acc.flush_step()
        self.assertEqual(res.applied_lot_count, 0)
        self.assertEqual(res.updated_params, before)
