"""Unit tests for order-invariant salvage shard folding and weight stabilization."""

import math
import random
import unittest

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.fleet_lot_ingest import AuctionLotRecord, FleetLotIngestor
from boxvan_salvage_eval.odometer_pad_mask import OdometerPadScaler, ScaledLotFeature
from boxvan_salvage_eval.salvage_shard_fold import (
    SalvageShardFolder,
    ShardRuleMismatchError,
)


class TestSalvageShardFold(unittest.TestCase):
    """Tests for SalvageShardFolder associativity and numerical stability."""

    def setUp(self) -> None:
        self.ingestor = FleetLotIngestor()
        self.scaler = OdometerPadScaler()
        self.folder = SalvageShardFolder()
        self.rule = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)
        self.cutoff = 1_750_000_000

    def test_shuffle_and_batch_mode_exact_parity(self) -> None:
        lots = [
            AuctionLotRecord(f"BV-{i:02d}", f"R{i % 3}", f"S{i % 4}", 2 + (i % 2), 30.0 + i, 50000.0 + i * 4100.0, 18 + i, 110000.0 + i * 2500.0, self.cutoff - i, "ACTIVE")
            for i in range(10)
        ]
        lots.append(AuctionLotRecord("BV-PAD", "R0", "S0", 2, 30.0, None, 12, 0.0, self.cutoff - 5, "UNSOLD_PAD"))

        ing = self.ingestor.ingest(lots, self.cutoff)
        scaled = self.scaler.scale_lots(ing.slots, self.rule)
        full_fold = self.folder.fold_all(scaled.features, rule_version=self.rule.version_id, lock_rev=1)

        single_parts = [self.folder.fold_partial([f], shard_tag=f"P{i}") for i, f in enumerate(scaled.features)]
        single_fold = self.folder.merge_partials(single_parts, rule_version=self.rule.version_id, lock_rev=1)
        self.assertEqual(full_fold.digest_sha256, single_fold.digest_sha256)
        self.assertEqual(full_fold.total_salvage_fp, single_fold.total_salvage_fp)

        rng = random.Random(123)
        shuffled = list(lots)
        rng.shuffle(shuffled)
        ing_sh = self.ingestor.ingest(shuffled, self.cutoff)
        sc_sh = self.scaler.scale_lots(ing_sh.slots, self.rule)
        sh_fold = self.folder.fold_all(sc_sh.features, rule_version=self.rule.version_id, lock_rev=1)
        self.assertEqual(full_fold.digest_sha256, sh_fold.digest_sha256)
        self.assertEqual(full_fold.total_salvage_fp, sh_fold.total_salvage_fp)

    def test_extreme_logit_softmax_overflow_underflow_guard(self) -> None:
        features = [
            ScaledLotFeature("BV-HI1", "华东", "S1", "dep-v1", 1, 50000.0, 24, 2, 32.0, 120000.0, 0.0, 0.7, 1000.0, 84000.0),
            ScaledLotFeature("BV-HI2", "华东", "S1", "dep-v1", 1, 52000.0, 24, 2, 32.0, 120000.0, 0.0, 0.7, 999.0, 83000.0),
            ScaledLotFeature("BV-LO", "华东", "S1", "dep-v1", 1, 90000.0, 60, 2, 32.0, 120000.0, 0.0, 0.4, -1000.0, 48000.0),
        ]
        res = self.folder.fold_all(features, rule_version="dep-v1", lock_rev=1)
        weights = [r.ranking_weight for r in res.ranked_lots]
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertTrue(math.isfinite(res.log_partition))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)

    def test_masked_slots_receive_zero_weight_and_zero_score(self) -> None:
        features = [
            ScaledLotFeature("BV-ACT", "华东", "S1", "dep-v1", 1, 60000.0, 24, 2, 32.0, 120000.0, 0.0, 0.7, 0.2, 84000.0),
            ScaledLotFeature("BV-MASK", "华东", "S1", "dep-v1", 0, 0.0, 0, 2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ]
        res = self.folder.fold_all(features, rule_version="dep-v1", lock_rev=1)
        by_id = {r.lot_id: r for r in res.ranked_lots}
        self.assertEqual(by_id["BV-ACT"].ranking_weight, 1.0)
        self.assertEqual(by_id["BV-MASK"].ranking_weight, 0.0)
        self.assertEqual(by_id["BV-MASK"].score_fp, 0)
        self.assertAlmostEqual(res.total_salvage_cny, 84000.0, places=6)

    def test_mixed_rule_version_partials_rejected(self) -> None:
        f_v1 = ScaledLotFeature("BV-1", "华东", "S1", "dep-v1", 1, 60000.0, 24, 2, 32.0, 120000.0, 0.0, 0.7, 0.1, 80000.0)
        f_v2 = ScaledLotFeature("BV-2", "华东", "S2", "dep-v2", 1, 60000.0, 24, 2, 32.0, 120000.0, 0.0, 0.6, 0.1, 70000.0)
        p1 = self.folder.fold_partial([f_v1], shard_tag="S1")
        p2 = self.folder.fold_partial([f_v2], shard_tag="S2")
        with self.assertRaises(ShardRuleMismatchError):
            self.folder.merge_partials([p1, p2], rule_version="dep-v1", lock_rev=1)

    def test_empty_partials_merge_cleanly(self) -> None:
        p_empty = self.folder.fold_partial([], shard_tag="EMPTY")
        res = self.folder.merge_partials([p_empty], rule_version="dep-v1", lock_rev=1)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.total_salvage_fp, 0)
        self.assertEqual(res.ranked_lots, ())

    def test_decimal_quantized_sum_eliminates_float_drift(self) -> None:
        lots = [
            AuctionLotRecord(f"BV-{i}", "华东", f"S{i % 3}", 2, 31.5, 45000.0 + i * 111.11, 20, 100000.33, self.cutoff - i, "ACTIVE")
            for i in range(12)
        ]
        ing = self.ingestor.ingest(lots, self.cutoff)
        sc = self.scaler.scale_lots(ing.slots, self.rule)
        fwd = self.folder.fold_all(sc.features, rule_version="dep-v1", lock_rev=1)
        rev = self.folder.fold_all(tuple(reversed(sc.features)), rule_version="dep-v1", lock_rev=1)
        self.assertEqual(fwd.total_salvage_fp, rev.total_salvage_fp)
        self.assertEqual(fwd.digest_sha256, rev.digest_sha256)
