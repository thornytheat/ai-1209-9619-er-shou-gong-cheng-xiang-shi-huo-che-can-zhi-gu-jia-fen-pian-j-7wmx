"""Unit tests for parity verification, O(N) tracemalloc bench, and fault replay."""

import unittest

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.fleet_lot_ingest import AuctionLotRecord
from boxvan_salvage_eval.lot_parity_bench import LotParityBenchRunner


class TestLotParityBench(unittest.TestCase):
    """Tests for LotParityBenchRunner verification and profiling probes."""

    def setUp(self) -> None:
        self.runner = LotParityBenchRunner()
        self.rule = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)

    def test_order_and_batch_parity_across_modes(self) -> None:
        lots = self.runner.generate_synthetic_lots(num_items=24, seed=101)
        report = self.runner.verify_order_and_batch_parity(
            lots=lots,
            rule=self.rule,
            valuation_cutoff_ts=1_900_000_000,
            micro_batch_size=5,
            shuffle_trials=4,
            seed=77,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_matched)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_param_diff, 1e-12)

    def test_parity_with_unsold_pads_and_future_cutoff_lots(self) -> None:
        cutoff = 1_750_000_050
        lots = [
            AuctionLotRecord("BV-1", "华东", "S1", 2, 32.0, 50000.0, 18, 110000.0, cutoff - 10, "ACTIVE"),
            AuctionLotRecord("BV-2", "华北", "S2", 3, 40.0, 88000.0, 28, 150000.0, cutoff - 5, "ACTIVE"),
            AuctionLotRecord("BV-PAD", "华南", "S3", 2, 30.0, None, 20, 0.0, cutoff - 2, "UNSOLD_PAD"),
            AuctionLotRecord("BV-FUT", "华南", "S3", 2, 30.0, 40000.0, 12, 120000.0, cutoff + 50, "ACTIVE"),
        ]
        report = self.runner.verify_order_and_batch_parity(
            lots=lots,
            rule=self.rule,
            valuation_cutoff_ts=cutoff,
            micro_batch_size=2,
            shuffle_trials=3,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.active_count, 2)
        self.assertEqual(report.masked_count, 1)
        self.assertEqual(report.quarantined_count, 1)

    def test_tracemalloc_bench_bounded_memory_growth(self) -> None:
        rep_small = self.runner.run_memory_and_throughput_bench(num_items=150, chunk_size=32)
        rep_large = self.runner.run_memory_and_throughput_bench(num_items=300, chunk_size=32)
        self.assertEqual(rep_small.items_processed, 150)
        self.assertEqual(rep_large.items_processed, 300)
        self.assertGreater(rep_large.items_per_sec, 0.0)
        self.assertGreater(rep_large.peak_memory_kb, 0.0)
        self.assertLess(rep_large.kb_per_1k_items, 6000.0)

    def test_fault_replay_all_scenarios_pass(self) -> None:
        rep = self.runner.run_fault_replay()
        self.assertTrue(rep.all_passed)
        self.assertTrue(rep.scenarios["optimistic_lock_conflict"])
        self.assertTrue(rep.scenarios["idempotent_replay"])
        self.assertTrue(rep.scenarios["late_shard_retraction"])
        self.assertTrue(rep.scenarios["rule_rollback_isolation"])
        self.assertTrue(rep.scenarios["future_auction_guard"])
        self.assertTrue(rep.scenarios["tampered_odometer_gate"])

    def test_synthetic_lot_generator_deterministic(self) -> None:
        a = self.runner.generate_synthetic_lots(num_items=10, seed=9619)
        b = self.runner.generate_synthetic_lots(num_items=10, seed=9619)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)

    def test_bench_digest_reproducible_across_runs(self) -> None:
        r1 = self.runner.run_memory_and_throughput_bench(num_items=120, chunk_size=24)
        r2 = self.runner.run_memory_and_throughput_bench(num_items=120, chunk_size=40)
        self.assertEqual(r1.digest_sha256, r2.digest_sha256)
