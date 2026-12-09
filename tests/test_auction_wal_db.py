"""Unit tests for SQLite WAL rule ledger, optimistic locking, retraction, and rollback."""

import tempfile
import unittest
from pathlib import Path

from boxvan_salvage_eval.auction_wal_db import (
    AuctionWalLedger,
    DepreciationRule,
    InvalidRuleError,
    LedgerEntry,
    OptimisticLockError,
    RuleNotFoundError,
)


class TestAuctionWalDb(unittest.TestCase):
    """Tests for AuctionWalLedger concurrency and persistence invariants."""

    def setUp(self) -> None:
        self.rule_v1 = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)
        self.rule_v2 = DepreciationRule("dep-v2", 0.68, 0.0022, 0.0075, 3.5, 2.5, 0.04, 0.02)

    def test_wal_mode_enabled_on_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "auction.sqlite3")
            ledger = AuctionWalLedger(db_path=db_path)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
                rev = ledger.seed_default_rule(self.rule_v1)
                self.assertEqual(rev, 1)
                active, lock_rev = ledger.get_active_rule()
                self.assertEqual(active.version_id, "dep-v1")
                self.assertEqual(lock_rev, 1)
            finally:
                ledger.close()

    def test_optimistic_lock_conflict_and_idempotent_replay(self) -> None:
        ledger = AuctionWalLedger(":memory:")
        try:
            rev = ledger.seed_default_rule(self.rule_v1)
            entries = [
                LedgerEntry("BV-01", "华东-宁波", 85000_000000000, 500_000000, "hash1"),
                LedgerEntry("BV-02", "华东-宁波", 95000_000000000, 500_000000, "hash1"),
            ]
            w1 = ledger.record_lot_evaluations("idem-001", "SHARD_EC", "dep-v1", rev, entries)
            self.assertFalse(w1.idempotent_replay)
            self.assertEqual(w1.lock_rev, 2)

            # Idempotent retry with same key succeeds without incrementing lock_rev or duplicating rows
            w2 = ledger.record_lot_evaluations("idem-001", "SHARD_EC", "dep-v1", rev, entries)
            self.assertTrue(w2.idempotent_replay)
            self.assertEqual(w2.lock_rev, 2)

            # Stale lock_rev on a new idempotency key raises OptimisticLockError
            with self.assertRaises(OptimisticLockError):
                ledger.record_lot_evaluations("idem-002", "SHARD_EC", "dep-v1", rev, entries)
        finally:
            ledger.close()

    def test_late_shard_retraction_updates_ledger(self) -> None:
        ledger = AuctionWalLedger(":memory:")
        try:
            rev = ledger.seed_default_rule(self.rule_v1)
            e1 = [LedgerEntry("BV-A1", "华东", 70000_000000000, 500_000000, "ha")]
            e2 = [LedgerEntry("BV-B1", "华北", 90000_000000000, 500_000000, "hb")]
            w1 = ledger.record_lot_evaluations("idem-a", "SHARD_A", "dep-v1", rev, e1)
            w2 = ledger.record_lot_evaluations("idem-b", "SHARD_B", "dep-v1", w1.lock_rev, e2)

            retract = ledger.retract_shard("SHARD_A", expected_lock_rev=w2.lock_rev)
            self.assertEqual(retract.retracted_count, 1)
            self.assertEqual(retract.retracted_lot_ids, ("BV-A1",))

            summary = ledger.active_ledger_summary()
            self.assertEqual(summary.applied_count, 1)
            self.assertEqual(summary.retracted_count, 1)
            self.assertEqual(summary.total_score_fp, 90000_000000000)
        finally:
            ledger.close()

    def test_rule_rollback_isolates_stale_accumulator_state(self) -> None:
        ledger = AuctionWalLedger(":memory:")
        try:
            rev1 = ledger.seed_default_rule(self.rule_v1)
            rev2 = ledger.publish_rule(self.rule_v2, expected_lock_rev=rev1)
            ledger.save_checkpoint("ckpt-1", "dep-v2", rev2, 4, 1_000_000_000, (0.68, 0.0022, 0.0075))
            self.assertIsNotNone(ledger.get_active_checkpoint("ckpt-1"))

            rb = ledger.rollback_rule("dep-v1", expected_lock_rev=rev2)
            self.assertEqual(rb.previous_version, "dep-v2")
            self.assertEqual(rb.active_version, "dep-v1")
            self.assertEqual(rb.stale_checkpoints_marked, 1)
            self.assertIsNone(ledger.get_active_checkpoint("ckpt-1"))

            active, active_rev = ledger.get_active_rule()
            self.assertEqual(active.version_id, "dep-v1")
            self.assertEqual(active_rev, rb.lock_rev)
        finally:
            ledger.close()

    def test_rollback_unknown_version_raises_not_found(self) -> None:
        ledger = AuctionWalLedger(":memory:")
        try:
            rev = ledger.seed_default_rule(self.rule_v1)
            with self.assertRaises(RuleNotFoundError):
                ledger.rollback_rule("dep-missing", expected_lock_rev=rev)
        finally:
            ledger.close()

    def test_invalid_rule_validation_rejects_bad_bounds(self) -> None:
        bad_rule = DepreciationRule("dep-bad", 1.5, 0.001, 0.002, 3.0, 2.0, 0.01, 0.0)
        with self.assertRaises(InvalidRuleError):
            bad_rule.validate()
