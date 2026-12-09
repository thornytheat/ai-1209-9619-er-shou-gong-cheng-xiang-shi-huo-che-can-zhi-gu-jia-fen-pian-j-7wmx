"""Acceptance tests for the split-batch session guarantees described in the task brief.

Covers:
* interruption -> restart -> resume without rerunning committed batches;
* ledger rows and depreciation progress taking effect exactly once on retry;
* out-of-order split batches matching the same-version whole batch (values + ranking);
* concurrent rule-version switches pinning one version per batch;
* system admission adjudication with coverage manifest;
* 10k single-core time / peak-memory ratios within 2x of the whole batch;
* CLI `run`/`fuzz`/`split-bench` and HTTP session routes.
"""

import io
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.auction_wal_db.service import AuctionWalLedger
from boxvan_salvage_eval.batch_session import (
    AdmissionPolicy,
    BatchSessionEngine,
    run_acceptance_scenario,
    run_fuzz_trials,
    run_split_vs_whole_benchmark,
)
from boxvan_salvage_eval.batch_session.contracts import SessionNotCompleteError
from boxvan_salvage_eval.cli import main as cli_main
from boxvan_salvage_eval.coordinator import SalvageEvaluationCoordinator
from boxvan_salvage_eval.fleet_lot_ingest.contracts import AuctionLotRecord
from boxvan_salvage_eval.http_api import SalvageHttpRouter
from boxvan_salvage_eval.lot_parity_bench.service import LotParityBenchRunner

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
CUTOFF = 1_900_000_000
RULE_V1 = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)
RULE_V2 = DepreciationRule("dep-v2", 0.68, 0.0022, 0.0075, 3.5, 2.5, 0.04, 0.02)


def make_lots(n: int = 120, seed: int = 2611):
    return list(LotParityBenchRunner().generate_synthetic_lots(num_items=n, seed=seed))


def shuffled_chunks(lots, k, seed):
    rng = random.Random(seed)
    order = list(range(len(lots)))
    rng.shuffle(order)
    size = (len(lots) + k - 1) // k
    return [order[i : i + size] for i in range(0, len(lots), size)]


def make_lot(lot_id, region, shard, axle, volume, odo, age, reserve, ts, status="ACTIVE"):
    return AuctionLotRecord(
        lot_id=lot_id, region_code=region, shard_id=shard, axle_count=axle,
        box_volume_m3=volume, odometer_km=odo, age_months=age,
        reserve_price_cny=reserve, auction_ts=ts, slot_status=status,
    )


class TestSplitBatchParity(unittest.TestCase):
    """乱序分批齐批后与同版整批的残值/排序/摘要严格一致。"""

    def test_out_of_order_split_session_matches_whole_batch(self):
        lots = make_lots(160, seed=101)
        regions = sorted({lot.region_code for lot in lots})
        chunks = shuffled_chunks(lots, 7, seed=202)

        ledger = AuctionWalLedger(":memory:")
        try:
            ledger.seed_default_rule(RULE_V1)
            engine = BatchSessionEngine(ledger)
            engine.create_session(
                "PARITY", CUTOFF, expected_regions=regions,
                policy=AdmissionPolicy(expected_regions=regions), pin_scope="session",
            )
            for i, chunk in enumerate(chunks):
                engine.submit_batch("PARITY", [lots[j] for j in chunk], batch_id=f"B{i}")
            report = engine.finalize_session("PARITY")

            reference = engine._run_full_pipeline(lots, CUTOFF, RULE_V1, 1)
            ref_fold = reference["fold"]

            self.assertEqual(report.digest_sha256, ref_fold.digest_sha256)
            ref_fp = {r.lot_id: (r.score_fp, r.weight_fp) for r in ref_fold.ranked_lots if r.mask == 1}
            got_fp = {
                r["lot_id"]: (r["score_fp"], r["weight_fp"])
                for r in report.ranked_lots if r["mask"] == 1
            }
            self.assertEqual(got_fp, ref_fp)

            ref_order = [
                r.lot_id for r in sorted(
                    (r for r in ref_fold.ranked_lots if r.mask == 1),
                    key=lambda r: (-r.ranking_weight, r.region_code, r.shard_id, r.lot_id),
                )
            ]
            got_order = [
                r["lot_id"] for r in sorted(
                    (r for r in report.ranked_lots if r["mask"] == 1),
                    key=lambda r: (-float(r["ranking_weight"]), r["region_code"], r["shard_id"], r["lot_id"]),
                )
            ]
            self.assertEqual(got_order, ref_order)
            for a, b in zip(report.step_update["updated_params"], reference["step"].updated_params):
                self.assertAlmostEqual(a, b, places=14)
        finally:
            ledger.close()

    def test_benchmark_reports_within_two_x_at_10k(self):
        report = run_split_vs_whole_benchmark(items=10_000, split_batches=32)
        self.assertTrue(report.digest_matches)
        self.assertTrue(report.fp_maps_match)
        self.assertTrue(report.ranking_order_matches)
        self.assertTrue(report.step_params_match)
        self.assertLessEqual(report.time_ratio, 2.0, msg=f"time ratio {report.time_ratio}")
        self.assertLessEqual(report.memory_ratio, 2.0, msg=f"memory ratio {report.memory_ratio}")
        self.assertTrue(report.passed)


class TestInterruptedRestartExactlyOnce(unittest.TestCase):
    """中断重启后已入账报价不重跑，台账与折旧进度各只生效一次。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "session.sqlite3")
        self.lots = make_lots(120, seed=303)
        self.regions = sorted({lot.region_code for lot in self.lots})
        self.chunks = shuffled_chunks(self.lots, 6, seed=404)
        self.session_id = "RESUME"

    def tearDown(self):
        self.tmp.cleanup()

    def _engine(self):
        ledger = AuctionWalLedger(db_path=self.db_path)
        return ledger, BatchSessionEngine(ledger)

    def test_crash_resume_retry_and_repeat_finalize_are_idempotent(self):
        # Process #1: seed, create session, deliver half the batches, then "crash".
        ledger1, engine1 = self._engine()
        rev = ledger1.seed_default_rule(RULE_V1)
        self.assertEqual(rev, 1)
        engine1.create_session(
            self.session_id, CUTOFF, expected_regions=self.regions,
            policy=AdmissionPolicy(expected_regions=self.regions, ledger_before_coverage=True),
        )
        crash_at = 3
        for i in range(crash_at):
            receipt = engine1.submit_batch(
                self.session_id, [self.lots[j] for j in self.chunks[i]], batch_id=f"F-{i:03d}"
            )
            self.assertFalse(receipt.replay)
        rows_at_crash = ledger1.session_ledger_stats(self.session_id)
        self.assertGreater(rows_at_crash["ledger_rows"], 0)
        ledger1.close()

        # Process #2: fresh connection/engine against the same WAL file = restart.
        ledger2, engine2 = self._engine()
        try:
            resume = engine2.resume_session(self.session_id)
            self.assertEqual(resume.batch_count, crash_at)
            self.assertEqual(resume.committed_batch_ids, ("F-000", "F-001", "F-002"))

            # Re-drive the committed batches with the same stable ids -> replay, no writes.
            rows_before = ledger2.session_ledger_stats(self.session_id)["ledger_rows"]
            for i in range(crash_at):
                replay = engine2.submit_batch(
                    self.session_id, [self.lots[j] for j in self.chunks[i]], batch_id=f"F-{i:03d}"
                )
                self.assertTrue(replay.replay)
            rows_after_retry = ledger2.session_ledger_stats(self.session_id)["ledger_rows"]
            self.assertEqual(rows_before, rows_after_retry)

            # Deliver the rest and finalize (齐批).
            for i in range(crash_at, len(self.chunks)):
                engine2.submit_batch(
                    self.session_id, [self.lots[j] for j in self.chunks[i]], batch_id=f"F-{i:03d}"
                )
            final = engine2.finalize_session(self.session_id)
            self.assertFalse(final.replayed)
            active = final.active_count

            progress = ledger2.get_session_progress(self.session_id)
            signature = (
                int(progress["step_count"]),
                tuple(json.loads(str(progress["params_json"]))),
                str(progress["digest_sha256"]),
            )
            self.assertEqual(int(progress["step_count"]), 1)
            self.assertEqual(int(progress["applied_lot_count"]), active)

            stats = ledger2.session_ledger_stats(self.session_id)
            self.assertEqual(stats["duplicate_lot_groups"], 0)
            self.assertEqual(stats["distinct_lots"], active)
            self.assertEqual(stats["ledger_rows"], active)

            # Repeated finalize/resume in the same process must replay unchanged.
            final_again = engine2.finalize_session(self.session_id)
            resume_again = engine2.resume_session(self.session_id)
            progress2 = ledger2.get_session_progress(self.session_id)
            signature2 = (
                int(progress2["step_count"]),
                tuple(json.loads(str(progress2["params_json"]))),
                str(progress2["digest_sha256"]),
            )
            self.assertTrue(final_again.replayed)
            self.assertTrue(resume_again.replayed_finalization)
            self.assertEqual(signature, signature2)
        finally:
            ledger2.close()

        # Process #3: yet another restart; finalize is still a replay and counts stable.
        ledger3, engine3 = self._engine()
        try:
            third = engine3.finalize_session(self.session_id)
            stats3 = ledger3.session_ledger_stats(self.session_id)
            self.assertTrue(third.replayed)
            self.assertEqual(stats3["ledger_rows"], active)
            self.assertEqual(stats3["duplicate_lot_groups"], 0)
            progress3 = ledger3.get_session_progress(self.session_id)
            self.assertEqual(int(progress3["step_count"]), 1)
        finally:
            ledger3.close()

    def test_coordinator_same_key_retry_does_not_reapply_step(self):
        coord = SalvageEvaluationCoordinator(":memory:")
        try:
            lots = [
                make_lot("BV-1", "华东-宁波", "S1", 2, 32.0, 60000.0, 24, 120000.0, CUTOFF - 10),
                make_lot("BV-2", "华北-沧州", "S2", 3, 44.0, 95000.0, 36, 160000.0, CUTOFF - 5),
            ]
            r1 = coord.evaluate_lots(lots, CUTOFF, idempotency_key="coord-retry")
            r2 = coord.evaluate_lots(lots, CUTOFF, idempotency_key="coord-retry")
            self.assertFalse(r1["ledger_write"]["idempotent_replay"])
            self.assertTrue(r2["ledger_write"]["idempotent_replay"])
            rows = coord._ledger._conn.execute(
                "SELECT COUNT(*) AS c FROM lot_ledger WHERE idempotency_key = ?",
                ("coord-retry",),
            ).fetchone()
            self.assertEqual(int(rows["c"]), r1["active_count"])
            ckpt = coord._ledger.get_active_checkpoint("primary-accum")
            self.assertIsNotNone(ckpt)
            self.assertEqual(ckpt.step_count, 1)
            self.assertEqual(tuple(ckpt.grad_vector), tuple(r1["step_update"]["updated_params"]))
            self.assertEqual(r2["step_update"]["step_index"], 1)
        finally:
            coord.close()


class TestAdmissionAdjudication(unittest.TestCase):
    """哪些报价能进台账由系统按片区覆盖策略裁决。"""

    def test_strict_policy_holds_missing_region_quotes_until_complete(self):
        tmp = tempfile.TemporaryDirectory()
        db_path = str(Path(tmp.name) / "adm.sqlite3")
        lots = make_lots(100, seed=505)
        regions = sorted({lot.region_code for lot in lots})
        by_region = {}
        for lot in lots:
            by_region.setdefault(lot.region_code, []).append(lot)

        ledger = AuctionWalLedger(db_path=db_path)
        try:
            ledger.seed_default_rule(RULE_V1)
            engine = BatchSessionEngine(ledger)
            sid = "ADM"
            engine.create_session(
                sid, CUTOFF, expected_regions=regions,
                policy=AdmissionPolicy(expected_regions=regions, ledger_before_coverage=False),
            )
            first_region = regions[0]
            receipt = engine.submit_batch(sid, by_region[first_region], batch_id="R0")
            self.assertGreater(receipt.held_count, 0)
            self.assertEqual(receipt.admitted_count, 0)
            self.assertEqual(len(receipt.coverage.missing_regions), len(regions) - 1)
            self.assertEqual(ledger.session_ledger_stats(sid)["ledger_rows"], 0)

            with self.assertRaises(SessionNotCompleteError):
                engine.finalize_session(sid)

            for idx, region in enumerate(regions[1:], start=1):
                engine.submit_batch(sid, by_region[region], batch_id=f"R{idx}")
            final = engine.finalize_session(sid)
            self.assertEqual(final.admission_counts.get("ADMITTED"), final.active_count)
            stats = ledger.session_ledger_stats(sid)
            self.assertEqual(stats["ledger_rows"], final.active_count)

            reference = engine._run_full_pipeline(lots, CUTOFF, RULE_V1, 1)
            self.assertEqual(final.digest_sha256, reference["fold"].digest_sha256)
        finally:
            ledger.close()
            tmp.cleanup()

    def test_permissive_policy_admits_valid_and_masks_invalid(self):
        ledger = AuctionWalLedger(":memory:")
        try:
            ledger.seed_default_rule(RULE_V1)
            engine = BatchSessionEngine(ledger)
            engine.create_session("ADMISSIVE", CUTOFF)
            lots = [
                make_lot("OK-1", "华东", "S1", 2, 32.0, 60000.0, 24, 120000.0, CUTOFF - 10),
                make_lot("PAD-1", "华东", "S1", 2, 32.0, None, 24, 0.0, CUTOFF - 5, "UNSOLD_PAD"),
                make_lot("FUT-1", "华北", "S2", 2, 30.0, 80000.0, 24, 120000.0, CUTOFF + 60),
            ]
            receipt = engine.submit_batch("ADMISSIVE", lots, batch_id="B1")
            self.assertEqual(receipt.admitted_count, 1)
            self.assertEqual(receipt.masked_count, 1)
            self.assertEqual(receipt.quarantined_count, 1)
            by_decision = {d.lot_id: d for d in receipt.decisions}
            self.assertEqual(by_decision["OK-1"].admission_status, "ADMITTED")
            self.assertEqual(by_decision["PAD-1"].admission_status, "MASKED")
            self.assertEqual(by_decision["FUT-1"].admission_status, "QUARANTINED")
            stats = ledger.session_ledger_stats("ADMISSIVE")
            self.assertEqual(stats["ledger_rows"], 1)
            # Stable quote equals the whole-batch fixed-point score.
            final = engine.finalize_session("ADMISSIVE")
            by_id = {r["lot_id"]: r for r in final.ranked_lots}
            self.assertEqual(by_id["OK-1"]["score_fp"], by_decision["OK-1"].score_fp)
        finally:
            ledger.close()


class TestConcurrentVersionPinning(unittest.TestCase):
    """撞上并发换版时，同批入账的报价只认一版折旧规则。"""

    def test_waves_across_publish_pin_single_version_per_batch(self):
        tmp = tempfile.TemporaryDirectory()
        db_path = str(Path(tmp.name) / "ver.sqlite3")
        lots = make_lots(180, seed=606)
        chunks = shuffled_chunks(lots, 6, seed=707)

        ledger = AuctionWalLedger(db_path=db_path)
        try:
            ledger.seed_default_rule(RULE_V1)
            engine = BatchSessionEngine(ledger)
            sid = "VER"
            engine.create_session(sid, CUTOFF, pin_scope="batch")

            for i in range(3):
                engine.submit_batch(sid, [lots[j] for j in chunks[i]], batch_id=f"W1-{i}")
            _active, rev = ledger.get_active_rule()
            new_rev = ledger.publish_rule(RULE_V2, expected_lock_rev=rev)
            self.assertEqual(new_rev, rev + 1)
            for i in range(3, 6):
                engine.submit_batch(sid, [lots[j] for j in chunks[i]], batch_id=f"W2-{i}")

            batches = ledger.list_session_batches(sid)
            self.assertEqual(len(batches), 6)
            for batch in batches:
                rows = [r for r in ledger.load_session_lot_rows(sid) if r["batch_id"] == batch["batch_id"]]
                versions = {str(batch["rule_version"])} | {str(r["rule_version"]) for r in rows}
                self.assertEqual(len(versions), 1, msg=f"mixed versions in {batch['batch_id']}: {versions}")
                # Stored quotes were actually computed under the pinned rule snapshot.
                rule = ledger.get_rule(str(batch["rule_version"]))
                recs = [
                    AuctionLotRecord(**json.loads(str(r["raw_json"]))) for r in rows
                ]
                pipe = engine._run_full_pipeline(recs, CUTOFF, rule, int(batch["lock_rev"]))
                recomputed = {r.lot_id: r.score_fp for r in pipe["fold"].ranked_lots if r.mask == 1}
                stored = {str(r["lot_id"]): int(r["quote_score_fp"]) for r in rows if int(r["mask"]) == 1}
                self.assertEqual(recomputed, stored, msg=f"rule mismatch for batch {batch['batch_id']}")

            versions_by_batch = {b["batch_id"]: b["rule_version"] for b in batches}
            self.assertTrue(all(versions_by_batch[f"W1-{i}"] == "dep-v1" for i in range(3)))
            self.assertTrue(all(versions_by_batch[f"W2-{i}"] == "dep-v2" for i in range(3, 6)))
        finally:
            ledger.close()
            tmp.cleanup()

    def test_threaded_parallel_batch_commits_are_consistent(self):
        tmp = tempfile.TemporaryDirectory()
        db_path = str(Path(tmp.name) / "thr.sqlite3")
        lots = make_lots(90, seed=808)
        chunks = shuffled_chunks(lots, 6, seed=909)

        setup = AuctionWalLedger(db_path=db_path)
        try:
            setup.seed_default_rule(RULE_V1)
            setup_engine = BatchSessionEngine(setup)
            setup_engine.create_session("THR", CUTOFF, pin_scope="batch")
        finally:
            setup.close()

        errors: list[str] = []

        def worker(batch_ids, idxs):
            w_ledger = AuctionWalLedger(db_path=db_path)
            try:
                w_engine = BatchSessionEngine(w_ledger)
                for bid, ci in zip(batch_ids, idxs):
                    w_engine.submit_batch(
                        "THR", [lots[j] for j in chunks[ci]], batch_id=bid
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
            finally:
                w_ledger.close()

        threads = [
            threading.Thread(target=worker, args=(("T0", "T1"), (0, 1))),
            threading.Thread(target=worker, args=(("T2", "T3"), (2, 3))),
            threading.Thread(target=worker, args=(("T4", "T5"), (4, 5))),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        checker = AuctionWalLedger(db_path=db_path)
        try:
            batches = checker.list_session_batches("THR")
            self.assertEqual(len(batches), 6)
            for batch in batches:
                rows = [r for r in checker.load_session_lot_rows("THR") if r["batch_id"] == batch["batch_id"]]
                versions = {str(batch["rule_version"]) for r in rows} | {str(batch["rule_version"])}
                self.assertEqual(versions, {"dep-v1"})
            stats = checker.session_ledger_stats("THR")
            self.assertEqual(stats["duplicate_lot_groups"], 0)
        finally:
            checker.close()
            tmp.cleanup()


class TestScenarioAndInterfaces(unittest.TestCase):
    """The bundled narrative scenario, fuzz, CLI, and HTTP surface stay green."""

    def test_acceptance_scenario_report_all_checks_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "scenario.sqlite3")
            report = run_acceptance_scenario(
                items=80, split_batches=4, bench_items=1000, seed=2611, db_path=db_path
            )
            self.assertTrue(report.ok, msg=json.dumps(report.checks, indent=2))
            failed = [name for name, ok in report.checks.items() if not ok]
            self.assertEqual(failed, [])
            self.assertIsNotNone(report.perf)
            self.assertLessEqual(report.perf.time_ratio, 2.0)
            self.assertLessEqual(report.perf.memory_ratio, 2.0)

    def test_cli_run_fuzz_and_split_bench(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "cli.sqlite3")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "run", "--items", "60", "--split-batches", "4",
                    "--bench-items", "600", "--db-path", db_path,
                ])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertTrue(all(out["checks"].values()))

            buf_fuzz = io.StringIO()
            with redirect_stdout(buf_fuzz):
                rc_fuzz = cli_main(["fuzz", "--trials", "3", "--items", "50"])
            self.assertEqual(rc_fuzz, 0)
            self.assertTrue(json.loads(buf_fuzz.getvalue())["all_passed"])

            buf_bench = io.StringIO()
            with redirect_stdout(buf_bench):
                rc_bench = cli_main(["split-bench", "--items", "800", "--split-batches", "8"])
            self.assertEqual(rc_bench, 0)
            bench_out = json.loads(buf_bench.getvalue())
            self.assertTrue(bench_out["passed"])
            self.assertLessEqual(bench_out["time_ratio"], 2.0)

    def test_cli_run_subprocess_real_restart_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "sub.sqlite3")
            env = dict(os.environ, PYTHONPATH=str(SRC_DIR))
            proc = subprocess.run(
                [sys.executable, "-m", "boxvan_salvage_eval.cli", "run",
                 "--items", "48", "--split-batches", "4", "--bench-items", "0",
                 "--db-path", db_path],
                cwd=str(Path(__file__).resolve().parents[1]),
                env=env, capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:])
            out = json.loads(proc.stdout)
            self.assertTrue(out["ok"])

    def test_http_session_routes(self):
        coord = SalvageEvaluationCoordinator(":memory:")
        try:
            router = SalvageHttpRouter(coord)

            def post(path, payload):
                return router.dispatch("POST", path, json.dumps(payload).encode("utf-8"))

            st, body = post("/api/sessions/create", {
                "session_id": "HTTP-T", "valuation_cutoff_ts": CUTOFF,
                "expected_regions": ["华东", "华北"],
                "policy": {"ledger_before_coverage": False},
            })
            self.assertEqual(st, 200)
            self.assertEqual(body["rule_version"], "dep-v1")

            lots_ec = [make_lot("H1", "华东", "S1", 2, 32.0, 60000.0, 24, 120000.0, CUTOFF - 1)]
            st, body = post("/api/sessions/submit", {"session_id": "HTTP-T", "batch_id": "E1", "lots": [
                _lot_dict(lots_ec[0])
            ]})
            self.assertEqual(st, 200)
            self.assertEqual(body["held_count"], 1)

            st, body = post("/api/sessions/finalize", {"session_id": "HTTP-T"})
            self.assertEqual(st, 409)
            self.assertEqual(body["error"], "session_coverage_incomplete")

            lots_nc = [make_lot("H2", "华北", "S2", 2, 30.0, 70000.0, 18, 110000.0, CUTOFF - 1)]
            st, body = post("/api/sessions/submit", {"session_id": "HTTP-T", "batch_id": "N1", "lots": [
                _lot_dict(lots_nc[0])
            ]})
            self.assertEqual(st, 200)
            self.assertTrue(body["coverage"]["complete"])

            st, final = post("/api/sessions/finalize", {"session_id": "HTTP-T"})
            self.assertEqual(st, 200)
            self.assertEqual(final["active_count"], 2)

            st, replay = post("/api/sessions/finalize", {"session_id": "HTTP-T"})
            self.assertEqual(st, 200)
            self.assertTrue(replay["replayed"])

            st, resume = post("/api/sessions/resume", {"session_id": "HTTP-T"})
            self.assertEqual(st, 200)
            self.assertTrue(resume["replayed_finalization"])

            st, missing = post("/api/sessions/resume", {"session_id": "NOPE"})
            self.assertEqual(st, 404)
        finally:
            coord.close()


def _lot_dict(lot):
    return {
        "lot_id": lot.lot_id,
        "region_code": lot.region_code,
        "shard_id": lot.shard_id,
        "axle_count": lot.axle_count,
        "box_volume_m3": lot.box_volume_m3,
        "odometer_km": lot.odometer_km,
        "age_months": lot.age_months,
        "reserve_price_cny": lot.reserve_price_cny,
        "auction_ts": lot.auction_ts,
        "slot_status": lot.slot_status,
    }


if __name__ == "__main__":
    unittest.main()
