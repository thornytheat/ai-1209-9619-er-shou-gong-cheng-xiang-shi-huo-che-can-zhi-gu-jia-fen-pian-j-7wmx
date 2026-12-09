"""Integration tests for coordinator, CLI commands, and ThreadingHTTPServer API."""

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.cli import main as cli_main
from boxvan_salvage_eval.coordinator import SalvageEvaluationCoordinator
from boxvan_salvage_eval.http_api import SalvageHttpRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    """Tests for CLI entrypoints and standard-library HTTP routes."""

    def test_http_router_healthz_routes_and_404(self) -> None:
        coord = SalvageEvaluationCoordinator(":memory:")
        try:
            router = SalvageHttpRouter(coord)
            st, body = router.dispatch("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(body["status"], "ok")

            st_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {item["path"] for item in body_r["routes"]}
            self.assertIn("/api/lots/evaluate", paths)
            self.assertIn("/api/rules/rollback", paths)

            st_404, body_404 = router.dispatch("GET", "/nonexistent")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "not_found")
        finally:
            coord.close()

    def test_http_evaluate_and_parity_endpoints(self) -> None:
        coord = SalvageEvaluationCoordinator(":memory:")
        try:
            router = SalvageHttpRouter(coord)
            payload = {
                "valuation_cutoff_ts": 1_800_000_000,
                "idempotency_key": "http-test-1",
                "lots": [
                    {"lot_id": "BV-1", "region_code": "华东", "shard_id": "S1", "axle_count": 2, "box_volume_m3": 32, "odometer_km": 68000, "age_months": 24, "reserve_price_cny": 120000, "auction_ts": 1_750_000_000},
                    {"lot_id": "BV-2", "region_code": "华北", "shard_id": "S2", "axle_count": 3, "box_volume_m3": 42, "odometer_km": 95000, "age_months": 30, "reserve_price_cny": 155000, "auction_ts": 1_750_000_010},
                    {"lot_id": "BV-PAD", "region_code": "华南", "shard_id": "S3", "axle_count": 2, "box_volume_m3": 30, "odometer_km": None, "age_months": 24, "reserve_price_cny": 0, "auction_ts": 1_750_000_020, "slot_status": "UNSOLD_PAD"},
                ],
            }
            st_eval, res_eval = router.dispatch("POST", "/api/lots/evaluate", json.dumps(payload).encode("utf-8"))
            self.assertEqual(st_eval, 200)
            self.assertEqual(res_eval["active_count"], 2)
            self.assertEqual(res_eval["masked_count"], 1)

            st_par, res_par = router.dispatch("POST", "/api/parity/verify", json.dumps(payload).encode("utf-8"))
            self.assertEqual(st_par, 200)
            self.assertTrue(res_par["passed"])
        finally:
            coord.close()

    def test_http_rule_rollback_and_conflict_status(self) -> None:
        coord = SalvageEvaluationCoordinator(":memory:")
        try:
            rule_v2 = DepreciationRule("dep-v2", 0.65, 0.0022, 0.0075, 3.5, 2.5, 0.04, 0.02)
            rev2 = coord.publish_rule(rule_v2, expected_lock_rev=1)
            router = SalvageHttpRouter(coord)

            st_rules, rules_body = router.dispatch("GET", "/api/rules")
            self.assertEqual(st_rules, 200)
            self.assertEqual(rules_body["active_version"], "dep-v2")

            st_conflict, _ = router.dispatch(
                "POST",
                "/api/rules/rollback",
                json.dumps({"target_version": "dep-v1", "expected_lock_rev": rev2 - 1}).encode("utf-8"),
            )
            self.assertEqual(st_conflict, 409)

            st_ok, rb_body = router.dispatch(
                "POST",
                "/api/rules/rollback",
                json.dumps({"target_version": "dep-v1", "expected_lock_rev": rev2}).encode("utf-8"),
            )
            self.assertEqual(st_ok, 200)
            self.assertEqual(rb_body["active_version"], "dep-v1")
        finally:
            coord.close()

    def test_ephemeral_threading_http_server_smoke(self) -> None:
        server, coord, _ = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_and_fault_replay_commands(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["demo_status"], "ok")
        self.assertTrue(demo_out["parity"]["passed"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_out = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_out["all_passed"])

    def test_cli_bench_command_outputs_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "120", "--chunk-size", "30"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["items_processed"], 120)
        self.assertGreater(out["items_per_sec"], 0.0)
