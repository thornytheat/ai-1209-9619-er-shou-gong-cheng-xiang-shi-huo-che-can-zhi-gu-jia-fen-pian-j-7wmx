"""Command-line entry point for demo, O(N) bench, fault-replay, and HTTP server."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.coordinator import SalvageEvaluationCoordinator
from boxvan_salvage_eval.fleet_lot_ingest.contracts import AuctionLotRecord
from boxvan_salvage_eval.http_api import create_http_server
from boxvan_salvage_eval.lot_parity_bench.service import LotParityBenchRunner


def run_demo_workflow(db_path: str = ":memory:") -> Dict[str, Any]:
    """Execute a complete box-van valuation, parity, and rollback demonstration."""
    coord = SalvageEvaluationCoordinator(db_path=db_path)
    runner = LotParityBenchRunner()
    try:
        cutoff = 1_750_000_500
        lots = [
            AuctionLotRecord("BV-NB-01", "华东-宁波", "SHARD_EC_1", 2, 32.0, 92000.0, 24, 128000.0, cutoff - 120, "ACTIVE"),
            AuctionLotRecord("BV-NB-02", "华东-宁波", "SHARD_EC_1", 3, 44.0, 148000.0, 36, 172000.0, cutoff - 90, "ACTIVE"),
            AuctionLotRecord("BV-CZ-01", "华北-沧州", "SHARD_NC_1", 2, 28.0, 64000.0, 18, 112000.0, cutoff - 60, "ACTIVE"),
            AuctionLotRecord("BV-PAD-01", "华北-沧州", "SHARD_NC_1", 2, 28.0, None, 20, 0.0, cutoff - 40, "UNSOLD_PAD"),
            AuctionLotRecord("BV-TAMPER-01", "华南-佛山", "SHARD_SC_1", 2, 30.0, 1800.0, 36, 118000.0, cutoff - 20, "ACTIVE"),
            AuctionLotRecord("BV-FUTURE-01", "华南-佛山", "SHARD_SC_1", 2, 30.0, 45000.0, 15, 115000.0, cutoff + 300, "ACTIVE"),
        ]
        eval_v1 = coord.evaluate_lots(lots, valuation_cutoff_ts=cutoff, idempotency_key="demo-eval-v1")
        rule_v2 = DepreciationRule("dep-v2", 0.66, 0.0024, 0.008, 3.2, 2.0, 0.035, 0.025)
        rev2 = coord.publish_rule(rule_v2, expected_lock_rev=eval_v1["ledger_write"]["lock_rev"])
        eval_v2 = coord.evaluate_lots(lots, valuation_cutoff_ts=cutoff, idempotency_key="demo-eval-v2")
        rb = coord.rollback_rule("dep-v1", expected_lock_rev=eval_v2["ledger_write"]["lock_rev"])

        rule_v1 = coord.get_active_rule()
        parity = runner.verify_order_and_batch_parity(lots, rule=rule_v1, valuation_cutoff_ts=cutoff)
        return {
            "demo_status": "ok",
            "eval_v1_total_salvage_cny": eval_v1["total_salvage_cny"],
            "eval_v1_digest": eval_v1["digest_sha256"],
            "published_v2_rev": rev2,
            "eval_v2_total_salvage_cny": eval_v2["total_salvage_cny"],
            "rollback": rb,
            "parity": asdict(parity),
        }
    finally:
        coord.close()


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(prog="boxvan-eval", description="Used box-van truck salvage evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end valuation and rollback demo")
    p_demo.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    p_bench = sub.add_parser("bench", help="Run O(N) tracemalloc throughput benchmark")
    p_bench.add_argument("--items", type=int, default=400, help="Number of synthetic lots")
    p_bench.add_argument("--chunk-size", type=int, default=64, help="Streaming chunk size")

    sub.add_parser("fault-replay", help="Replay lock conflict, retraction, rollback, and skew faults")

    p_serve = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument(
        "--db-path",
        default=os.environ.get("BOXVAN_DB_PATH", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_workflow(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        runner = LotParityBenchRunner()
        report = runner.run_memory_and_throughput_bench(num_items=args.items, chunk_size=args.chunk_size)
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return 0

    if args.command == "fault-replay":
        runner = LotParityBenchRunner()
        report = runner.run_fault_replay()
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "serve":
        server, coord, _ = create_http_server(host=args.host, port=args.port, db_path=args.db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
