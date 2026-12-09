"""End-to-end acceptance scenario, split-vs-whole performance probe, and fuzzing.

The acceptance scenario replays the exact failure chain from the task brief against a
file-backed SQLite database:

1. split arrivals + mid-way interruption -> fresh engine on the same DB (restart);
2. re-drive committed batches (replay) and remaining batches -> 齐批 finalization;
3. assert ledger rows and depreciation progress take effect exactly once;
4. strict coverage admission policy holds missing-region quotes out of the ledger;
5. deterministic and threaded concurrent rule switches pin one version per batch;
6. out-of-order split result is parity with the same-version whole batch;
7. 10k single-core time and tracemalloc peak memory ratios stay within 2x.
"""

import gc
import json
import random
import tempfile
import threading
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.auction_wal_db.service import AuctionWalLedger
from boxvan_salvage_eval.depreciation_accum.service import DepreciationAccumulator
from boxvan_salvage_eval.fleet_lot_ingest.contracts import AuctionLotRecord
from boxvan_salvage_eval.fleet_lot_ingest.service import FleetLotIngestor
from boxvan_salvage_eval.lot_parity_bench.service import LotParityBenchRunner
from boxvan_salvage_eval.odometer_pad_mask.service import OdometerPadScaler
from boxvan_salvage_eval.salvage_shard_fold.service import SalvageShardFolder

from .contracts import AdmissionPolicy, SplitBatchBenchReport
from .engine import BatchSessionEngine


DEFAULT_RULE_V1 = DepreciationRule(
    "dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02
)
RULE_V2 = DepreciationRule("dep-v2", 0.68, 0.0022, 0.0075, 3.5, 2.5, 0.04, 0.02)
RULE_V3 = DepreciationRule("dep-v3", 0.64, 0.0026, 0.0082, 3.2, 2.0, 0.035, 0.025)

CUTOFF_TS = 1_900_000_000


@dataclass(frozen=True)
class FuzzReport:
    """Outcome of randomized split/order/retry/version fuzz trials."""

    all_passed: bool
    trials: int
    passed_trials: int
    failures: Tuple[str, ...] = field(default_factory=tuple)
    details: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "trials": self.trials,
            "passed_trials": self.passed_trials,
            "failures": list(self.failures),
            "details": list(self.details),
        }


@dataclass(frozen=True)
class AcceptanceScenarioReport:
    """Structured result of the full narrative acceptance replay."""

    ok: bool
    db_path: str
    items: int
    checks: Dict[str, bool]
    details: List[str]
    flow: Dict[str, Any]
    perf: Optional[SplitBatchBenchReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "all_passed": self.ok,
            "db_path": self.db_path,
            "items": self.items,
            "checks": dict(self.checks),
            "details": list(self.details),
            "flow": self.flow,
            "perf": self.perf.to_dict() if self.perf is not None else None,
        }


# ---------------------------------------------------------------------------
# Benchmark: split session path vs one-shot whole-batch path
# ---------------------------------------------------------------------------

def _shuffled_chunks(
    total: int, split_batches: int, seed: int
) -> Tuple[List[List[int]], random.Random]:
    rng = random.Random(seed)
    order = list(range(total))
    rng.shuffle(order)
    k = max(1, min(split_batches, total))
    size = (total + k - 1) // k
    chunks = [order[i : i + size] for i in range(0, total, size)]
    return chunks, rng


def _measure_tracemalloc(fn: Any) -> Tuple[Any, float, float]:
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn()
    elapsed = max(1e-6, time.perf_counter() - t0)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / 1024.0


def asdict_safe(obj: Any) -> Dict[str, Any]:
    from dataclasses import asdict

    return asdict(obj)


def _fp_and_order(
    report_like: Any,
) -> Tuple[Dict[str, Tuple[int, int]], List[str], Tuple[float, ...], str]:
    ranked = report_like["ranked_lots"] if isinstance(report_like, dict) else report_like.ranked_lots
    digest = report_like["digest_sha256"] if isinstance(report_like, dict) else report_like.digest_sha256
    fp_map: Dict[str, Tuple[int, int]] = {}
    active: List[Dict[str, Any]] = []
    for item in ranked:
        row = item if isinstance(item, dict) else asdict_safe(item)
        if row["mask"] == 1:
            fp_map[row["lot_id"]] = (int(row["score_fp"]), int(row["weight_fp"]))
            active.append(row)
    order = [
        row["lot_id"]
        for row in sorted(
            active,
            key=lambda r: (
                -float(r["ranking_weight"]),
                r["region_code"],
                r["shard_id"],
                r["lot_id"],
            ),
        )
    ]
    if isinstance(report_like, dict):
        params = tuple(report_like["step_update"]["updated_params"])
    else:
        params = tuple(report_like.step_update.updated_params)
    return fp_map, order, params, str(digest)


def _bundle_from_fold(fold: Any, step: Any) -> Dict[str, Any]:
    return {
        "digest_sha256": fold.digest_sha256,
        "ranked_lots": tuple(asdict_safe(r) for r in fold.ranked_lots),
        "step_update": {"updated_params": step.updated_params},
    }


def _run_whole_aggregation_bundle(
    lots: Sequence[AuctionLotRecord], rule: DepreciationRule, cutoff_ts: int
) -> Dict[str, Any]:
    """Canonical one-shot whole-batch compute pipeline (the 整批 baseline)."""
    ingestor = FleetLotIngestor()
    scaler = OdometerPadScaler()
    folder = SalvageShardFolder()
    ingest = ingestor.ingest(lots, valuation_cutoff_ts=cutoff_ts)
    scaled = scaler.scale_lots(ingest.slots, rule=rule, lock_rev=1)
    fold = folder.fold_all(scaled.features, rule_version=rule.version_id, lock_rev=1)
    accum = DepreciationAccumulator(rule=rule, lock_rev=1)
    accum.accumulate_fold(fold)
    step = accum.flush_step()
    return _bundle_from_fold(fold, step)


def _run_split_aggregation_bundle(
    lots: Sequence[AuctionLotRecord],
    chunks: Sequence[Sequence[int]],
    rule: DepreciationRule,
    cutoff_ts: int,
) -> Dict[str, Any]:
    """Out-of-order split reduction: shuffled batches folded and tree-merged.

    The cohort moments are the same global moments the 齐批 reconciliation computes
    over the union; each arrival batch is scaled with that shared statistics override
    and reduced to an associative partial, exactly as the parity suite's micro/shard
    modes.  Output must be bit-identical to the whole bundle.
    """
    ingestor = FleetLotIngestor()
    scaler = OdometerPadScaler()
    folder = SalvageShardFolder()
    full_ingest = ingestor.ingest(lots, valuation_cutoff_ts=cutoff_ts)
    stats = scaler.compute_cohort_stats(full_ingest.slots)

    partials: List[Any] = []
    for idx, chunk in enumerate(chunks):
        batch_lots = [lots[j] for j in chunk]
        batch_ingest = ingestor.ingest(batch_lots, valuation_cutoff_ts=cutoff_ts)
        scaled_batch = scaler.scale_lots(
            batch_ingest.slots, rule=rule, lock_rev=1, stats_override=stats
        )
        partials.append(
            folder.fold_partial(scaled_batch.features, shard_tag=f"SPLIT-{idx:04d}")
        )
    fold = folder.merge_partials(partials, rule_version=rule.version_id, lock_rev=1)
    accum = DepreciationAccumulator(rule=rule, lock_rev=1)
    accum.accumulate_fold(fold)
    step = accum.flush_step()
    return _bundle_from_fold(fold, step)


def _run_durable_whole_bundle(
    lots: Sequence[AuctionLotRecord], rule: DepreciationRule, cutoff_ts: int
) -> Dict[str, Any]:
    """Whole pipeline driven through the session engine services (durable probe)."""
    ledger = AuctionWalLedger(":memory:")
    try:
        ledger.seed_default_rule(rule)
        engine = BatchSessionEngine(ledger)
        pipeline = engine._run_full_pipeline(lots, cutoff_ts, rule, 1)
        return _bundle_from_fold(pipeline["fold"], pipeline["step"])
    finally:
        ledger.close()


def _run_durable_split_bundle(
    lots: Sequence[AuctionLotRecord],
    chunks: Sequence[Sequence[int]],
    rule: DepreciationRule,
    cutoff_ts: int,
    session_id: str = "BENCH-SPLIT",
) -> Dict[str, Any]:
    """Full durable session path: persisted batches plus 齐批 finalization."""
    ledger = AuctionWalLedger(":memory:")
    try:
        ledger.seed_default_rule(rule)
        engine = BatchSessionEngine(ledger)
        engine.create_session(
            session_id,
            cutoff_ts,
            expected_regions=(),
            policy=AdmissionPolicy(expected_regions=(), ledger_before_coverage=True),
            pin_scope="session",
            rule_version=rule.version_id,
        )
        for idx, chunk in enumerate(chunks):
            engine.submit_batch(
                session_id, [lots[j] for j in chunk], batch_id=f"SB-{idx:04d}"
            )
        report = engine.finalize_session(session_id)
        return report.to_dict()
    finally:
        ledger.close()


def _ratio_report(
    *,
    items: int,
    split_batches: int,
    whole_sec: float,
    split_sec: float,
    whole_peak_kb: float,
    split_peak_kb: float,
    whole_fp: Any,
    split_fp: Any,
    whole_order: Any,
    split_order: Any,
    whole_params: Any,
    split_params: Any,
    whole_digest: str,
    split_digest: str,
    time_bound: float,
    memory_bound: float,
) -> SplitBatchBenchReport:
    time_ratio = split_sec / whole_sec if whole_sec > 0 else float("inf")
    memory_ratio = split_peak_kb / whole_peak_kb if whole_peak_kb > 0 else float("inf")
    fp_matches = whole_fp == split_fp
    order_matches = whole_order == split_order
    params_match = len(whole_params) == len(split_params) and all(
        abs(a - b) <= 1e-12 for a, b in zip(whole_params, split_params)
    )
    digest_matches = whole_digest == split_digest
    passed = (
        digest_matches
        and fp_matches
        and order_matches
        and params_match
        and time_ratio <= time_bound
        and memory_ratio <= memory_bound
    )
    return SplitBatchBenchReport(
        items=items,
        split_batches=split_batches,
        whole_elapsed_sec=whole_sec,
        split_elapsed_sec=split_sec,
        time_ratio=time_ratio,
        whole_peak_kb=whole_peak_kb,
        split_peak_kb=split_peak_kb,
        memory_ratio=memory_ratio,
        whole_max_rss_kb=0,
        split_max_rss_kb=0,
        digest_matches=digest_matches,
        fp_maps_match=fp_matches,
        ranking_order_matches=order_matches,
        step_params_match=params_match,
        whole_digest_sha256=whole_digest,
        split_digest_sha256=split_digest,
        passed=passed,
        time_bound=time_bound,
        memory_bound=memory_bound,
    )


def run_split_vs_whole_benchmark(
    items: int = 10_000,
    split_batches: int = 32,
    seed: int = 9619,
    time_bound: float = 2.0,
    memory_bound: float = 2.0,
) -> SplitBatchBenchReport:
    """2x acceptance probe for the order-independent out-of-order split reduction.

    Compares the shuffled multi-batch fold/merge aggregation against the one-shot whole
    batch at ``items`` records on a single core.  Wall time is measured without
    tracemalloc overhead; peak Python memory is measured with tracemalloc in dedicated
    runs.  Bit-exact parity is required alongside the <=2x bounds.
    """
    if items <= 0:
        raise ValueError("items must be positive")
    lots = LotParityBenchRunner().generate_synthetic_lots(num_items=items, seed=seed)
    rule = _bench_rule()
    chunks, _ = _shuffled_chunks(len(lots), split_batches, seed + 101)
    k = len(chunks)

    gc.collect()
    t0 = time.perf_counter()
    whole_timed = _run_whole_aggregation_bundle(lots, rule, CUTOFF_TS)
    whole_sec = max(1e-6, time.perf_counter() - t0)

    gc.collect()
    t0 = time.perf_counter()
    split_timed = _run_split_aggregation_bundle(lots, chunks, rule, CUTOFF_TS)
    split_sec = max(1e-6, time.perf_counter() - t0)

    whole_fp, whole_order, whole_params, whole_digest = _fp_and_order(whole_timed)
    split_fp, split_order, split_params, split_digest = _fp_and_order(split_timed)
    del whole_timed, split_timed
    gc.collect()

    _whole_mem, _w_t, whole_peak_kb = _measure_tracemalloc(
        lambda: _run_whole_aggregation_bundle(lots, rule, CUTOFF_TS)
    )
    del _whole_mem
    gc.collect()
    _split_mem, _s_t, split_peak_kb = _measure_tracemalloc(
        lambda: _run_split_aggregation_bundle(lots, chunks, rule, CUTOFF_TS)
    )
    del _split_mem
    gc.collect()

    return _ratio_report(
        items=items,
        split_batches=k,
        whole_sec=whole_sec,
        split_sec=split_sec,
        whole_peak_kb=whole_peak_kb,
        split_peak_kb=split_peak_kb,
        whole_fp=whole_fp,
        split_fp=split_fp,
        whole_order=whole_order,
        split_order=split_order,
        whole_params=whole_params,
        split_params=split_params,
        whole_digest=whole_digest,
        split_digest=split_digest,
        time_bound=time_bound,
        memory_bound=memory_bound,
    )


def run_durable_session_benchmark(
    items: int = 10_000,
    split_batches: int = 32,
    seed: int = 9619,
) -> Dict[str, Any]:
    """Informational end-to-end cost of the SQLite-backed resumable session path."""
    lots = LotParityBenchRunner().generate_synthetic_lots(num_items=items, seed=seed)
    rule = _bench_rule()
    chunks, _ = _shuffled_chunks(len(lots), split_batches, seed + 202)

    gc.collect()
    t0 = time.perf_counter()
    whole_timed = _run_durable_whole_bundle(lots, rule, CUTOFF_TS)
    whole_sec = max(1e-6, time.perf_counter() - t0)
    gc.collect()
    t0 = time.perf_counter()
    split_timed = _run_durable_split_bundle(lots, chunks, rule, CUTOFF_TS)
    split_sec = max(1e-6, time.perf_counter() - t0)

    whole_fp, whole_order, whole_params, whole_digest = _fp_and_order(whole_timed)
    split_fp, split_order, split_params, split_digest = _fp_and_order(split_timed)
    _w_mem, _, whole_peak_kb = _measure_tracemalloc(
        lambda: _run_durable_whole_bundle(lots, rule, CUTOFF_TS)
    )
    _s_mem, _, split_peak_kb = _measure_tracemalloc(
        lambda: _run_durable_split_bundle(lots, chunks, rule, CUTOFF_TS, session_id="BENCH-DMEM")
    )
    return {
        "items": items,
        "split_batches": len(chunks),
        "whole_elapsed_sec": round(whole_sec, 6),
        "split_elapsed_sec": round(split_sec, 6),
        "time_ratio": round(split_sec / whole_sec, 4),
        "whole_peak_kb": round(whole_peak_kb, 2),
        "split_peak_kb": round(split_peak_kb, 2),
        "memory_ratio": round(split_peak_kb / whole_peak_kb, 4),
        "parity": (
            whole_digest == split_digest
            and whole_fp == split_fp
            and whole_order == split_order
            and all(abs(a - b) <= 1e-12 for a, b in zip(whole_params, split_params))
        ),
    }


def _bench_rule() -> DepreciationRule:
    return DepreciationRule(
        version_id="dep-bench-v1",
        base_salvage_ratio=0.72,
        mileage_decay_rate=0.0018,
        axle_age_penalty=0.0065,
        skew_threshold=3.5,
        clip_norm=2.5,
        lr_step=0.04,
        lr_decay=0.02,
    )


# ---------------------------------------------------------------------------
# Full narrative acceptance scenario
# ---------------------------------------------------------------------------

class _Checks:
    def __init__(self) -> None:
        self.checks: Dict[str, bool] = {}
        self.details: List[str] = []

    def record(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks[name] = bool(ok)
        if detail:
            self.details.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return bool(ok)


def _make_engine(db_path: str) -> Tuple[AuctionWalLedger, BatchSessionEngine]:
    ledger = AuctionWalLedger(db_path=db_path)
    return ledger, BatchSessionEngine(ledger)


def _partition_by_region(lots: Sequence[AuctionLotRecord]) -> Dict[str, List[AuctionLotRecord]]:
    buckets: Dict[str, List[AuctionLotRecord]] = {}
    for lot in lots:
        buckets.setdefault(lot.region_code, []).append(lot)
    return buckets


def run_acceptance_scenario(
    items: int = 240,
    split_batches: int = 8,
    bench_items: int = 10_000,
    seed: int = 2611,
    db_path: Optional[str] = None,
    run_perf: bool = True,
) -> AcceptanceScenarioReport:
    """Execute the complete interruption/resume/admission/version/parity/perf replay."""
    checks = _Checks()
    flow: Dict[str, Any] = {}
    owns_db = db_path is None
    if db_path is None:
        tmpdir = tempfile.mkdtemp(prefix="boxvan-accept-")
        db_path = str(Path(tmpdir) / "boxvan_accept.sqlite3")
    assert db_path is not None

    runner = LotParityBenchRunner()
    lots = list(runner.generate_synthetic_lots(num_items=items, seed=seed))
    expected_regions = sorted({lot.region_code for lot in lots})
    chunks, chunk_rng = _shuffled_chunks(len(lots), split_batches, seed)
    crash_after = max(1, len(chunks) // 2)

    ledger1, engine1 = _make_engine(db_path)
    try:
        rev = ledger1.seed_default_rule(DEFAULT_RULE_V1)
        checks.record("seed_rule_v1", rev == 1, f"seed lock_rev={rev}")

        # ---- Flow A: permutation-split arrivals, interruption, restart, resume ----
        session_a = "ACC-PARITY"
        engine1.create_session(
            session_a,
            CUTOFF_TS,
            expected_regions=expected_regions,
            policy=AdmissionPolicy(
                expected_regions=expected_regions,
                min_region_coverage=1.0,
                ledger_before_coverage=True,
            ),
            pin_scope="session",
        )
        first_receipts = []
        for i in range(crash_after):
            receipt = engine1.submit_batch(
                session_a, [lots[j] for j in chunks[i]], batch_id=f"F-{i:03d}"
            )
            first_receipts.append(receipt)
        rows_after_crash = ledger1.session_ledger_stats(session_a)
        checks.record(
            "interruption_left_ledger_quotes",
            rows_after_crash["ledger_rows"] > 0,
            f"committed rows after simulated crash={rows_after_crash['ledger_rows']}",
        )
        committed_before_crash = [r.batch_id for r in first_receipts]
    finally:
        # Simulate process interruption: release the only connection and drop engine.
        ledger1.close()

    # ---- Restart: brand-new connection/engine against the same file DB ----
    ledger2, engine2 = _make_engine(db_path)
    try:
        resume1 = engine2.resume_session(session_a)
        checks.record(
            "restart_recovered_committed_batches",
            resume1.batch_count == crash_after
            and tuple(resume1.committed_batch_ids) == tuple(committed_before_crash),
            f"recovered batches={list(resume1.committed_batch_ids)}",
        )

        # Retry the already-committed batches with identical stable batch ids.
        retry_replays = []
        retry_rows_before = ledger2.session_ledger_stats(session_a)["ledger_rows"]
        for i in range(crash_after):
            receipt = engine2.submit_batch(
                session_a, [lots[j] for j in chunks[i]], batch_id=f"F-{i:03d}"
            )
            retry_replays.append(receipt.replay)
        retry_rows_after = ledger2.session_ledger_stats(session_a)["ledger_rows"]
        checks.record(
            "retry_committed_batches_replay",
            all(retry_replays) and retry_rows_before == retry_rows_after,
            f"replay_flags={retry_replays}, ledger rows unchanged={retry_rows_after}",
        )

        # Deliver the remaining out-of-order batches.
        for i in range(crash_after, len(chunks)):
            engine2.submit_batch(
                session_a, [lots[j] for j in chunks[i]], batch_id=f"F-{i:03d}"
            )

        final_a = engine2.finalize_session(session_a)
        sig1 = (final_a.step_update["step_index"], tuple(final_a.step_update["updated_params"]),
                final_a.digest_sha256)

        # Repeated finalize + resume must replay and never re-apply progress.
        final_a_retry = engine2.finalize_session(session_a)
        resume2 = engine2.resume_session(session_a)
        progress_after = ledger2.get_session_progress(session_a)
        sig_after = (
            int(progress_after["step_count"]),
            tuple(json.loads(str(progress_after["params_json"]))),
            str(progress_after["digest_sha256"]),
        )
        checks.record(
            "repeated_finalize_replay",
            final_a.replayed is False
            and final_a_retry.replayed is True
            and resume2.replayed_finalization is True
            and sig1 == sig_after,
            f"first={sig1[0]} retry_replayed={final_a_retry.replayed}",
        )

        # Reference one-shot whole batch under the same dep-v1 rule.
        ref = engine2._run_full_pipeline(lots, CUTOFF_TS, DEFAULT_RULE_V1, 1)
        ref_fold = ref["fold"]
        fp_match = True
        fp_detail = ""
        ref_fp = {r.lot_id: (r.score_fp, r.weight_fp) for r in ref_fold.ranked_lots if r.mask == 1}
        fin_fp = {
            r["lot_id"]: (int(r["score_fp"]), int(r["weight_fp"]))
            for r in final_a.ranked_lots
            if r["mask"] == 1
        }
        if ref_fp != fin_fp:
            fp_match = False
            diffs = [lid for lid in ref_fp if ref_fp.get(lid) != fin_fp.get(lid)][:5]
            fp_detail = f"mismatched lots={diffs}"
        ref_order = [
            r.lot_id
            for r in sorted(
                (r for r in ref_fold.ranked_lots if r.mask == 1),
                key=lambda r: (-r.ranking_weight, r.region_code, r.shard_id, r.lot_id),
            )
        ]
        fin_order = [
            r["lot_id"]
            for r in sorted(
                (r for r in final_a.ranked_lots if r["mask"] == 1),
                key=lambda r: (-float(r["ranking_weight"]), r["region_code"], r["shard_id"], r["lot_id"]),
            )
        ]
        params_diff = max(
            (abs(a - b) for a, b in zip(final_a.step_update["updated_params"], ref["step"].updated_params)),
            default=0.0,
        )
        stats_a = ledger2.session_ledger_stats(session_a)
        progress_ok = (
            int(progress_after["step_count"]) == 1
            and int(progress_after["applied_lot_count"]) == final_a.active_count
            and params_diff <= 1e-12
        )
        checks.record("final_parity_digest", final_a.digest_sha256 == ref_fold.digest_sha256,
                      f"split={final_a.digest_sha256[:16]} whole={ref_fold.digest_sha256[:16]}")
        checks.record("final_parity_fp_maps", fp_match, fp_detail or "score/weight fp maps identical")
        checks.record("final_parity_ranking_order", ref_order == fin_order,
                      f"ordered active lots={len(ref_order)}")
        checks.record("final_parity_step_params", params_diff <= 1e-12, f"max_param_diff={params_diff:.3e}")
        checks.record(
            "ledger_exactly_once",
            stats_a["duplicate_lot_groups"] == 0
            and stats_a["distinct_lots"] == final_a.active_count
            and stats_a["ledger_rows"] == final_a.active_count,
            f"stats={stats_a} active={final_a.active_count}",
        )
        checks.record("progress_applied_once", progress_ok,
                      f"step_count={progress_after['step_count']} applied={progress_after['applied_lot_count']} params_diff={params_diff:.2e}")
        ckpt = ledger2.get_active_checkpoint(f"session-{session_a}-accum")
        checks.record("session_checkpoint_persisted", ckpt is not None and ckpt.step_count == 1,
                      f"checkpoint={'ACTIVE' if ckpt else None}")
        flow["parity_session"] = {
            "session_id": session_a,
            "digest": final_a.digest_sha256,
            "active_count": final_a.active_count,
            "masked_count": final_a.masked_count,
            "batches": len(chunks),
            "time_ratio_perf": None,
            "ledger_stats": stats_a,
        }

        # ---- Restart once more with a third connection: replay stays stable ----
        ledger3 = AuctionWalLedger(db_path=db_path)
        try:
            engine3 = BatchSessionEngine(ledger3)
            final_a_third = engine3.finalize_session(session_a)
            stats3 = ledger3.session_ledger_stats(session_a)
            checks.record(
                "third_restart_finalize_replay",
                final_a_third.replayed is True
                and stats3["ledger_rows"] == stats_a["ledger_rows"]
                and stats3["duplicate_lot_groups"] == 0,
                f"replayed={final_a_third.replayed} rows={stats3['ledger_rows']}",
            )
        finally:
            ledger3.close()

        # ---- Flow B: strict coverage adjudication (missing regions hold quotes) ----
        session_b = "ACC-ADMISSION"
        policy_strict = AdmissionPolicy(
            expected_regions=expected_regions,
            min_region_coverage=1.0,
            ledger_before_coverage=False,
        )
        engine2.create_session(
            session_b, CUTOFF_TS,
            expected_regions=expected_regions, policy=policy_strict, pin_scope="session",
        )
        by_region = _partition_by_region(lots)
        ordered_regions = [r for r in expected_regions if r in by_region]
        first_region = ordered_regions[0]
        receipt_first = engine2.submit_batch(
            session_b, by_region[first_region], batch_id="ADM-REGION-0"
        )
        stats_b_after_first = ledger2.session_ledger_stats(session_b)
        checks.record(
            "admission_strict_holds_missing_region",
            receipt_first.held_count > 0
            and receipt_first.admitted_count == 0
            and len(receipt_first.coverage.missing_regions) == len(expected_regions) - 1
            and stats_b_after_first["ledger_rows"] == 0,
            f"region={first_region} held={receipt_first.held_count} "
            f"missing={receipt_first.coverage.missing_regions} ledger_rows={stats_b_after_first['ledger_rows']}",
        )
        for idx, region in enumerate(ordered_regions[1:], start=1):
            engine2.submit_batch(session_b, by_region[region], batch_id=f"ADM-REGION-{idx}")
        final_b = engine2.finalize_session(session_b)
        stats_b = ledger2.session_ledger_stats(session_b)
        checks.record(
            "admission_strict_final_admitted_and_parity",
            final_b.admission_counts.get("ADMITTED", 0) == final_b.active_count
            and stats_b["ledger_rows"] == final_b.active_count
            and final_b.digest_sha256 == ref_fold.digest_sha256,
            f"admitted={final_b.admission_counts.get('ADMITTED')} active={final_b.active_count} "
            f"digest_match={final_b.digest_sha256 == ref_fold.digest_sha256}",
        )

        # ---- Flow C: deterministic concurrent version switch, one version per batch ----
        session_c = "ACC-VERSION"
        engine2.create_session(
            session_c, CUTOFF_TS, expected_regions=(),
            policy=AdmissionPolicy(), pin_scope="batch",
        )
        ver_lots = list(runner.generate_synthetic_lots(num_items=max(120, items), seed=7701))
        ver_chunks, _ = _shuffled_chunks(len(ver_lots), 6, seed=7702)
        wave1_ids = ["VER-W0", "VER-W1", "VER-W2"]
        wave2_ids = ["VER-W3", "VER-W4", "VER-W5"]
        for bid, chunk in zip(wave1_ids, ver_chunks[:3]):
            engine2.submit_batch(session_c, [ver_lots[j] for j in chunk], batch_id=bid)
        active_before_switch, rev_before = ledger2.get_active_rule()
        switch_rev = ledger2.publish_rule(RULE_V2, expected_lock_rev=rev_before)
        checks.record("version_switch_published", active_before_switch.version_id == "dep-v1" and switch_rev == rev_before + 1,
                      f"{active_before_switch.version_id} rev={rev_before} -> dep-v2 rev={switch_rev}")
        for bid, chunk in zip(wave2_ids, ver_chunks[3:6]):
            engine2.submit_batch(session_c, [ver_lots[j] for j in chunk], batch_id=bid)

        batch_versions = {b["batch_id"]: str(b["rule_version"]) for b in ledger2.list_session_batches(session_c)}
        mixed_batches = []
        score_verify_failures = []
        for batch in ledger2.list_session_batches(session_c):
            bid = str(batch["batch_id"])
            rows_b = [r for r in ledger2.load_session_lot_rows(session_c) if str(r["batch_id"]) == bid]
            versions = {str(r["rule_version"]) for r in rows_b} | {str(batch["rule_version"])}
            if len(versions) != 1:
                mixed_batches.append((bid, sorted(versions)))
            # Prove the batch's stored quotes were computed under its pinned rule.
            brow_rule = ledger2.get_rule(str(batch["rule_version"]))
            recs = [AuctionLotRecord(**json.loads(str(r["raw_json"]))) for r in rows_b]
            pipe_b = engine2._run_full_pipeline(recs, CUTOFF_TS, brow_rule, int(batch["lock_rev"]))
            recomputed = {r.lot_id: r.score_fp for r in pipe_b["fold"].ranked_lots if r.mask == 1}
            stored = {str(r["lot_id"]): int(r["quote_score_fp"]) for r in rows_b if int(r["mask"]) == 1}
            if recomputed != stored:
                score_verify_failures.append(bid)
        wave_ok = all(batch_versions.get(b) == "dep-v1" for b in wave1_ids) and all(
            batch_versions.get(b) == "dep-v2" for b in wave2_ids
        )
        checks.record(
            "batch_single_rule_version",
            not mixed_batches and not score_verify_failures,
            f"mixed={mixed_batches} score_mismatch_batches={score_verify_failures}",
        )
        checks.record("version_switch_observed_across_waves", wave_ok,
                      f"versions={batch_versions}")

        # ---- Flow E: real threads, separate connections, parallel batch commits ----
        session_e = "ACC-THREAD"
        engine2.create_session(
            session_e, CUTOFF_TS, expected_regions=(),
            policy=AdmissionPolicy(), pin_scope="batch", rule_version="dep-v2",
        )
        thr_lots = list(runner.generate_synthetic_lots(num_items=120, seed=8801))
        thr_chunks, _ = _shuffled_chunks(len(thr_lots), 6, seed=8802)
        thread_errors: List[str] = []

        def worker(batch_ids: Sequence[str], chunk_idx: Sequence[int]) -> None:
            w_ledger: Optional[AuctionWalLedger] = None
            try:
                w_ledger = AuctionWalLedger(db_path=db_path)
                w_engine = BatchSessionEngine(w_ledger)
                for bid, ci in zip(batch_ids, chunk_idx):
                    w_engine.submit_batch(
                        session_e, [thr_lots[j] for j in thr_chunks[ci]], batch_id=bid
                    )
            except Exception as exc:  # noqa: BLE001 - collected for the report
                thread_errors.append(f"{type(exc).__name__}: {exc}")
            finally:
                if w_ledger is not None:
                    w_ledger.close()

        t1 = threading.Thread(target=worker, args=(("THR-W0", "THR-W1"), (0, 1)))
        t2 = threading.Thread(target=worker, args=(("THR-W2",), (2,)))
        t1.start(); t2.start(); t1.join(); t2.join()
        # Concurrent rule change while a third wave commits from another connection.
        led_sw = AuctionWalLedger(db_path=db_path)
        try:
            _active, rev_e = led_sw.get_active_rule()
            for attempt in range(5):
                try:
                    led_sw.publish_rule(RULE_V3, expected_lock_rev=rev_e)
                    break
                except Exception:  # noqa: BLE001 - retry optimistic collision
                    _r, rev_e = led_sw.get_active_rule()
            t3 = threading.Thread(target=worker, args=(("THR-W3", "THR-W4", "THR-W5"), (3, 4, 5)))
            t3.start(); t3.join()
        finally:
            led_sw.close()

        thr_mixed = []
        for batch in ledger2.list_session_batches(session_e):
            bid = str(batch["batch_id"])
            rows_b = [r for r in ledger2.load_session_lot_rows(session_e) if str(r["batch_id"]) == bid]
            versions = {str(r["rule_version"]) for r in rows_b} | {str(batch["rule_version"])}
            if len(versions) != 1:
                thr_mixed.append((bid, sorted(versions)))
        checks.record(
            "threaded_parallel_commits_single_version",
            not thread_errors and not thr_mixed and len(ledger2.list_session_batches(session_e)) == 6,
            f"errors={thread_errors} mixed={thr_mixed}",
        )

        flow["admission_session"] = {
            "session_id": session_b,
            "first_region": first_region,
            "missing_after_first": list(receipt_first.coverage.missing_regions),
            "final_digest": final_b.digest_sha256,
        }
        flow["version_session"] = {"batches": batch_versions}
    finally:
        ledger2.close()

    # ---- Flow D: 10k split-vs-whole time/memory ratio (single core, in-process) ----
    perf_report: Optional[SplitBatchBenchReport] = None
    if run_perf and bench_items > 0:
        perf_report = run_split_vs_whole_benchmark(items=bench_items, split_batches=32)
        checks.record("perf_time_ratio_le_2x", perf_report.time_ratio <= 2.0,
                      f"time_ratio={perf_report.time_ratio:.3f} "
                      f"(whole={perf_report.whole_elapsed_sec:.3f}s split={perf_report.split_elapsed_sec:.3f}s)")
        checks.record("perf_memory_ratio_le_2x", perf_report.memory_ratio <= 2.0,
                      f"memory_ratio={perf_report.memory_ratio:.3f} "
                      f"(whole_peak={perf_report.whole_peak_kb:.0f}KB split_peak={perf_report.split_peak_kb:.0f}KB)")
        checks.record("perf_split_parity", perf_report.digest_matches and perf_report.fp_maps_match
                      and perf_report.ranking_order_matches and perf_report.step_params_match,
                      f"digest={perf_report.digest_matches} fp={perf_report.fp_maps_match} "
                      f"order={perf_report.ranking_order_matches} params={perf_report.step_params_match}")
        flow["perf"] = perf_report.to_dict()
        # Informational end-to-end cost of the SQLite-backed resume session itself.
        durable = run_durable_session_benchmark(items=bench_items, split_batches=32)
        flow["durable_perf"] = durable
        checks.record("durable_session_parity", bool(durable["parity"]),
                      f"durable parity={durable['parity']} time_ratio={durable['time_ratio']} "
                      f"mem_ratio={durable['memory_ratio']}")
        checks.details.append(
            f"[INFO] durable session overhead: time_ratio={durable['time_ratio']} "
            f"memory_ratio={durable['memory_ratio']} (persistence+resume layer)"
        )

    ok = all(checks.checks.values())
    if owns_db:
        flow["note"] = f"temporary database retained at {db_path}"
    return AcceptanceScenarioReport(
        ok=ok,
        db_path=db_path,
        items=items,
        checks=checks.checks,
        details=checks.details,
        flow=flow,
        perf=perf_report,
    )


# ---------------------------------------------------------------------------
# Randomized fuzz trials
# ---------------------------------------------------------------------------

def run_fuzz_trials(trials: int = 16, items: int = 90, seed_base: int = 2611) -> FuzzReport:
    """Randomize seeds, permutations, chunk counts, policies, and retry replays."""
    runner = LotParityBenchRunner()
    failures: List[str] = []
    details: List[str] = []
    passed = 0

    for trial in range(max(1, trials)):
        seed = seed_base + trial * 131
        trial_failures: List[str] = []
        try:
            lots = list(runner.generate_synthetic_lots(num_items=items, seed=seed))
            rng = random.Random(seed + 1)
            rng.shuffle(lots)
            k = rng.randint(1, 6)
            chunks, _ = _shuffled_chunks(len(lots), k, seed + 2)
            expected_regions = sorted({lot.region_code for lot in lots})
            strict = (trial % 3 == 0)
            policy = AdmissionPolicy(
                expected_regions=expected_regions if strict else (),
                min_region_coverage=1.0,
                ledger_before_coverage=not strict,
            )
            ledger = AuctionWalLedger(":memory:")
            try:
                ledger.seed_default_rule(DEFAULT_RULE_V1)
                engine = BatchSessionEngine(ledger)
                sid = f"FUZZ-{trial:03d}"
                engine.create_session(sid, CUTOFF_TS, expected_regions=expected_regions, policy=policy)
                for idx, chunk in enumerate(chunks):
                    bid = f"FZ-{idx:03d}"
                    engine.submit_batch(sid, [lots[j] for j in chunk], batch_id=bid)
                    if idx == len(chunks) - 1:
                        replay = engine.submit_batch(sid, [lots[j] for j in chunk], batch_id=bid)
                        if not replay.replay:
                            trial_failures.append("retry was not marked replay")
                report = engine.finalize_session(sid)
                # Repeated finalize must be a replay with identical digest.
                again = engine.finalize_session(sid)
                if not again.replayed or again.digest_sha256 != report.digest_sha256:
                    trial_failures.append("finalize replay mismatch")
                ref = engine._run_full_pipeline(lots, CUTOFF_TS, DEFAULT_RULE_V1, 1)
                if report.digest_sha256 != ref["fold"].digest_sha256:
                    trial_failures.append("digest mismatch")
                ref_fp = {r.lot_id: (r.score_fp, r.weight_fp) for r in ref["fold"].ranked_lots if r.mask == 1}
                got_fp = {r["lot_id"]: (r["score_fp"], r["weight_fp"]) for r in report.ranked_lots if r["mask"] == 1}
                if ref_fp != got_fp:
                    trial_failures.append(f"fp map mismatch ({len(ref_fp)} vs {len(got_fp)})")
                stats = ledger.session_ledger_stats(sid)
                if stats["duplicate_lot_groups"] != 0:
                    trial_failures.append(f"duplicate ledger lots {stats}")
                details.append(
                    f"trial {trial}: k={len(chunks)} strict={strict} active={report.active_count} "
                    f"digest={report.digest_sha256[:12]} rows={stats['ledger_rows']}"
                )
            finally:
                ledger.close()
        except Exception as exc:  # noqa: BLE001
            trial_failures.append(f"raised {type(exc).__name__}: {exc}")

        if trial_failures:
            failures.extend(f"trial {trial}: {msg}" for msg in trial_failures)
        else:
            passed += 1

    return FuzzReport(
        all_passed=not failures,
        trials=trials,
        passed_trials=passed,
        failures=tuple(failures),
        details=tuple(details),
    )
