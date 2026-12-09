"""Parity verifier, tracemalloc memory bench, and fault-injection replay service."""

import random
import time
import tracemalloc
from typing import Dict, List, Sequence

from boxvan_salvage_eval.auction_wal_db.contracts import (
    DepreciationRule,
    LedgerEntry,
    OptimisticLockError,
)
from boxvan_salvage_eval.auction_wal_db.service import AuctionWalLedger
from boxvan_salvage_eval.depreciation_accum.contracts import StaleRuleVersionError
from boxvan_salvage_eval.depreciation_accum.service import DepreciationAccumulator
from boxvan_salvage_eval.fleet_lot_ingest.contracts import AuctionLotRecord
from boxvan_salvage_eval.fleet_lot_ingest.service import FleetLotIngestor
from boxvan_salvage_eval.mileage_skew_gate.contracts import StaleDepreciationFenceError
from boxvan_salvage_eval.mileage_skew_gate.service import MileageSkewGate
from boxvan_salvage_eval.odometer_pad_mask.service import OdometerPadScaler
from boxvan_salvage_eval.salvage_shard_fold.service import SalvageShardFolder

from .contracts import FaultReplayReport, MemoryBenchReport, ParityCheckReport


class LotParityBenchRunner:
    """Verifies order/batch parity, memory linearity, and transactional fault safety."""

    def __init__(self) -> None:
        self._ingestor = FleetLotIngestor()
        self._scaler = OdometerPadScaler()
        self._folder = SalvageShardFolder()
        self._skew_gate = MileageSkewGate()

    def verify_order_and_batch_parity(
        self,
        lots: Sequence[AuctionLotRecord],
        rule: DepreciationRule,
        valuation_cutoff_ts: int,
        micro_batch_size: int = 3,
        shuffle_trials: int = 5,
        seed: int = 42,
    ) -> ParityCheckReport:
        """Verify exact parity across single, micro, full, shard, and shuffled runs."""
        ingest_full = self._ingestor.ingest(lots, valuation_cutoff_ts=valuation_cutoff_ts)
        scaled_full = self._scaler.scale_lots(ingest_full.slots, rule=rule, lock_rev=1)
        fold_full = self._folder.fold_all(scaled_full.features, rule_version=rule.version_id, lock_rev=1)

        accum_full = DepreciationAccumulator(rule=rule, lock_rev=1)
        accum_full.accumulate_fold(fold_full)
        step_full = accum_full.flush_step()

        # Single-item partial fold & single-item gradient flush
        single_partials = [
            self._folder.fold_partial([feat], shard_tag=f"SINGLE_{i}")
            for i, feat in enumerate(scaled_full.features)
        ]
        fold_single = self._folder.merge_partials(single_partials, rule_version=rule.version_id, lock_rev=1)
        accum_single = DepreciationAccumulator(rule=rule, lock_rev=1)
        for ranked in fold_single.ranked_lots:
            contrib = accum_single.compute_lot_gradient(ranked, rule_version=rule.version_id, lock_rev=1)
            accum_single.accumulate_lot(contrib)
        step_single = accum_single.flush_step()

        # Micro-batch partial fold & micro-batch accumulation
        micro_batches = self._ingestor.slice_micro_batches(ingest_full.slots, batch_size=micro_batch_size)
        micro_partials = []
        for idx, mb in enumerate(micro_batches):
            mb_scaled = self._scaler.scale_lots(
                mb,
                rule=rule,
                lock_rev=1,
                stats_override=scaled_full.stats,
            )
            micro_partials.append(self._folder.fold_partial(mb_scaled.features, shard_tag=f"MB_{idx}"))
        fold_micro = self._folder.merge_partials(micro_partials, rule_version=rule.version_id, lock_rev=1)
        accum_micro = DepreciationAccumulator(rule=rule, lock_rev=1)
        accum_micro.accumulate_fold(fold_micro)
        step_micro = accum_micro.flush_step()

        # Multi-shard tree fold
        shard_groups = self._ingestor.group_by_shard(ingest_full.slots)
        shard_partials = []
        for shard_id, shard_slots in shard_groups.items():
            sh_scaled = self._scaler.scale_lots(
                shard_slots,
                rule=rule,
                lock_rev=1,
                stats_override=scaled_full.stats,
            )
            shard_partials.append(self._folder.fold_partial(sh_scaled.features, shard_tag=shard_id))
        fold_shard = self._folder.merge_partials(shard_partials, rule_version=rule.version_id, lock_rev=1)

        # Random shuffle permutations
        rng = random.Random(seed)
        max_weight_diff = 0.0
        max_param_diff = 0.0
        shuffle_digests_ok = True
        full_weights = {r.lot_id: r.ranking_weight for r in fold_full.ranked_lots}

        for _ in range(max(1, shuffle_trials)):
            shuffled_lots = list(lots)
            rng.shuffle(shuffled_lots)
            sh_ingest = self._ingestor.ingest(shuffled_lots, valuation_cutoff_ts=valuation_cutoff_ts)
            sh_scaled = self._scaler.scale_lots(sh_ingest.slots, rule=rule, lock_rev=1)
            sh_fold = self._folder.fold_all(sh_scaled.features, rule_version=rule.version_id, lock_rev=1)
            if sh_fold.digest_sha256 != fold_full.digest_sha256:
                shuffle_digests_ok = False
            for r in sh_fold.ranked_lots:
                max_weight_diff = max(max_weight_diff, abs(r.ranking_weight - full_weights[r.lot_id]))
            sh_accum = DepreciationAccumulator(rule=rule, lock_rev=1)
            sh_accum.accumulate_fold(sh_fold)
            sh_step = sh_accum.flush_step()
            for p_a, p_b in zip(sh_step.updated_params, step_full.updated_params):
                max_param_diff = max(max_param_diff, abs(p_a - p_b))

        for other_fold, other_step in ((fold_single, step_single), (fold_micro, step_micro)):
            for r in other_fold.ranked_lots:
                max_weight_diff = max(max_weight_diff, abs(r.ranking_weight - full_weights[r.lot_id]))
            for p_a, p_b in zip(other_step.updated_params, step_full.updated_params):
                max_param_diff = max(max_param_diff, abs(p_a - p_b))

        all_digests_matched = (
            shuffle_digests_ok
            and fold_full.digest_sha256 == fold_single.digest_sha256
            and fold_full.digest_sha256 == fold_micro.digest_sha256
            and fold_full.digest_sha256 == fold_shard.digest_sha256
        )
        passed = all_digests_matched and max_weight_diff <= 1e-12 and max_param_diff <= 1e-12

        return ParityCheckReport(
            passed=passed,
            active_count=ingest_full.active_count,
            masked_count=ingest_full.masked_count,
            quarantined_count=len(ingest_full.quarantined_lot_ids),
            shuffle_trials=shuffle_trials,
            full_digest_sha256=fold_full.digest_sha256,
            single_digest_sha256=fold_single.digest_sha256,
            micro_digest_sha256=fold_micro.digest_sha256,
            shard_digest_sha256=fold_shard.digest_sha256,
            max_weight_diff=max_weight_diff,
            max_param_diff=max_param_diff,
            all_digests_matched=all_digests_matched,
        )

    def generate_synthetic_lots(
        self,
        num_items: int,
        base_ts: int = 1_750_000_000,
        seed: int = 9619,
    ) -> List[AuctionLotRecord]:
        """Generate deterministic regional box-van auction lots with realistic pads."""
        rng = random.Random(seed)
        regions = ("华东-宁波", "华北-沧州", "华南-佛山", "西南-成都")
        lots: List[AuctionLotRecord] = []
        for idx in range(num_items):
            region = regions[idx % len(regions)]
            shard_id = f"SHARD_{region[:2]}_{idx % 4}"
            is_pad = (idx % 17 == 16)
            odo = None if is_pad else round(38000.0 + (idx % 90) * 3200.0 + rng.uniform(10.0, 450.0), 2)
            status = "UNSOLD_PAD" if is_pad else "ACTIVE"
            lots.append(
                AuctionLotRecord(
                    lot_id=f"BV-{idx:06d}",
                    region_code=region,
                    shard_id=shard_id,
                    axle_count=2 if idx % 3 else 3,
                    box_volume_m3=28.0 + (idx % 5) * 4.5,
                    odometer_km=odo,
                    age_months=18 + (idx % 48),
                    reserve_price_cny=95000.0 + (idx % 12) * 8500.0,
                    auction_ts=base_ts + idx * 10,
                    slot_status=status,
                )
            )
        return lots

    def run_memory_and_throughput_bench(
        self,
        num_items: int = 400,
        chunk_size: int = 64,
    ) -> MemoryBenchReport:
        """Run streaming chunked evaluation under tracemalloc to verify O(N) efficiency."""
        rule = DepreciationRule(
            version_id="dep-bench-v1",
            base_salvage_ratio=0.72,
            mileage_decay_rate=0.0018,
            axle_age_penalty=0.0065,
            skew_threshold=3.5,
            clip_norm=2.5,
            lr_step=0.04,
            lr_decay=0.02,
        )
        lots = self.generate_synthetic_lots(num_items=num_items)
        cutoff = 1_900_000_000

        tracemalloc.start()
        t0 = time.perf_counter()
        ingest = self._ingestor.ingest(lots, valuation_cutoff_ts=cutoff)
        stats = self._scaler.compute_cohort_stats(ingest.slots)
        chunks = self._ingestor.slice_micro_batches(ingest.slots, batch_size=max(1, chunk_size))
        partials = []
        for idx, chunk in enumerate(chunks):
            scaled = self._scaler.scale_lots(chunk, rule=rule, lock_rev=1, stats_override=stats)
            partials.append(self._folder.fold_partial(scaled.features, shard_tag=f"BENCH_{idx}"))
        fold_res = self._folder.merge_partials(partials, rule_version=rule.version_id, lock_rev=1)
        elapsed = max(1e-6, time.perf_counter() - t0)
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_kb = peak_bytes / 1024.0
        current_kb = current_bytes / 1024.0
        kb_per_1k = (peak_kb / max(1, num_items)) * 1000.0

        return MemoryBenchReport(
            items_processed=num_items,
            active_count=fold_res.active_count,
            elapsed_sec=round(elapsed, 6),
            items_per_sec=round(num_items / elapsed, 2),
            current_memory_kb=round(current_kb, 2),
            peak_memory_kb=round(peak_kb, 2),
            kb_per_1k_items=round(kb_per_1k, 2),
            digest_sha256=fold_res.digest_sha256,
        )

    def run_split_batch_ratio_bench(
        self,
        num_items: int = 10_000,
        split_batches: int = 32,
        seed: int = 9619,
    ):
        """Split out-of-order batches vs whole-batch time/memory ratio and parity.

        Delegates to the durable session package's ratio probe so the established
        parity/bench runner exposes the 2x acceptance gate alongside its other probes.
        """
        from boxvan_salvage_eval.batch_session.scenario import (
            run_split_vs_whole_benchmark,
        )

        return run_split_vs_whole_benchmark(
            items=num_items, split_batches=split_batches, seed=seed
        )

    def run_fault_replay(self) -> FaultReplayReport:
        """Replay concurrency, retraction, rollback, future-window, and skew faults."""
        scenarios: Dict[str, bool] = {}
        details: List[str] = []

        rule_v1 = DepreciationRule("dep-v1", 0.72, 0.0018, 0.0065, 3.5, 2.5, 0.04, 0.02)
        rule_v2 = DepreciationRule("dep-v2", 0.68, 0.0022, 0.0075, 3.5, 2.5, 0.04, 0.02)
        ledger = AuctionWalLedger(":memory:")
        try:
            rev = ledger.seed_default_rule(rule_v1)
            rev = ledger.publish_rule(rule_v2, expected_lock_rev=rev)

            # 1. Optimistic lock collision
            try:
                ledger.publish_rule(rule_v1, expected_lock_rev=rev - 1)
                scenarios["optimistic_lock_conflict"] = False
            except OptimisticLockError:
                scenarios["optimistic_lock_conflict"] = True
                details.append("optimistic_lock_conflict: stale lock_rev rejected with OptimisticLockError")

            # 2. Idempotent write and replay
            entries = [LedgerEntry("BV-01", "华东-宁波", 85000_000000000, 500000000, "h1")]
            w1 = ledger.record_lot_evaluations("idem-s1", "SHARD_A", "dep-v2", rev, entries)
            w2 = ledger.record_lot_evaluations("idem-s1", "SHARD_A", "dep-v2", rev, entries)
            scenarios["idempotent_replay"] = (not w1.idempotent_replay) and w2.idempotent_replay and (w2.lock_rev == w1.lock_rev)
            details.append(f"idempotent_replay: lock_rev={w2.lock_rev} preserved")

            # 3. Late-shard retraction
            retract = ledger.retract_shard("SHARD_A", expected_lock_rev=w1.lock_rev)
            summary = ledger.active_ledger_summary()
            scenarios["late_shard_retraction"] = retract.retracted_count == 1 and summary.applied_count == 0
            details.append(f"late_shard_retraction: retracted={retract.retracted_count}, active={summary.applied_count}")

            # 4. Version rollback & cross-module stale isolation
            ledger.save_checkpoint("ckpt-main", "dep-v2", retract.lock_rev, 3, 1000, (0.1, 0.2, 0.3))
            rb = ledger.rollback_rule("dep-v1", expected_lock_rev=retract.lock_rev)
            ckpt_after = ledger.get_active_checkpoint("ckpt-main")
            accum = DepreciationAccumulator(rule=rule_v1, lock_rev=rb.lock_rev)
            stale_blocked = False
            try:
                from boxvan_salvage_eval.depreciation_accum.contracts import GradientContribution

                accum.accumulate_lot(GradientContribution("BV-X", "华东", "S1", "dep-v2", rb.lock_rev - 1, (0.1, 0.1, 0.1)))
            except StaleRuleVersionError:
                stale_blocked = True
            scenarios["rule_rollback_isolation"] = (ckpt_after is None) and rb.stale_checkpoints_marked >= 1 and stale_blocked
            details.append(f"rule_rollback_isolation: active={rb.active_version}, stale_ckpt={rb.stale_checkpoints_marked}")

            # 5. Future auction cutoff & 6. Tampered odometer attenuation
            cutoff = 1_750_000_100
            lots = [
                AuctionLotRecord("BV-OK1", "华东-宁波", "S1", 2, 32.0, 95000.0, 24, 120000.0, cutoff - 20, "ACTIVE"),
                AuctionLotRecord("BV-OK2", "华东-宁波", "S1", 2, 32.0, 102000.0, 24, 120000.0, cutoff - 10, "ACTIVE"),
                AuctionLotRecord("BV-TAMPER", "华东-宁波", "S1", 2, 32.0, 2400.0, 36, 120000.0, cutoff - 5, "ACTIVE"),
                AuctionLotRecord("BV-FUTURE", "华东-宁波", "S1", 2, 32.0, 80000.0, 24, 120000.0, cutoff + 60, "ACTIVE"),
            ]
            ing = self._ingestor.ingest(lots, valuation_cutoff_ts=cutoff)
            sc = self._scaler.scale_lots(ing.slots, rule=rule_v1, lock_rev=rb.lock_rev)
            skew_rep = self._skew_gate.evaluate_mileage_skew(sc.features, rule=rule_v1, lock_rev=rb.lock_rev)
            fold_v2_stale = self._folder.fold_all(
                self._scaler.scale_lots(ing.slots, rule=rule_v2, lock_rev=rb.lock_rev - 1).features,
                rule_version="dep-v2",
                lock_rev=rb.lock_rev - 1,
            )
            fence_blocked = False
            try:
                self._skew_gate.verify_version_fence(rule_v1, rb.lock_rev, fold_v2_stale)
            except StaleDepreciationFenceError:
                fence_blocked = True

            scenarios["future_auction_guard"] = "BV-FUTURE" in ing.quarantined_lot_ids and ing.active_count == 3
            scenarios["tampered_odometer_gate"] = skew_rep.assessment.tampered_count == 1 and fence_blocked
            details.append(f"future_auction_guard: quarantined={ing.quarantined_lot_ids}")
            details.append(f"tampered_odometer_gate: tampered={skew_rep.assessment.tampered_count}, fence={fence_blocked}")
        finally:
            ledger.close()

        return FaultReplayReport(
            all_passed=all(scenarios.values()),
            scenarios=scenarios,
            details=tuple(details),
        )
