"""Top-level coordinator orchestrating regional box-van valuation, WAL ledger, and parity checks."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule, LedgerEntry
from boxvan_salvage_eval.auction_wal_db.service import AuctionWalLedger
from boxvan_salvage_eval.batch_session import (
    AdmissionPolicy,
    BatchSessionEngine,
    run_split_vs_whole_benchmark,
)
from boxvan_salvage_eval.depreciation_accum.contracts import StepUpdateResult
from boxvan_salvage_eval.depreciation_accum.service import DepreciationAccumulator
from boxvan_salvage_eval.fleet_lot_ingest.contracts import AuctionLotRecord
from boxvan_salvage_eval.fleet_lot_ingest.service import FleetLotIngestor
from boxvan_salvage_eval.lot_parity_bench.service import LotParityBenchRunner
from boxvan_salvage_eval.mileage_skew_gate.service import MileageSkewGate
from boxvan_salvage_eval.odometer_pad_mask.service import OdometerPadScaler
from boxvan_salvage_eval.salvage_shard_fold.service import SalvageShardFolder


def load_defaults_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load default depreciation rule and ingest thresholds from JSON config."""
    if config_path is None:
        candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    else:
        candidate = Path(config_path)
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "default_rule": {
            "version_id": "dep-v1",
            "base_salvage_ratio": 0.72,
            "mileage_decay_rate": 0.0018,
            "axle_age_penalty": 0.0065,
            "skew_threshold": 3.5,
            "clip_norm": 2.5,
            "lr_step": 0.04,
            "lr_decay": 0.02,
        },
        "ingest": {
            "micro_batch_size": 4,
            "min_monthly_km": 450.0,
            "max_monthly_km": 18000.0,
            "variance_epsilon": 1e-12,
        },
        "server": {"host": "0.0.0.0", "port": 8000},
    }


class SalvageEvaluationCoordinator:
    """Coordinates intake, scaling, shard folding, skew gating, and WAL persistence."""

    def __init__(self, db_path: str = ":memory:", config_path: Optional[str] = None) -> None:
        self._cfg = load_defaults_config(config_path)
        rule_cfg = self._cfg["default_rule"]
        ingest_cfg = self._cfg["ingest"]

        self._ledger = AuctionWalLedger(db_path=db_path)
        default_rule = DepreciationRule(
            version_id=str(rule_cfg["version_id"]),
            base_salvage_ratio=float(rule_cfg["base_salvage_ratio"]),
            mileage_decay_rate=float(rule_cfg["mileage_decay_rate"]),
            axle_age_penalty=float(rule_cfg["axle_age_penalty"]),
            skew_threshold=float(rule_cfg["skew_threshold"]),
            clip_norm=float(rule_cfg["clip_norm"]),
            lr_step=float(rule_cfg["lr_step"]),
            lr_decay=float(rule_cfg["lr_decay"]),
        )
        lock_rev = self._ledger.seed_default_rule(default_rule)
        active_rule, active_rev = self._ledger.get_active_rule()

        self._ingestor = FleetLotIngestor()
        self._scaler = OdometerPadScaler(variance_epsilon=float(ingest_cfg["variance_epsilon"]))
        self._folder = SalvageShardFolder()
        self._accum = DepreciationAccumulator(rule=active_rule, lock_rev=active_rev or lock_rev)
        self._skew_gate = MileageSkewGate(
            min_monthly_km=float(ingest_cfg["min_monthly_km"]),
            max_monthly_km=float(ingest_cfg["max_monthly_km"]),
        )
        self._bench_runner = LotParityBenchRunner()
        self._sessions = BatchSessionEngine(
            self._ledger,
            ingestor=self._ingestor,
            scaler=self._scaler,
            folder=self._folder,
            skew_gate=self._skew_gate,
            min_monthly_km=float(ingest_cfg["min_monthly_km"]),
            max_monthly_km=float(ingest_cfg["max_monthly_km"]),
            variance_epsilon=float(ingest_cfg["variance_epsilon"]),
        )

    @property
    def sessions(self) -> BatchSessionEngine:
        """Durable split-batch session engine (resume / admission / 齐批 parity)."""
        return self._sessions

    # --- Typed split-batch session facade (thin delegates to ``self.sessions``) ---

    def create_batch_session(
        self,
        session_id: str,
        valuation_cutoff_ts: int,
        *,
        expected_regions: Sequence[str] = (),
        policy: Optional[AdmissionPolicy] = None,
        pin_scope: str = "session",
        rule_version: Optional[str] = None,
    ):
        """Create or reopen a durable split-batch valuation session."""
        return self._sessions.create_session(
            session_id,
            valuation_cutoff_ts,
            expected_regions=expected_regions,
            policy=policy,
            pin_scope=pin_scope,
            rule_version=rule_version,
        )

    def submit_session_batch(
        self,
        session_id: str,
        lots: Sequence[AuctionLotRecord],
        *,
        batch_id: str,
        idempotency_key: Optional[str] = None,
        shard_tag: Optional[str] = None,
        rule_version: Optional[str] = None,
    ):
        """Submit one arrival batch with per-lot admission adjudication and pinning."""
        return self._sessions.submit_batch(
            session_id,
            lots,
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            shard_tag=shard_tag,
            rule_version=rule_version,
        )

    def resume_session(self, session_id: str):
        """Recover a session's durable state after a process restart."""
        return self._sessions.resume_session(session_id)

    def finalize_session(
        self,
        session_id: str,
        *,
        rule_version: Optional[str] = None,
        force: bool = False,
    ):
        """Run 齐批 authoritative finalization; safe to retry (replays)."""
        return self._sessions.finalize_session(
            session_id, rule_version=rule_version, force=force
        )

    def run_split_batch_benchmark(
        self,
        items: int = 10_000,
        split_batches: int = 32,
        seed: int = 9619,
    ):
        """Run the split-vs-whole time/memory ratio and parity probe."""
        return run_split_vs_whole_benchmark(
            items=items, split_batches=split_batches, seed=seed
        )

    def close(self) -> None:
        """Release SQLite WAL resources."""
        self._ledger.close()

    def health_status(self) -> Dict[str, Any]:
        """Return runtime status for health checks."""
        rule, lock_rev = self._ledger.get_active_rule()
        summary = self._ledger.active_ledger_summary()
        return {
            "status": "ok",
            "journal_mode": self._ledger.journal_mode(),
            "active_rule_version": rule.version_id,
            "lock_rev": lock_rev,
            "applied_count": summary.applied_count,
            "retracted_count": summary.retracted_count,
        }

    def list_rules(self) -> Dict[str, Any]:
        """Return all registered depreciation rules and lock revision."""
        return self._ledger.list_rules()

    def get_active_rule(self) -> DepreciationRule:
        """Return currently active DepreciationRule object."""
        rule, _ = self._ledger.get_active_rule()
        return rule

    def publish_rule(self, rule: DepreciationRule, expected_lock_rev: int) -> int:
        """Publish a new rule version and align the in-memory accumulator."""
        new_rev = self._ledger.publish_rule(rule, expected_lock_rev=expected_lock_rev)
        self._accum.reset_for_rule(rule, lock_rev=new_rev)
        return new_rev

    def rollback_rule(self, target_version: str, expected_lock_rev: int) -> Dict[str, Any]:
        """Roll back active rule version and reset stale downstream accumulator state."""
        receipt = self._ledger.rollback_rule(target_version, expected_lock_rev=expected_lock_rev)
        active_rule, lock_rev = self._ledger.get_active_rule()
        self._accum.reset_for_rule(active_rule, lock_rev=lock_rev)
        return asdict(receipt)

    def retract_shard(self, shard_id: str, expected_lock_rev: int) -> Dict[str, Any]:
        """Retract a shard in WAL ledger and drop any pending gradients for those lots."""
        receipt = self._ledger.retract_shard(shard_id, expected_lock_rev=expected_lock_rev)
        self._accum.retract_lot_ids(receipt.retracted_lot_ids)
        return asdict(receipt)

    def evaluate_lots(
        self,
        lots: Sequence[AuctionLotRecord],
        valuation_cutoff_ts: int,
        idempotency_key: str,
        shard_tag: str = "BATCH_MAIN",
        persist_ledger: bool = True,
    ) -> Dict[str, Any]:
        """Execute end-to-end intake, scaling, shard folding, skew gating, and WAL commit."""
        active_rule, lock_rev = self._ledger.get_active_rule()
        if (
            self._accum.state().rule_version != active_rule.version_id
            or self._accum.state().lock_rev != lock_rev
        ):
            self._accum.reset_for_rule(active_rule, lock_rev=lock_rev)

        ingest = self._ingestor.ingest(lots, valuation_cutoff_ts=valuation_cutoff_ts)
        scaled = self._scaler.scale_lots(ingest.slots, rule=active_rule, lock_rev=lock_rev)
        shard_groups = self._ingestor.group_by_shard(ingest.slots)

        partials = []
        for s_id, s_slots in shard_groups.items():
            s_scaled = self._scaler.scale_lots(
                s_slots,
                rule=active_rule,
                lock_rev=lock_rev,
                stats_override=scaled.stats,
            )
            partials.append(self._folder.fold_partial(s_scaled.features, shard_tag=s_id))

        fold_res = self._folder.merge_partials(
            partials,
            rule_version=active_rule.version_id,
            lock_rev=lock_rev,
        )
        self._skew_gate.verify_version_fence(
            active_rule=active_rule,
            active_lock_rev=lock_rev,
            fold_result=fold_res,
            accum_state=self._accum.state(),
        )
        skew_report = self._skew_gate.evaluate_mileage_skew(
            scaled.features,
            rule=active_rule,
            lock_rev=lock_rev,
        )

        entries: List[LedgerEntry] = [
            LedgerEntry(
                lot_id=r.lot_id,
                region_code=r.region_code,
                score_fp=r.score_fp,
                weight_fp=r.weight_fp,
                payload_hash=fold_res.digest_sha256[:16],
            )
            for r in fold_res.ranked_lots
            if r.mask == 1
        ]

        write_receipt = None
        step_res: Optional[StepUpdateResult] = None
        if persist_ledger:
            # Commit the ledger first so a retry can detect the idempotent replay and
            # skip the depreciation step entirely (progress takes effect exactly once).
            write_res = self._ledger.record_lot_evaluations(
                idempotency_key=idempotency_key,
                shard_id=shard_tag,
                rule_version=active_rule.version_id,
                expected_lock_rev=lock_rev,
                entries=entries,
            )
            write_receipt = asdict(write_res)

            if write_res.idempotent_replay:
                checkpoint = self._ledger.get_active_checkpoint("primary-accum")
                if checkpoint is not None:
                    pre_step_index = max(0, int(checkpoint.step_count) - 1)
                    step_res = StepUpdateResult(
                        rule_version=checkpoint.rule_version,
                        lock_rev=checkpoint.lock_rev,
                        step_index=int(checkpoint.step_count),
                        applied_lot_count=0,
                        raw_norm=0.0,
                        clipped_norm=0.0,
                        effective_lr=active_rule.lr_step
                        / (1.0 + active_rule.lr_decay * pre_step_index),
                        clipped=False,
                        raw_grad=(0.0, 0.0, 0.0),
                        applied_grad=(0.0, 0.0, 0.0),
                        updated_params=tuple(checkpoint.grad_vector),
                    )
                else:
                    # Checkpoint was isolated by a rule rollback/publish: produce an
                    # in-memory step for the response but never overwrite durable state
                    # on a replayed ledger key.
                    self._accum.accumulate_fold(fold_res)
                    step_res = self._accum.flush_step()
            else:
                self._accum.accumulate_fold(fold_res)
                step_res = self._accum.flush_step()
                self._ledger.save_checkpoint(
                    checkpoint_id="primary-accum",
                    rule_version=active_rule.version_id,
                    expected_lock_rev=write_res.lock_rev,
                    step_count=step_res.step_index,
                    total_weight_fp=sum(e.weight_fp for e in entries),
                    grad_vector=step_res.updated_params,
                )
        else:
            self._accum.accumulate_fold(fold_res)
            step_res = self._accum.flush_step()

        assert step_res is not None
        return {
            "rule_version": active_rule.version_id,
            "lock_rev": lock_rev,
            "active_count": fold_res.active_count,
            "masked_count": fold_res.masked_count,
            "quarantined_lot_ids": list(ingest.quarantined_lot_ids),
            "total_salvage_cny": fold_res.total_salvage_cny,
            "total_salvage_fp": fold_res.total_salvage_fp,
            "digest_sha256": fold_res.digest_sha256,
            "skew_assessment": asdict(skew_report.assessment),
            "attenuated_total_salvage_cny": skew_report.attenuated_total_salvage_cny,
            "step_update": asdict(step_res),
            "ledger_write": write_receipt,
            "ranked_lots": [asdict(r) for r in fold_res.ranked_lots],
        }

    def evaluate_payload_dicts(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Parse HTTP/JSON payload dict and invoke evaluate_lots."""
        lots_raw = payload.get("lots", [])
        if not isinstance(lots_raw, Iterable):
            raise ValueError("lots must be an array")
        lots = self._ingestor.parse_lot_dicts(lots_raw)
        cutoff = int(payload.get("valuation_cutoff_ts", 2_000_000_000))
        idem_key = str(payload.get("idempotency_key", "http-eval-default"))
        shard_tag = str(payload.get("shard_tag", "HTTP_BATCH"))
        persist = bool(payload.get("persist_ledger", True))
        return self.evaluate_lots(
            lots=lots,
            valuation_cutoff_ts=cutoff,
            idempotency_key=idem_key,
            shard_tag=shard_tag,
            persist_ledger=persist,
        )

    def verify_parity_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Run parity verification across batch modes and permutations for a payload."""
        lots_raw = payload.get("lots", [])
        lots = self._ingestor.parse_lot_dicts(lots_raw)
        cutoff = int(payload.get("valuation_cutoff_ts", 2_000_000_000))
        micro_size = int(payload.get("micro_batch_size", 3))
        trials = int(payload.get("shuffle_trials", 5))
        active_rule, _ = self._ledger.get_active_rule()
        report = self._bench_runner.verify_order_and_batch_parity(
            lots=lots,
            rule=active_rule,
            valuation_cutoff_ts=cutoff,
            micro_batch_size=micro_size,
            shuffle_trials=trials,
        )
        return asdict(report)

    # ------------------------------------------------------------------
    # Durable split-batch session API (resume / admission / 齐批 parity)
    # ------------------------------------------------------------------

    def create_session_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Create or reopen a split-batch valuation session from a JSON payload."""
        session_id = str(payload.get("session_id", ""))
        cutoff = int(payload.get("valuation_cutoff_ts", 2_000_000_000))
        expected_regions = tuple(payload.get("expected_regions", []) or [])
        policy_raw = payload.get("policy")
        policy = AdmissionPolicy(**policy_raw) if isinstance(policy_raw, Mapping) else None
        view = self._sessions.create_session(
            session_id,
            cutoff,
            expected_regions=expected_regions,
            policy=policy,
            pin_scope=str(payload.get("pin_scope", "session")),
            rule_version=payload.get("rule_version"),
        )
        return {
            "session_id": view.session_id,
            "cutoff_ts": view.cutoff_ts,
            "expected_regions": list(view.expected_regions),
            "policy": {
                "expected_regions": list(view.policy.expected_regions),
                "min_region_coverage": view.policy.min_region_coverage,
                "ledger_before_coverage": view.policy.ledger_before_coverage,
            },
            "pin_scope": view.pin_scope,
            "rule_version": view.rule.version_id,
            "lock_rev": view.lock_rev,
            "status": view.status,
        }

    def submit_session_batch_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Submit one arrival batch to a session with system adjudication."""
        session_id = str(payload.get("session_id", ""))
        batch_id = str(payload.get("batch_id", ""))
        lots_raw = payload.get("lots", [])
        if not isinstance(lots_raw, Iterable):
            raise ValueError("lots must be an array")
        lots = self._ingestor.parse_lot_dicts(lots_raw)
        receipt = self._sessions.submit_batch(
            session_id,
            lots,
            batch_id=batch_id,
            idempotency_key=payload.get("idempotency_key"),
            shard_tag=payload.get("shard_tag"),
            rule_version=payload.get("rule_version"),
        )
        return receipt.to_dict()

    def resume_session_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Recover a session after restart and return its durable state."""
        report = self._sessions.resume_session(str(payload.get("session_id", "")))
        return report.to_dict()

    def finalize_session_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Run 齐批 authoritative finalization (idempotent replay after restart)."""
        report = self._sessions.finalize_session(
            str(payload.get("session_id", "")),
            rule_version=payload.get("rule_version"),
            force=bool(payload.get("force", False)),
        )
        return report.to_dict()

    def split_bench_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Run the 10k-class split-vs-whole time/memory ratio probe."""
        report = run_split_vs_whole_benchmark(
            items=int(payload.get("items", 10_000)),
            split_batches=int(payload.get("split_batches", 32)),
            seed=int(payload.get("seed", 9619)),
            time_bound=float(payload.get("time_bound", 2.0)),
            memory_bound=float(payload.get("memory_bound", 2.0)),
        )
        return report.to_dict()
