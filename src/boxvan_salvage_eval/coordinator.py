"""Top-level coordinator orchestrating regional box-van valuation, WAL ledger, and parity checks."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule, LedgerEntry
from boxvan_salvage_eval.auction_wal_db.service import AuctionWalLedger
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

        self._accum.accumulate_fold(fold_res)
        step_res = self._accum.flush_step()

        write_receipt = None
        if persist_ledger:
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
            write_res = self._ledger.record_lot_evaluations(
                idempotency_key=idempotency_key,
                shard_id=shard_tag,
                rule_version=active_rule.version_id,
                expected_lock_rev=lock_rev,
                entries=entries,
            )
            self._ledger.save_checkpoint(
                checkpoint_id="primary-accum",
                rule_version=active_rule.version_id,
                expected_lock_rev=write_res.lock_rev,
                step_count=step_res.step_index,
                total_weight_fp=sum(e.weight_fp for e in entries),
                grad_vector=step_res.updated_params,
            )
            write_receipt = asdict(write_res)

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
