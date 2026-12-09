"""Durable split-batch valuation session engine.

A :class:`BatchSessionEngine` orchestrates arrivals that may be split across regions,
processes, or restarts.  Guarantees implemented here:

* **Resume without rerun** — every arrival batch is committed atomically with a stable
  ``(session_id, batch_id)`` identity; re-submission after a restart replays the stored
  receipt and performs no recomputation or write.
* **Exactly-once ledger and depreciation progress** — lot primary keys de-duplicate
  re-deliveries; authoritative 齐批 finalization is a single atomic transaction guarded
  by ``session_progress.finalized``; repeated finalize/resume calls replay.
* **One rule version per batch** — each submission pins a complete
  :class:`DepreciationRule` snapshot before evaluation; all quotes of the batch carry
  that single version even if a concurrent publish/rollback changes the active rule.
* **System adjudication** — an :class:`AdmissionPolicy` decides per lot whether it is
  admitted to the ledger immediately or held for coverage; masked/future records never
  contribute.
* **齐批 parity** — finalization recomputes the global cohort over every persisted raw
  lot with the same pipeline as a one-shot whole-batch run, so residual ``score_fp``,
  ``weight_fp``, digest and ranking order match exactly under the same rule version.
"""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.auction_wal_db.service import AuctionWalLedger
from boxvan_salvage_eval.depreciation_accum.service import DepreciationAccumulator
from boxvan_salvage_eval.fleet_lot_ingest.contracts import AuctionLotRecord
from boxvan_salvage_eval.fleet_lot_ingest.service import FleetLotIngestor
from boxvan_salvage_eval.mileage_skew_gate.service import MileageSkewGate
from boxvan_salvage_eval.odometer_pad_mask.service import OdometerPadScaler
from boxvan_salvage_eval.salvage_shard_fold.service import SalvageShardFolder

from .admission import adjudicate_active_lot, build_coverage, normalize_regions
from .contracts import (
    ADMITTED,
    HELD,
    MASKED,
    QUARANTINED,
    AdmissionDecision,
    AdmissionPolicy,
    BatchSubmissionReceipt,
    CoverageSnapshot,
    SessionFinalizationReport,
    SessionNotCompleteError,
    SessionNotFoundError,
    SessionResumeReport,
    SessionStateError,
)


@dataclass(frozen=True)
class SessionView:
    """Parsed session row with its policy and pinned rule snapshot."""

    session_id: str
    cutoff_ts: int
    expected_regions: Tuple[str, ...]
    policy: AdmissionPolicy
    pin_scope: str
    rule: DepreciationRule
    lock_rev: int
    status: str
    row: Dict[str, Any]


def _coerce_policy(policy: Optional[AdmissionPolicy | Mapping[str, Any]]) -> AdmissionPolicy:
    if policy is None:
        return AdmissionPolicy()
    if isinstance(policy, AdmissionPolicy):
        policy.validate()
        return policy
    if isinstance(policy, Mapping):
        expected = policy.get("expected_regions", ()) or ()
        if isinstance(expected, str):
            expected = (expected,)
        obj = AdmissionPolicy(
            expected_regions=tuple(expected),
            min_region_coverage=float(policy.get("min_region_coverage", 1.0)),
            ledger_before_coverage=bool(policy.get("ledger_before_coverage", True)),
        )
        obj.validate()
        return obj
    raise TypeError(f"Unsupported admission policy: {type(policy)!r}")


def coerce_lots(lots: Sequence[AuctionLotRecord | Mapping[str, Any]], ingestor: FleetLotIngestor) -> Tuple[AuctionLotRecord, ...]:
    """Accept typed records or JSON-like dicts and return typed lot records."""
    if not lots:
        return ()
    first = lots[0]
    if isinstance(first, AuctionLotRecord):
        return tuple(lots)  # type: ignore[return-value]
    return ingestor.parse_lot_dicts(lots)  # type: ignore[arg-type]


class BatchSessionEngine:
    """Durable split-batch aggregation and admission engine backed by SQLite WAL."""

    def __init__(
        self,
        ledger: AuctionWalLedger,
        *,
        ingestor: Optional[FleetLotIngestor] = None,
        scaler: Optional[OdometerPadScaler] = None,
        folder: Optional[SalvageShardFolder] = None,
        skew_gate: Optional[MileageSkewGate] = None,
        min_monthly_km: float = 450.0,
        max_monthly_km: float = 18000.0,
        variance_epsilon: float = 1e-12,
    ) -> None:
        self._ledger = ledger
        self._ingestor = ingestor or FleetLotIngestor()
        self._scaler = scaler or OdometerPadScaler(variance_epsilon=variance_epsilon)
        self._folder = folder or SalvageShardFolder()
        self._skew_gate = skew_gate or MileageSkewGate(
            min_monthly_km=min_monthly_km,
            max_monthly_km=max_monthly_km,
        )

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def create_session(
        self,
        session_id: str,
        valuation_cutoff_ts: int,
        *,
        expected_regions: Sequence[str] = (),
        policy: Optional[AdmissionPolicy | Mapping[str, Any]] = None,
        pin_scope: str = "session",
        rule_version: Optional[str] = None,
    ) -> SessionView:
        """Create (or idempotently reopen) a valuation session.

        ``pin_scope="session"`` binds the whole auction session to the rule active at
        creation (or to ``rule_version``); ``pin_scope="batch"`` re-pins the then-active
        rule for every arrival batch so a concurrent version switch yields one version
        per batch.
        """
        if not session_id or not str(session_id).strip():
            raise ValueError("session_id must be non-empty")
        if pin_scope not in ("session", "batch"):
            raise ValueError("pin_scope must be 'session' or 'batch'")
        pol = _coerce_policy(policy)
        merged_regions = normalize_regions(expected_regions) or pol.expected_regions
        if merged_regions != pol.expected_regions:
            pol = replace(pol, expected_regions=merged_regions)
        pol.validate()

        if rule_version is not None:
            rule = self._ledger.get_rule(str(rule_version))
            _, lock_rev = self._ledger.get_active_rule()
        else:
            rule, lock_rev = self._ledger.get_active_rule()

        row, _created = self._ledger.create_valuation_session(
            session_id=str(session_id),
            cutoff_ts=int(valuation_cutoff_ts),
            expected_regions_json=json.dumps(list(pol.expected_regions), ensure_ascii=False),
            policy_json=json.dumps(
                {
                    "expected_regions": list(pol.expected_regions),
                    "min_region_coverage": pol.min_region_coverage,
                    "ledger_before_coverage": pol.ledger_before_coverage,
                },
                ensure_ascii=False,
            ),
            pin_scope=pin_scope,
            rule=rule,
            lock_rev=int(lock_rev),
        )
        return self._view_from_row(row)

    def get_session(self, session_id: str) -> SessionView:
        row = self._ledger.get_valuation_session(str(session_id))
        if row is None:
            raise SessionNotFoundError(f"Unknown valuation session: {session_id}")
        return self._view_from_row(row)

    def _view_from_row(self, row: Mapping[str, Any]) -> SessionView:
        expected = tuple(json.loads(str(row["expected_regions_json"])))
        policy_raw = json.loads(str(row["policy_json"] or "{}"))
        policy = AdmissionPolicy(
            expected_regions=tuple(policy_raw.get("expected_regions", expected)),
            min_region_coverage=float(policy_raw.get("min_region_coverage", 1.0)),
            ledger_before_coverage=bool(policy_raw.get("ledger_before_coverage", True)),
        )
        policy.validate()
        snapshot = json.loads(str(row.get("rule_snapshot_json") or "{}"))
        if snapshot:
            rule = DepreciationRule(
                version_id=str(snapshot["version_id"]),
                base_salvage_ratio=float(snapshot["base_salvage_ratio"]),
                mileage_decay_rate=float(snapshot["mileage_decay_rate"]),
                axle_age_penalty=float(snapshot["axle_age_penalty"]),
                skew_threshold=float(snapshot["skew_threshold"]),
                clip_norm=float(snapshot["clip_norm"]),
                lr_step=float(snapshot["lr_step"]),
                lr_decay=float(snapshot["lr_decay"]),
            )
        else:
            rule = self._ledger.get_rule(str(row["rule_version"]))
        return SessionView(
            session_id=str(row["session_id"]),
            cutoff_ts=int(row["cutoff_ts"]),
            expected_regions=tuple(policy.expected_regions),
            policy=policy,
            pin_scope=str(row["pin_scope"]),
            rule=rule,
            lock_rev=int(row["lock_rev"]),
            status=str(row["status"]),
            row=dict(row),
        )

    # ------------------------------------------------------------------
    # Batch arrival with adjudication and atomic ledger commit
    # ------------------------------------------------------------------

    def submit_batch(
        self,
        session_id: str,
        lots: Sequence[AuctionLotRecord | Mapping[str, Any]],
        *,
        batch_id: str,
        idempotency_key: Optional[str] = None,
        shard_tag: Optional[str] = None,
        rule_version: Optional[str] = None,
    ) -> BatchSubmissionReceipt:
        """Ingest one arrival batch, adjudicate each lot, and commit atomically."""
        session = self.get_session(session_id)
        batch_id = str(batch_id)
        batch_key = idempotency_key or f"session:{session.session_id}:batch:{batch_id}"
        shard_tag = shard_tag or batch_id

        prior = self._ledger.get_session_batch(session.session_id, batch_id)
        if prior is not None:
            return self._replay_batch_receipt(session, prior)

        records = coerce_lots(lots, self._ingestor)
        pin_rule, pin_rev = self._resolve_batch_rule(session, rule_version)

        ingest = self._ingestor.ingest(records, valuation_cutoff_ts=session.cutoff_ts)

        # Stable residual quote (score_fp) is cohort-independent: it uses only the
        # lot's own features and the pinned rule.  We deliberately do NOT compute a
        # partial-cohort softmax ranking here — ranking weights are adjudicated and
        # published only by 齐批 finalization over the complete cohort.
        score_by_id: Dict[str, int] = {}
        for slot in ingest.slots:
            if slot.mask == 1:
                _dep_factor, _volume_bonus, est_cny = self._scaler.estimate_residual(
                    slot, pin_rule
                )
                score_by_id[slot.lot_id] = self._folder.quantize_fp(est_cny)

        prior_regions = set(self._ledger.session_arrived_regions(session.session_id))
        current_regions = {s.region_code for s in ingest.slots}
        coverage = build_coverage(
            session.policy.expected_regions,
            prior_regions | current_regions,
            session.policy.min_region_coverage,
        )

        raw_by_id: Dict[str, AuctionLotRecord] = {}
        for lot in records:
            raw_by_id.setdefault(lot.lot_id.strip() if lot.lot_id else f"RAW_{id(lot)}", lot)
        non_future = [lot for lot in records if lot.auction_ts <= session.cutoff_ts]
        slot_raw = {
            slot.lot_id: non_future[idx] if idx < len(non_future) else None
            for idx, slot in enumerate(ingest.slots)
        }

        decisions: list[AdmissionDecision] = []
        lot_rows: list[Dict[str, Any]] = []
        ledger_entries: list[Dict[str, Any]] = []

        for qid, reason in zip(ingest.quarantined_lot_ids, ingest.quarantine_reasons):
            raw_lot = raw_by_id.get(qid)
            region = raw_lot.region_code.strip() if raw_lot is not None and raw_lot.region_code else "UNKNOWN_REGION"
            shard = raw_lot.shard_id.strip() if raw_lot is not None and raw_lot.shard_id else "SHARD_0"
            decisions.append(
                AdmissionDecision(
                    lot_id=qid, region_code=region, shard_id=shard, mask=0,
                    admission_status=QUARANTINED, reason=reason,
                    rule_version=pin_rule.version_id, lock_rev=pin_rev,
                )
            )
            lot_rows.append(self._lot_row_dict(
                session_id=session.session_id, batch_id=batch_id, lot_id=qid,
                region=region, shard=shard, raw_lot=raw_lot, mask=0, reason=reason,
                rule_version=pin_rule.version_id, status=QUARANTINED,
                admission_reason=reason, admitted=0, score_fp=0, weight_fp=0,
                digest="",
            ))

        for slot in ingest.slots:
            raw_lot = slot_raw.get(slot.lot_id)
            if slot.mask == 0:
                status, reason = MASKED, slot.mask_reason
                decision = AdmissionDecision(
                    lot_id=slot.lot_id, region_code=slot.region_code, shard_id=slot.shard_id,
                    mask=0, admission_status=MASKED, reason=reason,
                    rule_version=pin_rule.version_id, lock_rev=pin_rev,
                )
                score_fp = 0
                weight_fp = 0
            else:
                status, reason = adjudicate_active_lot(session.policy, coverage)
                score_fp = int(score_by_id.get(slot.lot_id, 0))
                weight_fp = 0  # authoritative global weight is set at 齐批 finalize
                decision = AdmissionDecision(
                    lot_id=slot.lot_id, region_code=slot.region_code, shard_id=slot.shard_id,
                    mask=1, admission_status=status, reason=reason,
                    rule_version=pin_rule.version_id, lock_rev=pin_rev,
                    score_fp=score_fp, provisional_weight_fp=0,
                )
                if status == ADMITTED:
                    ledger_entries.append(
                        {
                            "lot_id": slot.lot_id,
                            "region_code": slot.region_code,
                            "shard_id": slot.shard_id,
                            "score_fp": score_fp,
                            "weight_fp": 0,
                            "payload_hash": "",
                            "ranking_scope": "BATCH_STABLE",
                        }
                    )
            decisions.append(decision)
            lot_rows.append(self._lot_row_dict(
                session_id=session.session_id, batch_id=batch_id, lot_id=slot.lot_id,
                region=slot.region_code, shard=slot.shard_id, raw_lot=raw_lot,
                mask=slot.mask, reason=slot.mask_reason,
                rule_version=pin_rule.version_id, status=status,
                admission_reason=reason, admitted=1 if status == ADMITTED else 0,
                score_fp=score_fp if slot.mask == 1 else 0,
                weight_fp=0,
                digest="",
            ))

        decisions_json = json.dumps([d.to_dict() for d in decisions], ensure_ascii=False, sort_keys=True)
        commit = self._ledger.commit_session_batch(
            session_id=session.session_id,
            batch_id=batch_id,
            idempotency_key=batch_key,
            shard_tag=shard_tag,
            rule_version=pin_rule.version_id,
            pin_lock_rev=pin_rev,
            received_count=len(records),
            lot_rows=lot_rows,
            ledger_entries=ledger_entries,
            decisions_json=decisions_json,
        )

        return BatchSubmissionReceipt(
            session_id=session.session_id,
            batch_id=batch_id,
            idempotency_key=batch_key,
            shard_tag=shard_tag,
            replay=False,
            arrival_seq=int(commit["arrival_seq"]),
            pinned_rule_version=pin_rule.version_id,
            pinned_lock_rev=pin_rev,
            received_count=len(records),
            stored_count=int(commit["stored_count"]),
            duplicate_count=int(commit["duplicate_count"]),
            admitted_count=sum(1 for d in decisions if d.admission_status == ADMITTED),
            held_count=sum(1 for d in decisions if d.admission_status == HELD),
            masked_count=sum(1 for d in decisions if d.admission_status == MASKED),
            quarantined_count=sum(1 for d in decisions if d.admission_status == QUARANTINED),
            coverage=coverage,
            decisions=tuple(decisions),
            ledger_inserted_count=int(commit["ledger_inserted"]),
        )

    def _resolve_batch_rule(
        self, session: SessionView, rule_version: Optional[str]
    ) -> Tuple[DepreciationRule, int]:
        if rule_version is not None:
            rule = self._ledger.get_rule(str(rule_version))
            _, rev = self._ledger.get_active_rule()
            return rule, int(rev)
        if session.pin_scope == "session":
            return session.rule, session.lock_rev
        rule, rev = self._ledger.get_active_rule()
        return rule, int(rev)

    @staticmethod
    def _lot_row_dict(
        *,
        session_id: str,
        batch_id: str,
        lot_id: str,
        region: str,
        shard: str,
        raw_lot: Optional[AuctionLotRecord],
        mask: int,
        reason: str,
        rule_version: str,
        status: str,
        admission_reason: str,
        admitted: int,
        score_fp: int,
        weight_fp: int,
        digest: str,
    ) -> Dict[str, Any]:
        if raw_lot is not None:
            raw_json = json.dumps(asdict(raw_lot), ensure_ascii=False, sort_keys=True)
        else:
            raw_json = json.dumps(
                {"lot_id": lot_id, "region_code": region, "shard_id": shard},
                ensure_ascii=False, sort_keys=True,
            )
        return {
            "session_id": session_id,
            "batch_id": batch_id,
            "lot_id": lot_id,
            "region_code": region,
            "shard_id": shard,
            "raw_json": raw_json,
            "mask": mask,
            "mask_reason": reason,
            "rule_version": rule_version,
            "admission_status": status,
            "admission_reason": admission_reason,
            "admitted": admitted,
            "quote_score_fp": score_fp,
            "quote_weight_fp": weight_fp,
            "quote_digest": digest,
        }

    def _replay_batch_receipt(
        self, session: SessionView, prior: Mapping[str, Any]
    ) -> BatchSubmissionReceipt:
        decisions_raw = json.loads(str(prior.get("decisions_json") or "[]"))
        decisions = tuple(AdmissionDecision(**item) for item in decisions_raw)
        coverage = build_coverage(
            session.policy.expected_regions,
            self._ledger.session_arrived_regions(session.session_id),
            session.policy.min_region_coverage,
        )
        return BatchSubmissionReceipt(
            session_id=session.session_id,
            batch_id=str(prior["batch_id"]),
            idempotency_key=str(prior["idempotency_key"]),
            shard_tag=str(prior["shard_tag"]),
            replay=True,
            arrival_seq=int(prior["arrival_seq"]),
            pinned_rule_version=str(prior["rule_version"]),
            pinned_lock_rev=int(prior["lock_rev"]),
            received_count=int(prior["received_count"]),
            stored_count=int(prior["stored_count"]),
            duplicate_count=int(prior["duplicate_count"]),
            admitted_count=sum(1 for d in decisions if d.admission_status == ADMITTED),
            held_count=sum(1 for d in decisions if d.admission_status == HELD),
            masked_count=sum(1 for d in decisions if d.admission_status == MASKED),
            quarantined_count=sum(1 for d in decisions if d.admission_status == QUARANTINED),
            coverage=coverage,
            decisions=decisions,
            provisional_digest_sha256="",
            ledger_inserted_count=0,
        )

    # ------------------------------------------------------------------
    # 齐批 finalization: authoritative global parity + exactly-once progress
    # ------------------------------------------------------------------

    def finalize_session(
        self,
        session_id: str,
        *,
        rule_version: Optional[str] = None,
        force: bool = False,
    ) -> SessionFinalizationReport:
        """Recompute the global cohort over all persisted lots and commit once."""
        session = self.get_session(session_id)
        progress = self._ledger.get_session_progress(session.session_id)
        if progress is not None and int(progress["finalized"]) == 1:
            return self._build_final_report(session, progress, replayed=True)

        rows = self._ledger.load_session_lot_rows(session.session_id)
        if not rows:
            raise SessionStateError(f"Session {session_id} has no arrived lots to finalize")

        final_rule, final_rev = self._resolve_final_rule(session, rule_version, rows)

        coverage = build_coverage(
            session.policy.expected_regions,
            (str(r["region_code"]) for r in rows),
            session.policy.min_region_coverage,
        )
        if not coverage.complete and not force:
            raise SessionNotCompleteError(session.session_id, coverage.missing_regions)

        # Compact adjudication index; raw row dicts are released before the global
        # pipeline so the finalize peak stays close to the one-shot whole-batch run.
        status_by_id: Dict[str, Tuple[str, str]] = {
            str(r["lot_id"]): (str(r["admission_status"]), str(r["admission_reason"]))
            for r in rows
        }
        stored_lot_count = len(rows)
        records = tuple(AuctionLotRecord(**json.loads(str(r["raw_json"]))) for r in rows)
        del rows

        pipeline = self._run_full_pipeline(records, session.cutoff_ts, final_rule, final_rev)
        fold = pipeline["fold"]
        step = pipeline["step"]
        skew_report = pipeline["skew"]

        lot_updates: list[Dict[str, Any]] = []
        final_ledger_rows: list[Dict[str, Any]] = []
        existing_ledger_lots = self._ledger.session_ledger_lot_keys(session.session_id)

        for ranked in fold.ranked_lots:
            if ranked.mask == 1:
                status = ADMITTED
                reason = "FINAL_AUTHORITATIVE"
                admitted = 1
                weight_fp = ranked.weight_fp
            else:
                stored_status, stored_reason = status_by_id.get(
                    ranked.lot_id, (MASKED, "MASKED")
                )
                status = stored_status or MASKED
                reason = stored_reason or "MASKED"
                admitted = 0
                weight_fp = 0
            lot_updates.append(
                {
                    "lot_id": ranked.lot_id,
                    "quote_weight_fp": weight_fp,
                    "quote_digest": fold.digest_sha256,
                    "admission_status": status,
                    "admission_reason": reason,
                    "admitted": admitted,
                }
            )
            if ranked.mask == 1 and ranked.lot_id not in existing_ledger_lots:
                final_ledger_rows.append(
                    {
                        "lot_id": ranked.lot_id,
                        "region_code": ranked.region_code,
                        "shard_id": ranked.shard_id,
                        "score_fp": ranked.score_fp,
                        "weight_fp": ranked.weight_fp,
                        "payload_hash": fold.digest_sha256[:16],
                    }
                )

        total_weight_fp = sum(r.weight_fp for r in fold.ranked_lots if r.mask == 1)
        commit = self._ledger.commit_session_finalization(
            session_id=session.session_id,
            rule_version=final_rule.version_id,
            lock_rev=final_rev,
            digest=fold.digest_sha256,
            step_count=int(step.step_index),
            applied_lot_count=int(step.applied_lot_count),
            params=step.updated_params,
            lot_updates=lot_updates,
            final_ledger_rows=final_ledger_rows,
            checkpoint_id=f"session-{session.session_id}-accum",
            total_weight_fp=int(total_weight_fp),
        )

        counts = self._ledger.session_status_counts(session.session_id)
        ledger_stats = self._ledger.session_ledger_stats(session.session_id)

        # Capture scalar results, then release large intermediate graphs before
        # materializing the report so the split path's peak Python memory stays
        # comparable to the one-shot whole-batch run.
        digest = fold.digest_sha256
        active_count = fold.active_count
        masked_count = fold.masked_count
        total_salvage_fp = fold.total_salvage_fp
        total_salvage_cny = fold.total_salvage_cny
        ranked_dicts = tuple(asdict(r) for r in fold.ranked_lots)
        step_dict = asdict(step)
        skew_dict = asdict(skew_report.assessment)
        attenuated_total = skew_report.attenuated_total_salvage_cny
        del pipeline, fold, step, skew_report, status_by_id, records
        del lot_updates, final_ledger_rows, existing_ledger_lots

        return SessionFinalizationReport(
            session_id=session.session_id,
            status="COMPLETE",
            replayed=bool(commit.get("replay", False)),
            rule_version=final_rule.version_id,
            lock_rev=final_rev,
            digest_sha256=digest,
            active_count=active_count,
            masked_count=masked_count,
            stored_lot_count=stored_lot_count,
            coverage=coverage,
            total_salvage_fp=total_salvage_fp,
            total_salvage_cny=total_salvage_cny,
            ranked_lots=ranked_dicts,
            step_update=step_dict,
            skew_assessment=skew_dict,
            attenuated_total_salvage_cny=attenuated_total,
            ledger_commit={**commit, "ledger_stats": ledger_stats},
            admission_counts=counts,
        )

    def _resolve_final_rule(
        self,
        session: SessionView,
        rule_version: Optional[str],
        rows: Sequence[Mapping[str, Any]],
    ) -> Tuple[DepreciationRule, int]:
        if rule_version is not None:
            rule = self._ledger.get_rule(str(rule_version))
            _, rev = self._ledger.get_active_rule()
            return rule, int(rev)
        if session.pin_scope == "session":
            return session.rule, session.lock_rev
        batches = self._ledger.list_session_batches(session.session_id)
        if batches:
            last = batches[-1]
            return self._ledger.get_rule(str(last["rule_version"])), int(last["lock_rev"])
        return session.rule, session.lock_rev

    def _run_full_pipeline(
        self,
        records: Sequence[AuctionLotRecord],
        cutoff_ts: int,
        rule: DepreciationRule,
        lock_rev: int,
    ) -> Dict[str, Any]:
        """Canonical whole-cohort pipeline shared by finalize and parity probes."""
        ingest = self._ingestor.ingest(records, valuation_cutoff_ts=cutoff_ts)
        scaled = self._scaler.scale_lots(ingest.slots, rule=rule, lock_rev=lock_rev)
        fold = self._folder.fold_all(
            scaled.features, rule_version=rule.version_id, lock_rev=lock_rev
        )
        accum = DepreciationAccumulator(rule=rule, lock_rev=lock_rev)
        accum.accumulate_fold(fold)
        step = accum.flush_step()
        skew = self._skew_gate.evaluate_mileage_skew(
            scaled.features, rule=rule, lock_rev=lock_rev
        )
        return {"ingest": ingest, "scaled": scaled, "fold": fold, "step": step, "skew": skew}

    def _build_final_report(
        self, session: SessionView, progress: Mapping[str, Any], *, replayed: bool
    ) -> SessionFinalizationReport:
        """Reconstruct a finalization report from durable state (read-only recompute)."""
        rows = self._ledger.load_session_lot_rows(session.session_id)
        rule = self._ledger.get_rule(str(progress["rule_version"]))
        final_rev = int(progress["lock_rev"])
        records = tuple(AuctionLotRecord(**json.loads(str(r["raw_json"]))) for r in rows)
        pipeline = self._run_full_pipeline(records, session.cutoff_ts, rule, final_rev)
        fold = pipeline["fold"]
        skew_report = pipeline["skew"]
        stored_params = tuple(float(v) for v in json.loads(str(progress["params_json"])))
        step_dict: Dict[str, Any] = {
            "rule_version": str(progress["rule_version"]),
            "lock_rev": final_rev,
            "step_index": int(progress["step_count"]),
            "applied_lot_count": int(progress["applied_lot_count"]),
            "raw_norm": 0.0,
            "clipped_norm": 0.0,
            "effective_lr": rule.lr_step / (1.0 + rule.lr_decay * max(0, int(progress["step_count"]) - 1)),
            "clipped": False,
            "raw_grad": (0.0, 0.0, 0.0),
            "applied_grad": (0.0, 0.0, 0.0),
            "updated_params": stored_params,
            "idempotent_replay": True,
        }
        coverage = build_coverage(
            session.policy.expected_regions,
            (str(r["region_code"]) for r in rows),
            session.policy.min_region_coverage,
        )
        return SessionFinalizationReport(
            session_id=session.session_id,
            status=str(session.status or "COMPLETE"),
            replayed=replayed,
            rule_version=rule.version_id,
            lock_rev=final_rev,
            digest_sha256=str(progress["digest_sha256"]) or fold.digest_sha256,
            active_count=fold.active_count,
            masked_count=fold.masked_count,
            stored_lot_count=len(rows),
            coverage=coverage,
            total_salvage_fp=fold.total_salvage_fp,
            total_salvage_cny=fold.total_salvage_cny,
            ranked_lots=tuple(asdict(r) for r in fold.ranked_lots),
            step_update=step_dict,
            skew_assessment=asdict(skew_report.assessment),
            attenuated_total_salvage_cny=skew_report.attenuated_total_salvage_cny,
            ledger_commit={"replay": True, "ledger_stats": self._ledger.session_ledger_stats(session.session_id)},
            admission_counts=self._ledger.session_status_counts(session.session_id),
        )

    # ------------------------------------------------------------------
    # Restart recovery and convenience driving
    # ------------------------------------------------------------------

    def resume_session(self, session_id: str) -> SessionResumeReport:
        """Recover persisted session state after a restart; never mutates progress."""
        session = self.get_session(session_id)
        batches = self._ledger.list_session_batches(session.session_id)
        rows = self._ledger.load_session_lot_rows(session.session_id)
        counts = self._ledger.session_status_counts(session.session_id)
        coverage = build_coverage(
            session.policy.expected_regions,
            (str(r["region_code"]) for r in rows),
            session.policy.min_region_coverage,
        )
        progress_row = self._ledger.get_session_progress(session.session_id)
        progress = dict(progress_row) if progress_row is not None else None
        finalization: Optional[Dict[str, Any]] = None
        replayed_finalization = False
        if progress is not None and int(progress["finalized"]) == 1:
            report = self._build_final_report(session, progress, replayed=True)
            finalization = report.to_dict()
            replayed_finalization = True
        return SessionResumeReport(
            session_id=session.session_id,
            status=session.status,
            replayed_finalization=replayed_finalization,
            committed_batch_ids=tuple(str(b["batch_id"]) for b in batches),
            batch_count=len(batches),
            lot_count=len(rows),
            admission_counts=counts,
            coverage=coverage,
            progress=progress,
            finalization=finalization,
        )

    def drive_batches(
        self,
        session_id: str,
        planned_batches: Sequence[Tuple[str, Sequence[AuctionLotRecord | Mapping[str, Any]]]],
        *,
        finalize: bool = True,
        force_finalize: bool = False,
    ) -> Tuple[Tuple[BatchSubmissionReceipt, ...], Optional[SessionFinalizationReport]]:
        """Submit a planned batch list (safe to re-run after restart) and optionally finalize."""
        receipts: list[BatchSubmissionReceipt] = []
        for batch_id, batch_lots in planned_batches:
            receipts.append(self.submit_batch(session_id, batch_lots, batch_id=str(batch_id)))
        report = self.finalize_session(session_id, force=force_finalize) if finalize else None
        return tuple(receipts), report


# Convenience aliases matching the domain language used in the task narrative.
BatchSessionService = BatchSessionEngine
BatchSessionCoordinator = BatchSessionEngine
SplitBatchAggregator = BatchSessionEngine
ValuationSessionEngine = BatchSessionEngine
SplitBatchSession = BatchSessionEngine
