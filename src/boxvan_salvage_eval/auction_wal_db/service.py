"""SQLite WAL persistence engine for depreciation rules, optimistic locks, and shard ledger."""

import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .contracts import (
    CheckpointRecord,
    DepreciationRule,
    LedgerEntry,
    LedgerSummary,
    LedgerWriteResult,
    OptimisticLockError,
    RetractReceipt,
    RollbackReceipt,
    RuleNotFoundError,
)


class AuctionWalLedger:
    """Transactional SQLite WAL store for box-van salvage rule versions and lot receipts."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_wal()
        self._init_schema()

    def _configure_wal(self) -> None:
        cur = self._conn.cursor()
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA busy_timeout=5000;")

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS depreciation_rules (
                version_id TEXT PRIMARY KEY,
                base_salvage_ratio REAL NOT NULL,
                mileage_decay_rate REAL NOT NULL,
                axle_age_penalty REAL NOT NULL,
                skew_threshold REAL NOT NULL,
                clip_norm REAL NOT NULL,
                lr_step REAL NOT NULL,
                lr_decay REAL NOT NULL,
                active_flag INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS wal_lock_state (
                lock_id INTEGER PRIMARY KEY CHECK (lock_id = 1),
                lock_rev INTEGER NOT NULL,
                active_version TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lot_ledger (
                entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                idempotency_key TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                lot_id TEXT NOT NULL,
                region_code TEXT NOT NULL,
                rule_version TEXT NOT NULL,
                status TEXT NOT NULL,
                score_fp INTEGER NOT NULL,
                weight_fp INTEGER NOT NULL,
                payload_hash TEXT NOT NULL,
                created_at REAL NOT NULL,
                UNIQUE(idempotency_key, lot_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS idempotency_receipts (
                idempotency_key TEXT PRIMARY KEY,
                shard_id TEXT NOT NULL,
                rule_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                inserted_count INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS accum_checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                rule_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                step_count INTEGER NOT NULL,
                total_weight_fp INTEGER NOT NULL,
                grad_vec_json TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def journal_mode(self) -> str:
        """Return active SQLite journal mode."""
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def seed_default_rule(self, rule: DepreciationRule) -> int:
        """Insert initial depreciation rule and lock state if empty; return current lock_rev."""
        rule.validate()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            state = cur.execute("SELECT lock_rev FROM wal_lock_state WHERE lock_id = 1").fetchone()
            if state is not None:
                cur.execute("COMMIT;")
                return int(state["lock_rev"])
            now = time.time()
            cur.execute(
                """
                INSERT INTO depreciation_rules (
                    version_id, base_salvage_ratio, mileage_decay_rate,
                    axle_age_penalty, skew_threshold, clip_norm,
                    lr_step, lr_decay, active_flag, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    rule.version_id,
                    rule.base_salvage_ratio,
                    rule.mileage_decay_rate,
                    rule.axle_age_penalty,
                    rule.skew_threshold,
                    rule.clip_norm,
                    rule.lr_step,
                    rule.lr_decay,
                    now,
                ),
            )
            cur.execute(
                """
                INSERT INTO wal_lock_state (lock_id, lock_rev, active_version, updated_at)
                VALUES (1, 1, ?, ?)
                """,
                (rule.version_id, now),
            )
            cur.execute("COMMIT;")
            return 1
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def publish_rule(self, rule: DepreciationRule, expected_lock_rev: int) -> int:
        """Publish a new rule version and activate it under optimistic lock protection."""
        rule.validate()
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, _ = self._require_lock_rev(cur, expected_lock_rev)
            now = time.time()
            cur.execute("UPDATE depreciation_rules SET active_flag = 0")
            cur.execute(
                """
                INSERT INTO depreciation_rules (
                    version_id, base_salvage_ratio, mileage_decay_rate,
                    axle_age_penalty, skew_threshold, clip_norm,
                    lr_step, lr_decay, active_flag, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(version_id) DO UPDATE SET
                    base_salvage_ratio = excluded.base_salvage_ratio,
                    mileage_decay_rate = excluded.mileage_decay_rate,
                    axle_age_penalty = excluded.axle_age_penalty,
                    skew_threshold = excluded.skew_threshold,
                    clip_norm = excluded.clip_norm,
                    lr_step = excluded.lr_step,
                    lr_decay = excluded.lr_decay,
                    active_flag = 1
                """,
                (
                    rule.version_id,
                    rule.base_salvage_ratio,
                    rule.mileage_decay_rate,
                    rule.axle_age_penalty,
                    rule.skew_threshold,
                    rule.clip_norm,
                    rule.lr_step,
                    rule.lr_decay,
                    now,
                ),
            )
            new_rev = lock_rev + 1
            cur.execute(
                "UPDATE wal_lock_state SET lock_rev = ?, active_version = ?, updated_at = ? WHERE lock_id = 1",
                (new_rev, rule.version_id, now),
            )
            cur.execute(
                "UPDATE accum_checkpoints SET status = 'STALE', updated_at = ? WHERE rule_version != ?",
                (now, rule.version_id),
            )
            cur.execute("COMMIT;")
            return new_rev
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def rollback_rule(self, target_version: str, expected_lock_rev: int) -> RollbackReceipt:
        """Roll back to a prior depreciation rule version and isolate stale checkpoints."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, prev_version = self._require_lock_rev(cur, expected_lock_rev)
            target = cur.execute(
                "SELECT version_id FROM depreciation_rules WHERE version_id = ?",
                (target_version,),
            ).fetchone()
            if target is None:
                raise RuleNotFoundError(f"Unknown depreciation rule version: {target_version}")
            now = time.time()
            cur.execute("UPDATE depreciation_rules SET active_flag = 0")
            cur.execute(
                "UPDATE depreciation_rules SET active_flag = 1 WHERE version_id = ?",
                (target_version,),
            )
            new_rev = lock_rev + 1
            cur.execute(
                "UPDATE wal_lock_state SET lock_rev = ?, active_version = ?, updated_at = ? WHERE lock_id = 1",
                (new_rev, target_version, now),
            )
            cur.execute(
                "UPDATE accum_checkpoints SET status = 'STALE', updated_at = ? WHERE status = 'ACTIVE'",
                (now,),
            )
            stale_count = max(0, int(cur.rowcount))
            cur.execute("COMMIT;")
            return RollbackReceipt(
                previous_version=prev_version,
                active_version=target_version,
                lock_rev=new_rev,
                stale_checkpoints_marked=stale_count,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def get_active_rule(self) -> Tuple[DepreciationRule, int]:
        """Return currently active DepreciationRule alongside current lock revision."""
        state = self._conn.execute(
            "SELECT lock_rev, active_version FROM wal_lock_state WHERE lock_id = 1"
        ).fetchone()
        if state is None:
            raise RuleNotFoundError("No active rule seeded in wal_lock_state")
        row = self._conn.execute(
            "SELECT * FROM depreciation_rules WHERE version_id = ?",
            (state["active_version"],),
        ).fetchone()
        if row is None:
            raise RuleNotFoundError(f"Active rule missing: {state['active_version']}")
        return self._row_to_rule(row), int(state["lock_rev"])

    def list_rules(self) -> Dict[str, object]:
        """List all persisted depreciation rule versions and active status."""
        rows = self._conn.execute(
            "SELECT * FROM depreciation_rules ORDER BY created_at ASC, version_id ASC"
        ).fetchall()
        state = self._conn.execute(
            "SELECT lock_rev, active_version FROM wal_lock_state WHERE lock_id = 1"
        ).fetchone()
        return {
            "lock_rev": int(state["lock_rev"]) if state else 0,
            "active_version": str(state["active_version"]) if state else "",
            "rules": [
                {
                    "version_id": str(r["version_id"]),
                    "base_salvage_ratio": float(r["base_salvage_ratio"]),
                    "mileage_decay_rate": float(r["mileage_decay_rate"]),
                    "axle_age_penalty": float(r["axle_age_penalty"]),
                    "skew_threshold": float(r["skew_threshold"]),
                    "clip_norm": float(r["clip_norm"]),
                    "lr_step": float(r["lr_step"]),
                    "lr_decay": float(r["lr_decay"]),
                    "active": bool(r["active_flag"]),
                }
                for r in rows
            ],
        }

    def record_lot_evaluations(
        self,
        idempotency_key: str,
        shard_id: str,
        rule_version: str,
        expected_lock_rev: int,
        entries: Sequence[LedgerEntry],
    ) -> LedgerWriteResult:
        """Persist evaluated shard lots atomically with idempotency and optimistic locking."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            prior = cur.execute(
                "SELECT * FROM idempotency_receipts WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if prior is not None:
                cur.execute("COMMIT;")
                return LedgerWriteResult(
                    idempotency_key=idempotency_key,
                    shard_id=str(prior["shard_id"]),
                    rule_version=str(prior["rule_version"]),
                    lock_rev=int(prior["lock_rev"]),
                    inserted_count=int(prior["inserted_count"]),
                    idempotent_replay=True,
                )
            lock_rev, active_version = self._require_lock_rev(cur, expected_lock_rev)
            if rule_version != active_version:
                raise OptimisticLockError(
                    f"Rule mismatch: expected active {active_version}, got {rule_version}"
                )
            now = time.time()
            for entry in entries:
                cur.execute(
                    """
                    INSERT INTO lot_ledger (
                        idempotency_key, shard_id, lot_id, region_code,
                        rule_version, status, score_fp, weight_fp, payload_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'APPLIED', ?, ?, ?, ?)
                    """,
                    (
                        idempotency_key,
                        shard_id,
                        entry.lot_id,
                        entry.region_code,
                        rule_version,
                        entry.score_fp,
                        entry.weight_fp,
                        entry.payload_hash,
                        now,
                    ),
                )
            new_rev = lock_rev + 1
            cur.execute(
                "UPDATE wal_lock_state SET lock_rev = ?, updated_at = ? WHERE lock_id = 1",
                (new_rev, now),
            )
            cur.execute(
                """
                INSERT INTO idempotency_receipts (
                    idempotency_key, shard_id, rule_version, lock_rev, inserted_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (idempotency_key, shard_id, rule_version, new_rev, len(entries), now),
            )
            cur.execute("COMMIT;")
            return LedgerWriteResult(
                idempotency_key=idempotency_key,
                shard_id=shard_id,
                rule_version=rule_version,
                lock_rev=new_rev,
                inserted_count=len(entries),
                idempotent_replay=False,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def retract_shard(self, shard_id: str, expected_lock_rev: int) -> RetractReceipt:
        """Retract previously applied lots for a late or corrected shard."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, _ = self._require_lock_rev(cur, expected_lock_rev)
            rows = cur.execute(
                """
                SELECT lot_id, score_fp, weight_fp FROM lot_ledger
                WHERE shard_id = ? AND status = 'APPLIED'
                ORDER BY lot_id ASC
                """,
                (shard_id,),
            ).fetchall()
            now = time.time()
            cur.execute(
                "UPDATE lot_ledger SET status = 'RETRACTED' WHERE shard_id = ? AND status = 'APPLIED'",
                (shard_id,),
            )
            new_rev = lock_rev + 1
            cur.execute(
                "UPDATE wal_lock_state SET lock_rev = ?, updated_at = ? WHERE lock_id = 1",
                (new_rev, now),
            )
            cur.execute("COMMIT;")
            lot_ids = tuple(str(r["lot_id"]) for r in rows)
            score_sum = sum(int(r["score_fp"]) for r in rows)
            weight_sum = sum(int(r["weight_fp"]) for r in rows)
            return RetractReceipt(
                shard_id=shard_id,
                lock_rev=new_rev,
                retracted_count=len(rows),
                retracted_lot_ids=lot_ids,
                retracted_score_fp=score_sum,
                retracted_weight_fp=weight_sum,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def save_checkpoint(
        self,
        checkpoint_id: str,
        rule_version: str,
        expected_lock_rev: int,
        step_count: int,
        total_weight_fp: int,
        grad_vector: Sequence[float],
    ) -> CheckpointRecord:
        """Persist an accumulator checkpoint bound to the active rule and lock rev."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, active_version = self._require_lock_rev(cur, expected_lock_rev)
            if rule_version != active_version:
                raise OptimisticLockError(
                    f"Cannot save checkpoint for inactive rule {rule_version} (active={active_version})"
                )
            now = time.time()
            cur.execute(
                """
                INSERT INTO accum_checkpoints (
                    checkpoint_id, rule_version, lock_rev, step_count,
                    total_weight_fp, grad_vec_json, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
                ON CONFLICT(checkpoint_id) DO UPDATE SET
                    rule_version = excluded.rule_version,
                    lock_rev = excluded.lock_rev,
                    step_count = excluded.step_count,
                    total_weight_fp = excluded.total_weight_fp,
                    grad_vec_json = excluded.grad_vec_json,
                    status = 'ACTIVE',
                    updated_at = excluded.updated_at
                """,
                (
                    checkpoint_id,
                    rule_version,
                    lock_rev,
                    step_count,
                    total_weight_fp,
                    json.dumps(list(grad_vector)),
                    now,
                ),
            )
            cur.execute("COMMIT;")
            return CheckpointRecord(
                checkpoint_id=checkpoint_id,
                rule_version=rule_version,
                lock_rev=lock_rev,
                step_count=step_count,
                total_weight_fp=total_weight_fp,
                grad_vector=tuple(float(v) for v in grad_vector),
                status="ACTIVE",
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def get_active_checkpoint(self, checkpoint_id: str) -> Optional[CheckpointRecord]:
        """Return checkpoint only if it is ACTIVE and matches the current active rule."""
        state = self._conn.execute(
            "SELECT active_version FROM wal_lock_state WHERE lock_id = 1"
        ).fetchone()
        if state is None:
            return None
        row = self._conn.execute(
            """
            SELECT * FROM accum_checkpoints
            WHERE checkpoint_id = ? AND status = 'ACTIVE' AND rule_version = ?
            """,
            (checkpoint_id, state["active_version"]),
        ).fetchone()
        if row is None:
            return None
        vec = tuple(float(v) for v in json.loads(row["grad_vec_json"]))
        return CheckpointRecord(
            checkpoint_id=str(row["checkpoint_id"]),
            rule_version=str(row["rule_version"]),
            lock_rev=int(row["lock_rev"]),
            step_count=int(row["step_count"]),
            total_weight_fp=int(row["total_weight_fp"]),
            grad_vector=vec,
            status=str(row["status"]),
        )

    def active_ledger_summary(self) -> LedgerSummary:
        """Compute current APPLIED vs RETRACTED summary directly from SQLite WAL."""
        state = self._conn.execute(
            "SELECT lock_rev, active_version FROM wal_lock_state WHERE lock_id = 1"
        ).fetchone()
        active_version = str(state["active_version"]) if state else ""
        lock_rev = int(state["lock_rev"]) if state else 0
        applied = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt, COALESCE(SUM(score_fp), 0) AS s_fp, COALESCE(SUM(weight_fp), 0) AS w_fp
            FROM lot_ledger WHERE status = 'APPLIED' AND rule_version = ?
            """,
            (active_version,),
        ).fetchone()
        retracted = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM lot_ledger WHERE status = 'RETRACTED'"
        ).fetchone()
        return LedgerSummary(
            active_version=active_version,
            lock_rev=lock_rev,
            applied_count=int(applied["cnt"]) if applied else 0,
            retracted_count=int(retracted["cnt"]) if retracted else 0,
            total_score_fp=int(applied["s_fp"]) if applied else 0,
            total_weight_fp=int(applied["w_fp"]) if applied else 0,
        )

    def _require_lock_rev(self, cur: sqlite3.Cursor, expected_lock_rev: int) -> Tuple[int, str]:
        row = cur.execute(
            "SELECT lock_rev, active_version FROM wal_lock_state WHERE lock_id = 1"
        ).fetchone()
        if row is None:
            raise RuleNotFoundError("wal_lock_state is uninitialized")
        actual = int(row["lock_rev"])
        if actual != expected_lock_rev:
            raise OptimisticLockError(
                f"Optimistic lock conflict: expected lock_rev={expected_lock_rev}, actual={actual}"
            )
        return actual, str(row["active_version"])

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> DepreciationRule:
        return DepreciationRule(
            version_id=str(row["version_id"]),
            base_salvage_ratio=float(row["base_salvage_ratio"]),
            mileage_decay_rate=float(row["mileage_decay_rate"]),
            axle_age_penalty=float(row["axle_age_penalty"]),
            skew_threshold=float(row["skew_threshold"]),
            clip_norm=float(row["clip_norm"]),
            lr_step=float(row["lr_step"]),
            lr_decay=float(row["lr_decay"]),
        )
