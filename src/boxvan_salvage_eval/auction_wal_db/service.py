"""SQLite WAL persistence engine for depreciation rules, optimistic locks, and shard ledger."""

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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
        # Serialize write transactions on this shared connection (e.g. ThreadingHTTPServer).
        self._write_lock = threading.RLock()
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
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS valuation_sessions (
                session_id TEXT PRIMARY KEY,
                cutoff_ts INTEGER NOT NULL,
                expected_regions_json TEXT NOT NULL DEFAULT '[]',
                policy_json TEXT NOT NULL DEFAULT '{}',
                pin_scope TEXT NOT NULL DEFAULT 'session',
                rule_version TEXT NOT NULL,
                rule_snapshot_json TEXT NOT NULL DEFAULT '{}',
                lock_rev INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'OPEN',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                completed_at REAL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS session_batches (
                session_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                shard_tag TEXT NOT NULL,
                arrival_seq INTEGER NOT NULL,
                rule_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                received_count INTEGER NOT NULL,
                stored_count INTEGER NOT NULL,
                duplicate_count INTEGER NOT NULL DEFAULT 0,
                decisions_json TEXT NOT NULL DEFAULT '[]',
                created_at REAL NOT NULL,
                PRIMARY KEY (session_id, batch_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS session_lots (
                session_id TEXT NOT NULL,
                lot_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                arrival_seq INTEGER NOT NULL,
                region_code TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                raw_json TEXT NOT NULL,
                mask INTEGER NOT NULL,
                mask_reason TEXT NOT NULL,
                rule_version TEXT NOT NULL,
                admission_status TEXT NOT NULL,
                admission_reason TEXT NOT NULL DEFAULT '',
                admitted INTEGER NOT NULL DEFAULT 0,
                quote_score_fp INTEGER NOT NULL DEFAULT 0,
                quote_weight_fp INTEGER NOT NULL DEFAULT 0,
                quote_digest TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL,
                PRIMARY KEY (session_id, lot_id)
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_lots_session "
            "ON session_lots(session_id, admission_status)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_lots_batch "
            "ON session_lots(session_id, batch_id)"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS session_progress (
                session_id TEXT PRIMARY KEY,
                rule_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                step_count INTEGER NOT NULL,
                applied_lot_count INTEGER NOT NULL,
                params_json TEXT NOT NULL,
                digest_sha256 TEXT NOT NULL DEFAULT '',
                finalized INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        # Forward-compatible columns for session-scoped ledger mirroring.
        lot_cols = {str(r["name"]) for r in cur.execute("PRAGMA table_info(lot_ledger)").fetchall()}
        for column, declaration in (
            ("session_id", "TEXT NOT NULL DEFAULT ''"),
            ("ranking_scope", "TEXT NOT NULL DEFAULT 'FULL'"),
            ("ranking_authoritative", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if column not in lot_cols:
                cur.execute(f"ALTER TABLE lot_ledger ADD COLUMN {column} {declaration}")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_lot_ledger_session_lot "
            "ON lot_ledger(session_id, lot_id)"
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

    # ------------------------------------------------------------------
    # Split-batch valuation session persistence (resume / exactly-once)
    # ------------------------------------------------------------------

    def get_rule(self, version_id: str) -> DepreciationRule:
        """Return a persisted rule version (active or historical) by id."""
        row = self._conn.execute(
            "SELECT * FROM depreciation_rules WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if row is None:
            raise RuleNotFoundError(f"Unknown depreciation rule version: {version_id}")
        return self._row_to_rule(row)

    def create_valuation_session(
        self,
        *,
        session_id: str,
        cutoff_ts: int,
        expected_regions_json: str,
        policy_json: str,
        pin_scope: str,
        rule: DepreciationRule,
        lock_rev: int,
    ) -> Tuple[Dict[str, object], bool]:
        """Insert a session row; re-opening an existing session returns it unchanged."""
        now = time.time()
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO valuation_sessions (
                session_id, cutoff_ts, expected_regions_json, policy_json, pin_scope,
                rule_version, rule_snapshot_json, lock_rev, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
            ON CONFLICT(session_id) DO NOTHING
            """,
            (
                session_id,
                int(cutoff_ts),
                expected_regions_json,
                policy_json,
                pin_scope,
                rule.version_id,
                json.dumps(
                    {
                        "version_id": rule.version_id,
                        "base_salvage_ratio": rule.base_salvage_ratio,
                        "mileage_decay_rate": rule.mileage_decay_rate,
                        "axle_age_penalty": rule.axle_age_penalty,
                        "skew_threshold": rule.skew_threshold,
                        "clip_norm": rule.clip_norm,
                        "lr_step": rule.lr_step,
                        "lr_decay": rule.lr_decay,
                    },
                    sort_keys=True,
                ),
                int(lock_rev),
                now,
                now,
            ),
        )
        created = cur.rowcount > 0
        row = self.get_valuation_session(session_id)
        if row is None:  # pragma: no cover - defensive
            raise RuleNotFoundError(f"valuation session vanished: {session_id}")
        return row, created

    def get_valuation_session(self, session_id: str) -> Optional[Dict[str, object]]:
        row = self._conn.execute(
            "SELECT * FROM valuation_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_session_batches(self, session_id: str) -> List[Dict[str, object]]:
        rows = self._conn.execute(
            "SELECT * FROM session_batches WHERE session_id = ? ORDER BY arrival_seq ASC, batch_id ASC",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_session_batch(self, session_id: str, batch_id: str) -> Optional[Dict[str, object]]:
        row = self._conn.execute(
            "SELECT * FROM session_batches WHERE session_id = ? AND batch_id = ?",
            (session_id, batch_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def load_session_lot_rows(self, session_id: str) -> List[Dict[str, object]]:
        rows = self._conn.execute(
            "SELECT * FROM session_lots WHERE session_id = ? ORDER BY arrival_seq ASC, lot_id ASC",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def session_arrived_regions(self, session_id: str) -> List[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT region_code FROM session_lots WHERE session_id = ? ORDER BY region_code ASC",
            (session_id,),
        ).fetchall()
        return [str(r["region_code"]) for r in rows]

    def session_status_counts(self, session_id: str) -> Dict[str, int]:
        rows = self._conn.execute(
            "SELECT admission_status, COUNT(*) AS cnt FROM session_lots "
            "WHERE session_id = ? GROUP BY admission_status",
            (session_id,),
        ).fetchall()
        return {str(r["admission_status"]): int(r["cnt"]) for r in rows}

    def session_ledger_lot_keys(self, session_id: str) -> Dict[str, str]:
        rows = self._conn.execute(
            "SELECT lot_id, idempotency_key FROM lot_ledger WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        return {str(r["lot_id"]): str(r["idempotency_key"]) for r in rows}

    def session_ledger_stats(self, session_id: str) -> Dict[str, int]:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS rows_cnt,
                   COUNT(DISTINCT lot_id) AS lots_cnt,
                   COALESCE(SUM(CASE WHEN dup_cnt > 1 THEN 1 ELSE 0 END), 0) AS dup_lots
            FROM (
                SELECT lot_id, COUNT(*) AS dup_cnt
                FROM lot_ledger WHERE session_id = ? AND status = 'APPLIED'
                GROUP BY lot_id
            )
            """,
            (session_id,),
        ).fetchone()
        total = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM lot_ledger WHERE session_id = ? AND status = 'APPLIED'",
            (session_id,),
        ).fetchone()
        return {
            "ledger_rows": int(total["cnt"]) if total else 0,
            "distinct_lots": int(row["lots_cnt"]) if row else 0,
            "duplicate_lot_groups": int(row["dup_lots"]) if row else 0,
        }

    def get_session_progress(self, session_id: str) -> Optional[Dict[str, object]]:
        row = self._conn.execute(
            "SELECT * FROM session_progress WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def commit_session_batch(
        self,
        *,
        session_id: str,
        batch_id: str,
        idempotency_key: str,
        shard_tag: str,
        rule_version: str,
        pin_lock_rev: int,
        received_count: int,
        lot_rows: Sequence[Mapping[str, object]],
        ledger_entries: Sequence[Mapping[str, object]],
        decisions_json: str,
    ) -> Dict[str, object]:
        """Serialize same-connection batch commits under the write lock."""
        with self._write_lock:
            return self._commit_session_batch(
                session_id=session_id,
                batch_id=batch_id,
                idempotency_key=idempotency_key,
                shard_tag=shard_tag,
                rule_version=rule_version,
                pin_lock_rev=pin_lock_rev,
                received_count=received_count,
                lot_rows=lot_rows,
                ledger_entries=ledger_entries,
                decisions_json=decisions_json,
            )

    def _commit_session_batch(
        self,
        *,
        session_id: str,
        batch_id: str,
        idempotency_key: str,
        shard_tag: str,
        rule_version: str,
        pin_lock_rev: int,
        received_count: int,
        lot_rows: Sequence[Mapping[str, object]],
        ledger_entries: Sequence[Mapping[str, object]],
        decisions_json: str,
    ) -> Dict[str, object]:
        """Atomically persist one arrival batch: lots, adjudication, and ledger quotes.

        The batch is the atomic version-pinning unit: every row committed here carries
        the single pinned ``rule_version`` captured before evaluation. Lot-level primary
        key dedups re-deliveries across batches; the batch primary key makes retries
        idempotent.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(6):
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                prior_batch = cur.execute(
                    "SELECT batch_id FROM session_batches WHERE session_id = ? AND batch_id = ?",
                    (session_id, batch_id),
                ).fetchone()
                if prior_batch is not None:
                    cur.execute("COMMIT;")
                    return {"replay": True, "arrival_seq": 0, "stored_count": 0,
                            "duplicate_count": len(lot_rows), "ledger_inserted": 0}

                seq_row = cur.execute(
                    "SELECT COALESCE(MAX(arrival_seq), 0) + 1 AS next_seq "
                    "FROM session_batches WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                arrival_seq = int(seq_row["next_seq"])
                now = time.time()

                existing = {
                    str(r["lot_id"])
                    for r in cur.execute(
                        "SELECT lot_id FROM session_lots WHERE session_id = ?",
                        (session_id,),
                    ).fetchall()
                }
                new_rows = [row for row in lot_rows if str(row["lot_id"]) not in existing]
                duplicate_count = len(lot_rows) - len(new_rows)

                cur.execute(
                    """
                    INSERT INTO session_batches (
                        session_id, batch_id, idempotency_key, shard_tag, arrival_seq,
                        rule_version, lock_rev, received_count, stored_count,
                        duplicate_count, decisions_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        batch_id,
                        idempotency_key,
                        shard_tag,
                        arrival_seq,
                        rule_version,
                        int(pin_lock_rev),
                        int(received_count),
                        len(new_rows),
                        duplicate_count,
                        decisions_json,
                        now,
                    ),
                )
                lot_params = [
                    (
                        session_id,
                        str(row["lot_id"]),
                        batch_id,
                        arrival_seq,
                        str(row["region_code"]),
                        str(row["shard_id"]),
                        str(row["raw_json"]),
                        int(row["mask"]),
                        str(row["mask_reason"]),
                        str(row["rule_version"]),
                        str(row["admission_status"]),
                        str(row.get("admission_reason", "")),
                        int(row.get("admitted", 0)),
                        int(row.get("quote_score_fp", 0)),
                        int(row.get("quote_weight_fp", 0)),
                        str(row.get("quote_digest", "")),
                        now,
                    )
                    for row in new_rows
                ]
                if lot_params:
                    cur.executemany(
                        """
                        INSERT INTO session_lots (
                            session_id, lot_id, batch_id, arrival_seq, region_code, shard_id,
                            raw_json, mask, mask_reason, rule_version, admission_status,
                            admission_reason, admitted, quote_score_fp, quote_weight_fp,
                            quote_digest, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        lot_params,
                    )

                new_lot_ids = {str(row["lot_id"]) for row in new_rows}
                ledger_params = [
                    (
                        idempotency_key,
                        str(entry.get("shard_id", shard_tag)),
                        str(entry["lot_id"]),
                        str(entry["region_code"]),
                        rule_version,
                        int(entry["score_fp"]),
                        int(entry["weight_fp"]),
                        str(entry["payload_hash"]),
                        now,
                        session_id,
                        str(entry.get("ranking_scope", "BATCH_STABLE")),
                    )
                    for entry in ledger_entries
                    if str(entry["lot_id"]) in new_lot_ids
                ]
                if ledger_params:
                    cur.executemany(
                        """
                        INSERT INTO lot_ledger (
                            idempotency_key, shard_id, lot_id, region_code, rule_version,
                            status, score_fp, weight_fp, payload_hash, created_at,
                            session_id, ranking_scope, ranking_authoritative
                        ) VALUES (?, ?, ?, ?, ?, 'APPLIED', ?, ?, ?, ?, ?, ?, 0)
                        """,
                        ledger_params,
                    )
                inserted_ledger = len(ledger_params)

                cur.execute(
                    """
                    INSERT INTO idempotency_receipts (
                        idempotency_key, shard_id, rule_version, lock_rev,
                        inserted_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(idempotency_key) DO NOTHING
                    """,
                    (
                        idempotency_key,
                        shard_tag,
                        rule_version,
                        int(pin_lock_rev),
                        inserted_ledger,
                        now,
                    ),
                )
                cur.execute(
                    "UPDATE valuation_sessions SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
                cur.execute("COMMIT;")
                return {
                    "replay": False,
                    "arrival_seq": arrival_seq,
                    "stored_count": len(new_rows),
                    "duplicate_count": duplicate_count,
                    "ledger_inserted": inserted_ledger,
                }
            except sqlite3.OperationalError as exc:  # pragma: no cover - lock retry path
                last_exc = exc
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                    raise
                time.sleep(0.02 * (attempt + 1))
        raise OptimisticLockError(f"session batch commit blocked by SQLite lock: {last_exc}")

    def commit_session_finalization(
        self,
        *,
        session_id: str,
        rule_version: str,
        lock_rev: int,
        digest: str,
        step_count: int,
        applied_lot_count: int,
        params: Sequence[float],
        lot_updates: Sequence[Mapping[str, object]],
        final_ledger_rows: Sequence[Mapping[str, object]],
        checkpoint_id: str,
        total_weight_fp: int,
    ) -> Dict[str, object]:
        """Serialize same-connection finalization commits under the write lock."""
        with self._write_lock:
            return self._commit_session_finalization(
                session_id=session_id,
                rule_version=rule_version,
                lock_rev=lock_rev,
                digest=digest,
                step_count=step_count,
                applied_lot_count=applied_lot_count,
                params=params,
                lot_updates=lot_updates,
                final_ledger_rows=final_ledger_rows,
                checkpoint_id=checkpoint_id,
                total_weight_fp=total_weight_fp,
            )

    def _commit_session_finalization(
        self,
        *,
        session_id: str,
        rule_version: str,
        lock_rev: int,
        digest: str,
        step_count: int,
        applied_lot_count: int,
        params: Sequence[float],
        lot_updates: Sequence[Mapping[str, object]],
        final_ledger_rows: Sequence[Mapping[str, object]],
        checkpoint_id: str,
        total_weight_fp: int,
    ) -> Dict[str, object]:
        """Atomically publish authoritative 齐批 ranking, progress, and ledger reconciliation."""
        last_exc: Optional[Exception] = None
        for attempt in range(6):
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                progress = cur.execute(
                    "SELECT finalized FROM session_progress WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if progress is not None and int(progress["finalized"]) == 1:
                    cur.execute("COMMIT;")
                    return {"replay": True, "weight_updated": 0, "ledger_inserted": 0}

                now = time.time()
                session_update_params = [
                    (
                        int(update["quote_weight_fp"]),
                        str(update["quote_digest"]),
                        str(update["admission_status"]),
                        str(update["admission_reason"]),
                        int(update["admitted"]),
                        now,
                        session_id,
                        str(update["lot_id"]),
                    )
                    for update in lot_updates
                ]
                if session_update_params:
                    cur.executemany(
                        """
                        UPDATE session_lots SET
                            quote_weight_fp = ?, quote_digest = ?,
                            admission_status = ?, admission_reason = ?, admitted = ?,
                            updated_at = ?
                        WHERE session_id = ? AND lot_id = ?
                        """,
                        session_update_params,
                    )
                ledger_update_params = [
                    (
                        int(update["quote_weight_fp"]),
                        digest[:16],
                        session_id,
                        str(update["lot_id"]),
                    )
                    for update in lot_updates
                ]
                if ledger_update_params:
                    cur.executemany(
                        """
                        UPDATE lot_ledger SET weight_fp = ?, payload_hash = ?,
                            ranking_authoritative = 1
                        WHERE session_id = ? AND lot_id = ? AND status = 'APPLIED'
                        """,
                        ledger_update_params,
                    )
                weight_updated = len(lot_updates)

                existing_keys = {
                    str(r["lot_id"])
                    for r in cur.execute(
                        "SELECT lot_id FROM lot_ledger WHERE session_id = ?",
                        (session_id,),
                    ).fetchall()
                }
                final_key = f"session:{session_id}:final"
                final_insert_params = [
                    (
                        final_key,
                        str(entry.get("shard_id", "SESSION_FINAL")),
                        str(entry["lot_id"]),
                        str(entry["region_code"]),
                        rule_version,
                        int(entry["score_fp"]),
                        int(entry["weight_fp"]),
                        str(entry["payload_hash"]),
                        now,
                        session_id,
                    )
                    for entry in final_ledger_rows
                    if str(entry["lot_id"]) not in existing_keys
                ]
                if final_insert_params:
                    cur.executemany(
                        """
                        INSERT INTO lot_ledger (
                            idempotency_key, shard_id, lot_id, region_code, rule_version,
                            status, score_fp, weight_fp, payload_hash, created_at,
                            session_id, ranking_scope, ranking_authoritative
                        ) VALUES (?, ?, ?, ?, ?, 'APPLIED', ?, ?, ?, ?, ?, 'FINAL_AUTHORITATIVE', 1)
                        """,
                        final_insert_params,
                    )
                inserted_ledger = len(final_insert_params)

                cur.execute(
                    """
                    INSERT INTO idempotency_receipts (
                        idempotency_key, shard_id, rule_version, lock_rev,
                        inserted_count, created_at
                    ) VALUES (?, 'SESSION_FINAL', ?, ?, ?, ?)
                    ON CONFLICT(idempotency_key) DO NOTHING
                    """,
                    (final_key, rule_version, int(lock_rev), inserted_ledger, now),
                )
                cur.execute(
                    """
                    INSERT INTO session_progress (
                        session_id, rule_version, lock_rev, step_count,
                        applied_lot_count, params_json, digest_sha256,
                        finalized, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        rule_version = excluded.rule_version,
                        lock_rev = excluded.lock_rev,
                        step_count = excluded.step_count,
                        applied_lot_count = excluded.applied_lot_count,
                        params_json = excluded.params_json,
                        digest_sha256 = excluded.digest_sha256,
                        finalized = 1,
                        updated_at = excluded.updated_at
                    """,
                    (
                        session_id,
                        rule_version,
                        int(lock_rev),
                        int(step_count),
                        int(applied_lot_count),
                        json.dumps([float(v) for v in params]),
                        digest,
                        now,
                        now,
                    ),
                )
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
                        int(lock_rev),
                        int(step_count),
                        int(total_weight_fp),
                        json.dumps([float(v) for v in params]),
                        now,
                    ),
                )
                cur.execute(
                    "UPDATE valuation_sessions SET status = 'COMPLETE', completed_at = ?, "
                    "updated_at = ? WHERE session_id = ?",
                    (now, now, session_id),
                )
                cur.execute("COMMIT;")
                return {
                    "replay": False,
                    "weight_updated": weight_updated,
                    "ledger_inserted": inserted_ledger,
                }
            except sqlite3.OperationalError as exc:  # pragma: no cover - lock retry path
                last_exc = exc
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                    raise
                time.sleep(0.02 * (attempt + 1))
        raise OptimisticLockError(f"session finalization commit blocked by SQLite lock: {last_exc}")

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
