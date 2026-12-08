"""SQLite WAL optimistic-lock experiment store with atomic JSON export and read-only fallback."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize any JSON-compatible payload into deterministic UTF-8 bytes."""
    rendered = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return rendered.encode("utf-8")


def compute_canonical_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for canonical JSON payloads."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with Z suffix."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class StaleConfigVersionError(RuntimeError):
    """Raised when an optimistic-lock write encounters a newer persisted config version."""

    def __init__(
        self,
        config_key: str,
        expected_version: int,
        current_version: int,
        current_hash: str,
    ) -> None:
        self.config_key = config_key
        self.expected_version = expected_version
        self.current_version = current_version
        self.current_hash = current_hash
        self.error_code = "STALE_VERSION_CONFLICT"
        super().__init__(
            f"Stale config version for {config_key}: expected {expected_version}, "
            f"current is {current_version} (hash={current_hash[:12]})"
        )


@dataclass(frozen=True)
class ConfigVersionRecord:
    """Persisted experiment configuration version snapshot."""

    config_key: str
    version: int
    config_hash: str
    payload: dict[str, Any]
    change_reason: str
    updated_by: str
    updated_at_utc: str


@dataclass(frozen=True)
class AtomicExportResult:
    """Outcome of an atomic JSON export operation."""

    requested_path: str
    written_path: str
    content_hash: str
    degraded_storage: bool
    fallback_reason: str | None = None


def atomic_write_json(dest_path: str | Path, payload: Any) -> AtomicExportResult:
    """Write JSON atomically using temporary file + fsync + os.replace with tempdir fallback."""
    requested = Path(dest_path)
    raw_bytes = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    degraded = False
    fallback_reason: str | None = None
    target = requested

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_replace(target, raw_bytes)
    except OSError as exc:
        degraded = True
        fallback_reason = f"STORAGE_FALLBACK_TEMPDIR: {type(exc).__name__}: {exc}"
        digest = hashlib.sha256(str(requested).encode("utf-8")).hexdigest()[:10]
        fallback_dir = Path(tempfile.gettempdir()) / "tutor_match_ab_exports" / digest
        fallback_dir.mkdir(parents=True, exist_ok=True)
        target = fallback_dir / (requested.name or "export.json")
        _write_replace(target, raw_bytes)

    return AtomicExportResult(
        requested_path=str(requested),
        written_path=str(target),
        content_hash=content_hash,
        degraded_storage=degraded,
        fallback_reason=fallback_reason,
    )


def _write_replace(target: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class ExpWalStore:
    """SQLite WAL ledger enforcing BEGIN IMMEDIATE optimistic locking and read-only fallback."""

    def __init__(self, db_path: str | Path) -> None:
        self.requested_db_path = Path(db_path)
        self.degraded_storage = False
        self.storage_fallback_reason: str | None = None
        self.active_db_path = self._prepare_db_path(self.requested_db_path)
        self._init_schema()

    def _prepare_db_path(self, candidate: Path) -> Path:
        try:
            if candidate.exists() and candidate.is_dir():
                raise IsADirectoryError(f"Database path is a directory: {candidate}")
            candidate.parent.mkdir(parents=True, exist_ok=True)
            conn = self._open_raw_connection(candidate)
            try:
                conn.execute("CREATE TABLE IF NOT EXISTS _wal_probe (id INTEGER PRIMARY KEY)")
                conn.execute("DROP TABLE IF EXISTS _wal_probe")
            finally:
                conn.close()
            return candidate
        except (OSError, sqlite3.Error) as exc:
            self.degraded_storage = True
            self.storage_fallback_reason = f"STORAGE_FALLBACK_TEMPDIR: {type(exc).__name__}: {exc}"
            key = hashlib.sha256(str(candidate).encode("utf-8")).hexdigest()[:12]
            fallback_dir = Path(tempfile.gettempdir()) / "tutor_match_ab_wal" / key
            fallback_dir.mkdir(parents=True, exist_ok=True)
            name = candidate.name if candidate.name and candidate.name != "." else "state.sqlite3"
            return fallback_dir / name

    @staticmethod
    def _open_raw_connection(db_file: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(str(db_file), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def connect(self) -> sqlite3.Connection:
        """Open a WAL-configured SQLite connection with manual transaction control."""
        return self._open_raw_connection(self.active_db_path)

    def _init_schema(self) -> None:
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exp_config_versions (
                    config_key TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    change_reason TEXT NOT NULL,
                    updated_by TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exp_config_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    config_key TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    change_reason TEXT NOT NULL,
                    updated_by TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exp_rollback_vouchers (
                    voucher_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    layer_id TEXT NOT NULL,
                    control_variant TEXT NOT NULL,
                    config_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    voucher_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exp_audit_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    config_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL
                )
                """
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def get_config(self, config_key: str) -> ConfigVersionRecord | None:
        """Fetch the active configuration record for a given config_key."""
        conn = self.connect()
        try:
            row = conn.execute(
                """
                SELECT config_key, version, config_hash, payload_json,
                       change_reason, updated_by, updated_at_utc
                FROM exp_config_versions
                WHERE config_key = ?
                """,
                (config_key,),
            ).fetchone()
            if row is None:
                return None
            return ConfigVersionRecord(
                config_key=row["config_key"],
                version=int(row["version"]),
                config_hash=row["config_hash"],
                payload=json.loads(row["payload_json"]),
                change_reason=row["change_reason"],
                updated_by=row["updated_by"],
                updated_at_utc=row["updated_at_utc"],
            )
        finally:
            conn.close()

    def save_config_optimistic(
        self,
        config_key: str,
        expected_version: int,
        payload: dict[str, Any],
        change_reason: str,
        updated_by: str,
    ) -> ConfigVersionRecord:
        """Persist a new configuration version inside BEGIN IMMEDIATE with optimistic locking."""
        config_hash = compute_canonical_hash(payload)
        payload_json = canonical_json_bytes(payload).decode("utf-8")
        now_iso = utc_now_iso()

        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT version, config_hash FROM exp_config_versions WHERE config_key = ?",
                (config_key,),
            ).fetchone()

            if row is None:
                if expected_version != 0:
                    conn.execute("ROLLBACK")
                    raise StaleConfigVersionError(config_key, expected_version, 0, "")
                new_version = 1
                conn.execute(
                    """
                    INSERT INTO exp_config_versions (
                        config_key, version, config_hash, payload_json,
                        change_reason, updated_by, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (config_key, new_version, config_hash, payload_json, change_reason, updated_by, now_iso),
                )
            else:
                current_version = int(row["version"])
                current_hash = str(row["config_hash"])
                if current_version != expected_version:
                    conn.execute("ROLLBACK")
                    raise StaleConfigVersionError(config_key, expected_version, current_version, current_hash)
                new_version = current_version + 1
                cursor = conn.execute(
                    """
                    UPDATE exp_config_versions
                    SET version = ?, config_hash = ?, payload_json = ?,
                        change_reason = ?, updated_by = ?, updated_at_utc = ?
                    WHERE config_key = ? AND version = ?
                    """,
                    (
                        new_version,
                        config_hash,
                        payload_json,
                        change_reason,
                        updated_by,
                        now_iso,
                        config_key,
                        expected_version,
                    ),
                )
                if cursor.rowcount != 1:
                    conn.execute("ROLLBACK")
                    raise StaleConfigVersionError(config_key, expected_version, current_version, current_hash)

            conn.execute(
                """
                INSERT INTO exp_config_history (
                    config_key, version, config_hash, change_reason,
                    updated_by, updated_at_utc, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (config_key, new_version, config_hash, change_reason, updated_by, now_iso, payload_json),
            )
            conn.execute("COMMIT")
            return ConfigVersionRecord(
                config_key=config_key,
                version=new_version,
                config_hash=config_hash,
                payload=json.loads(payload_json),
                change_reason=change_reason,
                updated_by=updated_by,
                updated_at_utc=now_iso,
            )
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def list_config_history(self, config_key: str, limit: int = 20) -> list[dict[str, Any]]:
        """List historical configuration commits in reverse version order."""
        conn = self.connect()
        try:
            rows = conn.execute(
                """
                SELECT version, config_hash, change_reason, updated_by, updated_at_utc
                FROM exp_config_history
                WHERE config_key = ?
                ORDER BY version DESC
                LIMIT ?
                """,
                (config_key, max(1, limit)),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def record_rollback_voucher(
        self,
        voucher_id: str,
        experiment_id: str,
        layer_id: str,
        control_variant: str,
        config_version: int,
        config_hash: str,
        trigger_reason: str,
        voucher_payload: dict[str, Any],
    ) -> None:
        """Persist an idempotent circuit-breaker rollback voucher inside BEGIN IMMEDIATE."""
        now_iso = utc_now_iso()
        serialized = canonical_json_bytes(voucher_payload).decode("utf-8")
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR REPLACE INTO exp_rollback_vouchers (
                    voucher_id, experiment_id, layer_id, control_variant,
                    config_version, config_hash, trigger_reason, created_at_utc, voucher_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voucher_id,
                    experiment_id,
                    layer_id,
                    control_variant,
                    config_version,
                    config_hash,
                    trigger_reason,
                    now_iso,
                    serialized,
                ),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def list_rollback_vouchers(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve stored circuit-breaker rollback vouchers."""
        conn = self.connect()
        try:
            rows = conn.execute(
                """
                SELECT voucher_json
                FROM exp_rollback_vouchers
                ORDER BY created_at_utc DESC, voucher_id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
            return [json.loads(row["voucher_json"]) for row in rows]
        finally:
            conn.close()

    def record_audit_snapshot(
        self,
        snapshot_id: str,
        config_version: int,
        config_hash: str,
        snapshot_payload: dict[str, Any],
    ) -> None:
        """Persist an audit snapshot bound to the active config version and hash."""
        now_iso = utc_now_iso()
        serialized = canonical_json_bytes(snapshot_payload).decode("utf-8")
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR REPLACE INTO exp_audit_snapshots (
                    snapshot_id, config_version, config_hash, created_at_utc, snapshot_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (snapshot_id, config_version, config_hash, now_iso, serialized),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def list_audit_snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent audit snapshots ordered by newest first."""
        conn = self.connect()
        try:
            rows = conn.execute(
                """
                SELECT snapshot_json
                FROM exp_audit_snapshots
                ORDER BY created_at_utc DESC, snapshot_id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
            return [json.loads(row["snapshot_json"]) for row in rows]
        finally:
            conn.close()
