"""Hash-bound decision/snapshot cache and deterministic audit snapshot assembly."""

from __future__ import annotations

from typing import Any

from tutor_match_ab.core import compute_canonical_hash

from .contracts import AuditLedgerSnapshot, DecisionLedgerEntry, GuardrailAlertRecord


class HashBoundLedgerCache:
    """Cache storing compiled audit snapshots strictly bound to active config_hash."""

    def __init__(self) -> None:
        self._active_hash: str | None = None
        self._snapshots: dict[tuple[str, int, int], AuditLedgerSnapshot] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.invalidation_count: int = 0
        self.last_invalidated_hash: str | None = None
        self.invalidation_events: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        return len(self._snapshots)

    def invalidate(self, new_hash: str, event_payload: dict[str, Any]) -> None:
        """Evict all cached snapshots on config_hash transition and log the event."""
        self._snapshots.clear()
        self._active_hash = new_hash
        self.last_invalidated_hash = new_hash
        self.invalidation_count += 1
        self.invalidation_events.append(dict(event_payload))

    def flush(self) -> None:
        """Drop cached snapshots without recording a config_hash transition (e.g. on retraction)."""
        self._snapshots.clear()

    def get(self, config_hash: str, decision_seq: int, alert_seq: int) -> AuditLedgerSnapshot | None:
        """Retrieve a cached snapshot only if its config_hash and sequence match exactly."""
        if self._active_hash is not None and self._active_hash != config_hash:
            self._snapshots.clear()
            self._active_hash = config_hash
        key = (config_hash, decision_seq, alert_seq)
        found = self._snapshots.get(key)
        if found is None:
            self.misses += 1
            return None
        self.hits += 1
        return AuditLedgerSnapshot(
            snapshot_id=found.snapshot_id,
            config_version=found.config_version,
            config_hash=found.config_hash,
            decision_count=found.decision_count,
            alert_count=found.alert_count,
            rollback_voucher_count=found.rollback_voucher_count,
            decisions=found.decisions,
            guardrail_alerts=found.guardrail_alerts,
            rollback_vouchers=found.rollback_vouchers,
            invalidation_history=found.invalidation_history,
            evidence_retractions=found.evidence_retractions,
            served_from_cache=True,
        )

    def put(
        self,
        config_hash: str,
        decision_seq: int,
        alert_seq: int,
        snapshot: AuditLedgerSnapshot,
    ) -> None:
        """Store a snapshot keyed by config_hash and append-only sequence counters."""
        if self._active_hash is not None and self._active_hash != config_hash:
            self._snapshots.clear()
        self._active_hash = config_hash
        self._snapshots[(config_hash, decision_seq, alert_seq)] = snapshot


def assemble_audit_snapshot(
    *,
    config_version: int,
    config_hash: str,
    decisions: list[DecisionLedgerEntry],
    alerts: list[GuardrailAlertRecord],
    vouchers: list[dict[str, Any]],
    invalidation_history: list[dict[str, Any]],
    retractions: list[dict[str, Any]] | None = None,
) -> AuditLedgerSnapshot:
    """Build a deterministic hash-bound AuditLedgerSnapshot from current ledger entries."""
    decision_dicts = tuple(entry.to_dict() for entry in decisions)
    alert_dicts = tuple(alert.to_dict() for alert in alerts)
    voucher_dicts = tuple(dict(v) for v in vouchers)
    invalidation_dicts = tuple(dict(ev) for ev in invalidation_history)
    retraction_dicts = tuple(dict(r) for r in (retractions or ()))

    digest_body = {
        "config_version": config_version,
        "config_hash": config_hash,
        "decision_ids": [d["request_id"] for d in decision_dicts],
        "alert_keys": [f"{a['experiment_id']}@{a['eval_time_utc']}:{a['breaker_state']}" for a in alert_dicts],
        "voucher_ids": [str(v.get("voucher_id", "")) for v in voucher_dicts],
        "retraction_keys": [
            f"{r['experiment_id']}@{r['retraction'].get('evidence_fingerprint', '')}" for r in retraction_dicts
        ],
    }
    snapshot_id = "snap_" + compute_canonical_hash(digest_body)[:12]
    return AuditLedgerSnapshot(
        snapshot_id=snapshot_id,
        config_version=config_version,
        config_hash=config_hash,
        decision_count=len(decision_dicts),
        alert_count=len(alert_dicts),
        rollback_voucher_count=len(voucher_dicts),
        decisions=decision_dicts,
        guardrail_alerts=alert_dicts,
        rollback_vouchers=voucher_dicts,
        invalidation_history=invalidation_dicts,
        evidence_retractions=retraction_dicts,
        served_from_cache=False,
    )
