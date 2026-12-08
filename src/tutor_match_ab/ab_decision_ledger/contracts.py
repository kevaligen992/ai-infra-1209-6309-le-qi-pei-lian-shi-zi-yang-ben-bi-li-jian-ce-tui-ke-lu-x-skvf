"""Public contracts for hash-bound A/B decision ledgers and atomic audit exports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DecisionLedgerEntry:
    """Recorded orthogonal routing decision paired with optional uplift calibration output."""

    request_id: str
    family_id: str
    instrument: str
    exam_grade: int
    config_version: int
    config_hash: str
    routing_receipt: dict[str, Any]
    uplift_eval: dict[str, Any] | None
    recorded_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "family_id": self.family_id,
            "instrument": self.instrument,
            "exam_grade": self.exam_grade,
            "config_version": self.config_version,
            "config_hash": self.config_hash,
            "routing_receipt": self.routing_receipt,
            "uplift_eval": self.uplift_eval,
            "recorded_at_utc": self.recorded_at_utc,
        }


@dataclass(frozen=True)
class GuardrailAlertRecord:
    """Recorded SRM statistical report paired with circuit-breaker transition and voucher."""

    experiment_id: str
    layer_id: str
    eval_time_utc: str
    config_version: int
    config_hash: str
    stat_status_code: str
    breaker_state: str
    tripped: bool
    voucher_id: str | None
    stat_report: dict[str, Any]
    breaker_result: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "layer_id": self.layer_id,
            "eval_time_utc": self.eval_time_utc,
            "config_version": self.config_version,
            "config_hash": self.config_hash,
            "stat_status_code": self.stat_status_code,
            "breaker_state": self.breaker_state,
            "tripped": self.tripped,
            "voucher_id": self.voucher_id,
            "stat_report": self.stat_report,
            "breaker_result": self.breaker_result,
        }


@dataclass(frozen=True)
class AuditLedgerSnapshot:
    """Hash-bound consolidated audit snapshot of routing decisions, SRM alerts, and rollbacks."""

    snapshot_id: str
    config_version: int
    config_hash: str
    decision_count: int
    alert_count: int
    rollback_voucher_count: int
    decisions: tuple[dict[str, Any], ...]
    guardrail_alerts: tuple[dict[str, Any], ...]
    rollback_vouchers: tuple[dict[str, Any], ...]
    invalidation_history: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    evidence_retractions: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    served_from_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "config_version": self.config_version,
            "config_hash": self.config_hash,
            "decision_count": self.decision_count,
            "alert_count": self.alert_count,
            "rollback_voucher_count": self.rollback_voucher_count,
            "decisions": list(self.decisions),
            "guardrail_alerts": list(self.guardrail_alerts),
            "rollback_vouchers": list(self.rollback_vouchers),
            "invalidation_history": list(self.invalidation_history),
            "evidence_retractions": list(self.evidence_retractions),
            "served_from_cache": self.served_from_cache,
        }


@dataclass(frozen=True)
class LedgerExportSummary:
    """Result of atomically exporting an audit ledger snapshot to JSON."""

    snapshot_id: str
    config_version: int
    config_hash: str
    requested_path: str
    written_path: str
    content_hash: str
    degraded_storage: bool
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "config_version": self.config_version,
            "config_hash": self.config_hash,
            "requested_path": self.requested_path,
            "written_path": self.written_path,
            "content_hash": self.content_hash,
            "degraded_storage": self.degraded_storage,
            "fallback_reason": self.fallback_reason,
        }
