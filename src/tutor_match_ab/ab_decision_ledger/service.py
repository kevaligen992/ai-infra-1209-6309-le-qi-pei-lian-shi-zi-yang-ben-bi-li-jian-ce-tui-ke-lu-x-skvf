"""Public service facade for M7 decision ledger, hash-bound snapshot cache, and atomic export."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tutor_match_ab.core import ExpWalStore, atomic_write_json
from tutor_match_ab.dropout_breaker.contracts import BreakerEvaluationResult
from tutor_match_ab.exp_state_registry.contracts import InvalidationEvent
from tutor_match_ab.ortho_layer_matrix.contracts import MatrixRoutingReceipt
from tutor_match_ab.srm_guardrail_stat.contracts import GuardrailStatReport
from tutor_match_ab.uplift_cal_eval.contracts import UpliftEvalResult

from .contracts import (
    AuditLedgerSnapshot,
    DecisionLedgerEntry,
    GuardrailAlertRecord,
    LedgerExportSummary,
)
from .snapshot_cache import HashBoundLedgerCache, assemble_audit_snapshot


class AbDecisionLedgerService:
    """Records A/B routing receipts & guardrail alerts with hash-bound caching and atomic export."""

    def __init__(self, store: ExpWalStore | None = None) -> None:
        self.store = store
        self.cache = HashBoundLedgerCache()
        self._decisions: dict[tuple[str, str], DecisionLedgerEntry] = {}
        self._alerts: dict[tuple[str, str, str], GuardrailAlertRecord] = {}
        self._vouchers_mem: dict[str, dict[str, Any]] = {}
        self._retractions: list[dict[str, Any]] = []
        self._decision_seq = 0
        self._alert_seq = 0

    @property
    def invalidation_count(self) -> int:
        return self.cache.invalidation_count

    @property
    def last_invalidated_hash(self) -> str | None:
        return self.cache.last_invalidated_hash

    @property
    def cache_size(self) -> int:
        return self.cache.size

    def invalidate_on_config_change(self, event: InvalidationEvent) -> None:
        """Invalidate all cached ledger snapshots when M6 broadcasts a config_hash update."""
        self.cache.invalidate(event.new_hash, event.to_dict())

    def record_routing_decision(
        self,
        receipt: MatrixRoutingReceipt,
        uplift: UpliftEvalResult | None = None,
    ) -> DecisionLedgerEntry:
        """Idempotently record a routing receipt bound to (config_hash, request_id)."""
        key = (receipt.config_hash, receipt.request_id)
        if key in self._decisions:
            return self._decisions[key]
        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        entry = DecisionLedgerEntry(
            request_id=receipt.request_id,
            family_id=receipt.family_id,
            instrument=receipt.instrument,
            exam_grade=receipt.exam_grade,
            config_version=receipt.config_version,
            config_hash=receipt.config_hash,
            routing_receipt=receipt.to_dict(),
            uplift_eval=uplift.to_dict() if uplift is not None else None,
            recorded_at_utc=now_iso,
        )
        self._decisions[key] = entry
        self._decision_seq += 1
        return entry

    def record_guardrail_event(
        self,
        stat_report: GuardrailStatReport,
        breaker_result: BreakerEvaluationResult,
        *,
        config_version: int,
        config_hash: str,
    ) -> GuardrailAlertRecord:
        """Idempotently record an SRM/guardrail report and circuit-breaker transition."""
        key = (config_hash, stat_report.experiment_id, stat_report.eval_time_utc)
        voucher = breaker_result.voucher
        if voucher is not None:
            self._vouchers_mem[voucher.voucher_id] = voucher.to_dict()

        record = GuardrailAlertRecord(
            experiment_id=stat_report.experiment_id,
            layer_id=stat_report.layer_id,
            eval_time_utc=stat_report.eval_time_utc,
            config_version=config_version,
            config_hash=config_hash,
            stat_status_code=stat_report.status_code,
            breaker_state=breaker_result.current_state,
            tripped=breaker_result.tripped,
            voucher_id=voucher.voucher_id if voucher is not None else None,
            stat_report=stat_report.to_dict(),
            breaker_result=breaker_result.to_dict(),
        )
        if key not in self._alerts or self._alerts[key].breaker_state != record.breaker_state:
            self._alerts[key] = record
            self._alert_seq += 1
        return record

    def record_evidence_retraction(
        self,
        *,
        experiment_id: str,
        reason: str,
        retraction: dict[str, Any],
        config_version: int,
        config_hash: str,
    ) -> None:
        """Append an evidence-retraction event so audit can trace why a rollback was withdrawn."""
        self._retractions.append(
            {
                "experiment_id": experiment_id,
                "reason": reason,
                "retraction": dict(retraction),
                "config_version": config_version,
                "config_hash": config_hash,
            }
        )
        # A retraction changes the audit content for the current hash; drop any cached snapshot.
        self.cache.flush()

    @property
    def retraction_count(self) -> int:
        return len(self._retractions)

    def build_snapshot(
        self,
        *,
        config_version: int,
        config_hash: str,
        use_cache: bool = True,
    ) -> AuditLedgerSnapshot:
        """Return a hash-bound audit snapshot, reusing cache only while config_hash is unchanged."""
        if use_cache:
            cached = self.cache.get(config_hash, self._decision_seq, self._alert_seq)
            if cached is not None:
                return cached

        decisions = [
            entry
            for (h, _), entry in sorted(self._decisions.items())
            if h == config_hash
        ]
        alerts = [
            alert
            for (h, _, _), alert in sorted(self._alerts.items())
            if h == config_hash
        ]
        vouchers: dict[str, dict[str, Any]] = dict(self._vouchers_mem)
        if self.store is not None:
            for stored in self.store.list_rollback_vouchers(limit=100):
                vid = str(stored.get("voucher_id", ""))
                if vid:
                    vouchers[vid] = stored

        snapshot = assemble_audit_snapshot(
            config_version=config_version,
            config_hash=config_hash,
            decisions=decisions,
            alerts=alerts,
            vouchers=[vouchers[k] for k in sorted(vouchers)],
            invalidation_history=self.cache.invalidation_events,
            retractions=[r for r in self._retractions if r["config_hash"] == config_hash],
        )
        if use_cache:
            self.cache.put(config_hash, self._decision_seq, self._alert_seq, snapshot)
        if self.store is not None:
            self.store.record_audit_snapshot(
                snapshot_id=snapshot.snapshot_id,
                config_version=config_version,
                config_hash=config_hash,
                snapshot_payload=snapshot.to_dict(),
            )
        return snapshot

    def export_snapshot_json(
        self,
        dest_path: str | Path,
        *,
        config_version: int,
        config_hash: str,
    ) -> LedgerExportSummary:
        """Atomically export the current hash-bound audit snapshot to JSON via os.replace."""
        snapshot = self.build_snapshot(
            config_version=config_version,
            config_hash=config_hash,
            use_cache=True,
        )
        export_res = atomic_write_json(dest_path, snapshot.to_dict())
        return LedgerExportSummary(
            snapshot_id=snapshot.snapshot_id,
            config_version=config_version,
            config_hash=config_hash,
            requested_path=export_res.requested_path,
            written_path=export_res.written_path,
            content_hash=export_res.content_hash,
            degraded_storage=export_res.degraded_storage,
            fallback_reason=export_res.fallback_reason,
        )
