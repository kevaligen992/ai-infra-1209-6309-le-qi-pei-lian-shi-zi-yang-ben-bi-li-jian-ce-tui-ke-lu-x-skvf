"""Unit tests for M7 ab_decision_ledger: hash-bound snapshot cache and atomic JSON export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tutor_match_ab.ab_decision_ledger import AbDecisionLedgerService
from tutor_match_ab.core import ExpWalStore
from tutor_match_ab.dropout_breaker.contracts import BreakerEvaluationResult, RollbackVoucher
from tutor_match_ab.exp_state_registry.contracts import InvalidationEvent
from tutor_match_ab.ortho_layer_matrix.contracts import LayerRoutingDecision, MatrixRoutingReceipt
from tutor_match_ab.srm_guardrail_stat import ArmTelemetryInput, SrmGuardrailStatService


class TestAbDecisionLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(prefix="tutor_ab_m7_")
        self.store = ExpWalStore(Path(self.tmp_dir.name) / "ledger.sqlite3")
        self.ledger = AbDecisionLedgerService(store=self.store)
        self.stat = SrmGuardrailStatService()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _receipt(self, request_id: str, config_hash: str, version: int = 1) -> MatrixRoutingReceipt:
        return MatrixRoutingReceipt(
            request_id=request_id,
            family_id="fam_ledger_01",
            instrument="piano",
            exam_grade=6,
            eval_time_utc="2026-12-06T10:00:00Z",
            config_version=version,
            config_hash=config_hash,
            layer_decisions=(
                LayerRoutingDecision(
                    layer_id="layer_tutor_rank",
                    bucket_id=1234,
                    matched=True,
                    status_code="ASSIGNED_OK",
                    rule_id="rule_piano_v1",
                    experiment_id="exp_piano_v1",
                    variant_id="treat_v1",
                    is_control=False,
                    rolled_back_to_control=False,
                    rollback_voucher_id=None,
                    candidate_rule_count=1,
                ),
            ),
            conflict_audit=(),
            window_overlaps=(),
        )

    def test_snapshot_cache_hits_for_same_hash_and_misses_after_invalidation(self) -> None:
        self.ledger.record_routing_decision(self._receipt("req_1", "hash_v1", version=1))
        snap1 = self.ledger.build_snapshot(config_version=1, config_hash="hash_v1", use_cache=True)
        snap2 = self.ledger.build_snapshot(config_version=1, config_hash="hash_v1", use_cache=True)
        self.assertFalse(snap1.served_from_cache)
        self.assertTrue(snap2.served_from_cache)
        self.assertEqual(snap1.snapshot_id, snap2.snapshot_id)

        self.ledger.invalidate_on_config_change(
            InvalidationEvent(
                config_key="tutor_match_ab_default",
                previous_hash="hash_v1",
                new_hash="hash_v2",
                new_version=2,
                reason="config_publish",
                generation=1,
                notified_modules=("ab_decision_ledger",),
            )
        )
        self.assertEqual(self.ledger.cache_size, 0)
        self.assertEqual(self.ledger.invalidation_count, 1)
        snap3 = self.ledger.build_snapshot(config_version=2, config_hash="hash_v2", use_cache=True)
        self.assertFalse(snap3.served_from_cache)
        self.assertEqual(snap3.decision_count, 0)

    def test_idempotent_decision_recording_prevents_duplicates(self) -> None:
        rec = self._receipt("req_dup", "hash_v1", version=1)
        e1 = self.ledger.record_routing_decision(rec)
        e2 = self.ledger.record_routing_decision(rec)
        self.assertEqual(e1, e2)
        snap = self.ledger.build_snapshot(config_version=1, config_hash="hash_v1")
        self.assertEqual(snap.decision_count, 1)

    def test_guardrail_alert_and_rollback_voucher_are_bound_into_snapshot(self) -> None:
        report = self.stat.evaluate_arms(
            experiment_id="exp_piano_v1",
            layer_id="layer_tutor_rank",
            control_variant="ctrl_v1",
            eval_time_utc="2026-12-06T10:30:00Z",
            arms=[
                ArmTelemetryInput("ctrl_v1", 0.5, 500, 50, 4, (0.10, 0.11)),
                ArmTelemetryInput("treat_v1", 0.5, 500, 160, 45, (0.32, 0.34)),
            ],
        )
        voucher = RollbackVoucher(
            voucher_id="rbv_ledger_01",
            experiment_id="exp_piano_v1",
            layer_id="layer_tutor_rank",
            control_variant="ctrl_v1",
            trigger_reasons=("DROPOUT_RATE_BREACH",),
            issued_at_utc="2026-12-06T10:30:00Z",
            cooldown_until_utc="2026-12-06T11:00:00Z",
            config_hash="hash_v2",
            max_observed_dropout_rate=0.32,
            srm_p_value=1.0,
        )
        breaker = BreakerEvaluationResult(
            experiment_id="exp_piano_v1",
            layer_id="layer_tutor_rank",
            control_variant="ctrl_v1",
            previous_state="CLOSED",
            current_state="OPEN",
            tripped=True,
            recovered=False,
            action="FORCE_ROLLBACK_TO_CONTROL",
            reason_codes=("DROPOUT_RATE_BREACH",),
            voucher=voucher,
            allowed_traffic_ratio=0.0,
            config_hash="hash_v2",
        )
        self.ledger.record_guardrail_event(report, breaker, config_version=2, config_hash="hash_v2")
        snap = self.ledger.build_snapshot(config_version=2, config_hash="hash_v2")
        self.assertEqual(snap.alert_count, 1)
        self.assertEqual(snap.rollback_voucher_count, 1)
        self.assertEqual(snap.rollback_vouchers[0]["voucher_id"], "rbv_ledger_01")

    def test_atomic_json_export_writes_valid_payload_and_matching_content_hash(self) -> None:
        self.ledger.record_routing_decision(self._receipt("req_exp_1", "hash_v1", version=1))
        out_path = Path(self.tmp_dir.name) / "exports" / "audit_v1.json"
        summary = self.ledger.export_snapshot_json(out_path, config_version=1, config_hash="hash_v1")
        self.assertFalse(summary.degraded_storage)
        self.assertTrue(Path(summary.written_path).is_file())
        parsed = json.loads(Path(summary.written_path).read_text(encoding="utf-8"))
        self.assertEqual(parsed["snapshot_id"], summary.snapshot_id)
        self.assertEqual(parsed["config_hash"], "hash_v1")

    def test_unwritable_export_path_falls_back_to_tempdir_atomically(self) -> None:
        blocker = Path(self.tmp_dir.name) / "blocker_export"
        blocker.write_text("file_blocks_subdir", encoding="utf-8")
        self.ledger.record_routing_decision(self._receipt("req_fb_1", "hash_v1", version=1))
        summary = self.ledger.export_snapshot_json(
            blocker / "audit_fallback.json",
            config_version=1,
            config_hash="hash_v1",
        )
        self.assertTrue(summary.degraded_storage)
        self.assertIn("STORAGE_FALLBACK_TEMPDIR", summary.fallback_reason or "")
        self.assertTrue(Path(summary.written_path).is_file())

    def test_snapshots_are_persisted_in_wal_audit_table(self) -> None:
        self.ledger.record_routing_decision(self._receipt("req_wal_1", "hash_v1", version=1))
        snap = self.ledger.build_snapshot(config_version=1, config_hash="hash_v1")
        persisted = self.store.list_audit_snapshots(limit=5)
        self.assertEqual(len(persisted), 1)
        self.assertEqual(persisted[0]["snapshot_id"], snap.snapshot_id)

    def test_snapshot_filters_out_decisions_from_previous_config_hash(self) -> None:
        self.ledger.record_routing_decision(self._receipt("req_old", "hash_old", version=1))
        self.ledger.record_routing_decision(self._receipt("req_new", "hash_new", version=2))
        snap_new = self.ledger.build_snapshot(config_version=2, config_hash="hash_new")
        self.assertEqual(snap_new.decision_count, 1)
        self.assertEqual(snap_new.decisions[0]["request_id"], "req_new")


if __name__ == "__main__":
    unittest.main()
