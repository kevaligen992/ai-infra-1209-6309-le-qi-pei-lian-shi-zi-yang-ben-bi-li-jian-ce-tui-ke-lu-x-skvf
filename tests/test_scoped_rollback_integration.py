"""Integration tests for instrument-scoped rollback dispatch, credential alignment, and concurrency."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tutor_match_ab.server import TutorMatchAbRuntime

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    return json.loads((PROJECT_ROOT / "sample_data" / name).read_text(encoding="utf-8"))


class TestScopedRollbackIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="tutor_ab_scope_")
        self.base = Path(self.tmp.name)
        self.layers = _load("experiment_layers.json")
        self.requests = _load("parent_match_requests.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _runtime(self, suffix: str = "a") -> TutorMatchAbRuntime:
        return TutorMatchAbRuntime(
            db_path=self.base / f"{suffix}.sqlite3",
            export_dir=self.base / f"{suffix}_exports",
            config_dir=PROJECT_ROOT / "configs",
            initial_config=self.layers,
        )

    def _rank_decision(self, routing: dict) -> dict:
        return next(d for d in routing["layer_decisions"] if d["layer_id"] == "layer_tutor_rank")

    def test_instrument_scope_cuts_only_degraded_instrument_at_routing(self) -> None:
        runtime = self._runtime()
        payload = {
            "experiment_id": "exp_piano_rank_v2",
            "layer_id": "layer_tutor_rank",
            "control_variant": "control_legacy_cf",
            "eval_time_utc": "2026-12-06T10:30:00Z",
            "arms": [
                {
                    "variant_id": "control_legacy_cf",
                    "expected_ratio": 0.5,
                    "impressions": 1000,
                    "trial_dropouts": 100,
                    "parent_complaints": 10,
                    "instrument_breakdown": {
                        "piano": {"impressions": 600, "trial_dropouts": 60, "parent_complaints": 6},
                        "violin": {"impressions": 400, "trial_dropouts": 40, "parent_complaints": 4},
                    },
                },
                {
                    "variant_id": "treat_conservatory_graph",
                    "expected_ratio": 0.5,
                    "impressions": 1000,
                    "trial_dropouts": 180,
                    "parent_complaints": 20,
                    "instrument_breakdown": {
                        "piano": {"impressions": 600, "trial_dropouts": 60, "parent_complaints": 6},
                        "violin": {"impressions": 400, "trial_dropouts": 120, "parent_complaints": 14},
                    },
                },
            ],
        }
        guard = runtime.handle_guardrail(payload)
        self.assertEqual(guard["breaker"]["scope"], "INSTRUMENTS")
        self.assertEqual(guard["breaker"]["scope_instruments"], ["violin"])

        # A piano request must keep normal allocation (healthy instrument is not cut)...
        piano_route = runtime.handle_route(self.requests[0])
        piano_dec = self._rank_decision(piano_route["routing"])
        self.assertEqual(piano_dec["status_code"], "ASSIGNED_OK")
        self.assertFalse(piano_dec["rolled_back_to_control"])

        # ...while a violin request in the same experiment is forced back to control.
        violin_req = copy.deepcopy(self.requests[1])
        violin_req["family_id"] = "fam_scope_violin"
        violin_req["eval_time_utc"] = "2026-12-06T10:30:00Z"
        violin_route = runtime.handle_route(violin_req)
        violin_dec = self._rank_decision(violin_route["routing"])
        self.assertEqual(violin_dec["experiment_id"], "exp_piano_rank_v2")
        self.assertEqual(violin_dec["status_code"], "ROLLED_BACK_TO_CONTROL")
        self.assertEqual(violin_dec["variant_id"], "control_legacy_cf")
        self.assertEqual(violin_dec["rollback_voucher_id"], guard["breaker"]["voucher"]["voucher_id"])

    def test_credential_control_variant_reconciled_to_config_dispatch(self) -> None:
        runtime = self._runtime("b")
        payload = _load("dirty_guardrail_metrics.json")["dropout_spike_and_srm"]
        payload["control_variant"] = "bogus_control"  # telemetry lies about the control arm
        guard = runtime.handle_guardrail(payload)
        self.assertTrue(guard["rollback_commit"]["accepted"])

        override = runtime.active_snapshot().active_rollbacks["exp_piano_rank_v2"]
        self.assertEqual(override.control_variant, "control_legacy_cf")
        self.assertIn("CONTROL_VARIANT_RECONCILED_TO_CONFIG", override.trigger_reason)

        route = runtime.handle_route(self.requests[0])
        dec = self._rank_decision(route["routing"])
        self.assertEqual(dec["status_code"], "ROLLED_BACK_TO_CONTROL")
        self.assertEqual(dec["variant_id"], override.control_variant)

    def test_retraction_releases_rollback_and_blocks_retrip_of_same_evidence(self) -> None:
        runtime = self._runtime("c")
        payload = _load("dirty_guardrail_metrics.json")["dropout_spike_and_srm"]
        guard = runtime.handle_guardrail(payload)
        self.assertEqual(guard["breaker"]["current_state"], "OPEN")
        voucher_id = guard["breaker"]["voucher"]["voucher_id"]

        retract = runtime.handle_retract_evidence(
            {"experiment_id": "exp_piano_rank_v2", "voucher_id": voucher_id, "reason": "sensor_fault"}
        )
        self.assertTrue(retract["retraction"]["cleared_rollback"])
        self.assertNotIn("exp_piano_rank_v2", runtime.active_snapshot().active_rollbacks)

        # Same evidence must not re-commit a rollback after withdrawal.
        again = runtime.handle_guardrail(payload)
        self.assertEqual(again["breaker"]["current_state"], "CLOSED")
        self.assertIsNone(again["rollback_commit"])
        self.assertEqual(again["breaker"]["action"], "EVIDENCE_RETRACTED_HOLD")

    def test_retraction_does_not_revoke_a_different_evidence_backed_rollback(self) -> None:
        runtime = self._runtime("d")
        payload = _load("dirty_guardrail_metrics.json")["dropout_spike_and_srm"]
        guard = runtime.handle_guardrail(payload)
        override = runtime.active_snapshot().active_rollbacks["exp_piano_rank_v2"]
        self.assertTrue(override.evidence_fingerprint)

        # Retract citing a stale/foreign voucher id: the live evidenced rollback must survive.
        retract = runtime.handle_retract_evidence(
            {"experiment_id": "exp_piano_rank_v2", "voucher_id": "rbv_some_other_credential"}
        )
        self.assertFalse(retract["retraction"]["cleared_rollback"])
        self.assertEqual(retract["retraction"]["outcome"], "PROTECTED_ACTIVE_ROLLBACK")
        self.assertIn("exp_piano_rank_v2", runtime.active_snapshot().active_rollbacks)
        route = runtime.handle_route(self.requests[0])
        self.assertTrue(self._rank_decision(route["routing"])["rolled_back_to_control"])

    def test_protected_retraction_does_not_block_later_genuine_retraction(self) -> None:
        runtime = self._runtime("f")
        payload = _load("dirty_guardrail_metrics.json")["dropout_spike_and_srm"]
        guard = runtime.handle_guardrail(payload)
        live_voucher = guard["breaker"]["voucher"]["voucher_id"]

        # A mismatched retraction is protected but must not record a poison marker.
        protected = runtime.handle_retract_evidence(
            {"experiment_id": "exp_piano_rank_v2", "voucher_id": "rbv_foreign"}
        )
        self.assertEqual(protected["retraction"]["outcome"], "PROTECTED_ACTIVE_ROLLBACK")
        self.assertFalse(protected["retraction"]["retraction_recorded"])

        # A subsequent genuine retraction on the live credential still succeeds.
        genuine = runtime.handle_retract_evidence(
            {"experiment_id": "exp_piano_rank_v2", "voucher_id": live_voucher}
        )
        self.assertTrue(genuine["retraction"]["cleared_rollback"])
        self.assertNotIn("exp_piano_rank_v2", runtime.active_snapshot().active_rollbacks)

    def test_concurrent_publish_does_not_drop_still_evidenced_rollback(self) -> None:
        runtime = self._runtime("e")
        payload = _load("dirty_guardrail_metrics.json")["dropout_spike_and_srm"]
        original = runtime.registry_service.commit_breaker_rollback
        calls = {"n": 0}

        def publish_then_rollback(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                snap = runtime.active_snapshot()
                runtime.registry_service.publish_config(
                    {
                        "config_key": snap.payload.get("config_key", "tutor_match_ab_sample"),
                        "bucket_space": snap.payload.get("bucket_space", 10000),
                        "layers": snap.payload["layers"],
                    },
                    expected_version=snap.version,
                    change_reason="concurrent_publish",
                )
            return original(**kwargs)

        runtime.registry_service.commit_breaker_rollback = publish_then_rollback  # type: ignore[assignment]
        guard = runtime.handle_guardrail(payload)
        self.assertTrue(guard["rollback_commit"]["accepted"])
        self.assertIn("exp_piano_rank_v2", runtime.active_snapshot().active_rollbacks)
        route = runtime.handle_route(self.requests[0])
        self.assertTrue(self._rank_decision(route["routing"])["rolled_back_to_control"])


if __name__ == "__main__":
    unittest.main()
