"""Unit tests for M2 ortho_layer_matrix: priority arbitration, half-open UTC windows, overlap audit."""

from __future__ import annotations

import copy
import unittest

from tutor_match_ab.core import compute_canonical_hash
from tutor_match_ab.exp_state_registry.contracts import (
    InvalidationEvent,
    PublishedConfigSnapshot,
    RollbackOverride,
)
from tutor_match_ab.lesson_req_router import LessonRequestRouterService
from tutor_match_ab.ortho_layer_matrix import OrthoLayerMatrixService


def _make_config(rules: list[dict], *, active_rollbacks: dict | None = None) -> dict:
    return {
        "config_key": "test_matrix",
        "bucket_space": 10000,
        "layers": [
            {
                "layer_id": "layer_tutor_rank",
                "layer_salt": "salt_rank_test",
                "description": "Tutor rank layer",
                "rules": rules,
            }
        ],
        "active_rollbacks": active_rollbacks or {},
    }


def _make_snapshot(payload: dict, version: int = 1) -> PublishedConfigSnapshot:
    rollbacks = {
        k: RollbackOverride.from_dict(v)
        for k, v in payload.get("active_rollbacks", {}).items()
    }
    return PublishedConfigSnapshot(
        config_key="test_matrix",
        version=version,
        config_hash=compute_canonical_hash(payload),
        payload=payload,
        active_rollbacks=rollbacks,
        change_reason="unit_test",
        updated_by="unittest",
        updated_at_utc="2026-12-06T08:00:00Z",
    )


class TestOrthoLayerMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self.router = LessonRequestRouterService()
        self.matrix = OrthoLayerMatrixService(router_service=self.router)
        self.high_rule = {
            "rule_id": "rule_high_conservatory",
            "experiment_id": "exp_high",
            "layer_id": "layer_tutor_rank",
            "priority": 150,
            "instruments": ["piano"],
            "min_grade": 1,
            "max_grade": 8,
            "slot_start": 0,
            "slot_end": 10000,
            "start_utc": "2026-12-01T00:00:00Z",
            "end_utc": "2026-12-31T00:00:00Z",
            "control_variant": "ctrl_high",
            "arms": [
                {"variant_id": "ctrl_high", "weight": 0.5, "is_control": True},
                {"variant_id": "treat_high", "weight": 0.5, "is_control": False},
            ],
        }
        self.low_rule = {
            "rule_id": "rule_low_general",
            "experiment_id": "exp_low",
            "layer_id": "layer_tutor_rank",
            "priority": 50,
            "instruments": ["piano"],
            "min_grade": 1,
            "max_grade": 8,
            "slot_start": 0,
            "slot_end": 10000,
            "start_utc": "2026-12-01T00:00:00Z",
            "end_utc": "2026-12-31T00:00:00Z",
            "control_variant": "ctrl_low",
            "arms": [
                {"variant_id": "ctrl_low", "weight": 0.5, "is_control": True},
                {"variant_id": "treat_low", "weight": 0.5, "is_control": False},
            ],
        }

    def _req(self, eval_time_utc: str = "2026-12-06T08:00:00Z", family_id: str = "fam_piano_88"):
        return self.router.parse_request(
            {
                "request_id": "req_m2_01",
                "family_id": family_id,
                "instrument": "piano",
                "exam_grade": 5,
                "lesson_slot": "weekend_morning",
                "eval_time_utc": eval_time_utc,
            }
        )

    def test_reordering_conflicting_rules_never_changes_routing_or_conflict_audit(self) -> None:
        cfg_a = _make_config([copy.deepcopy(self.low_rule), copy.deepcopy(self.high_rule)])
        cfg_b = _make_config([copy.deepcopy(self.high_rule), copy.deepcopy(self.low_rule)])

        req = self._req()
        rec_a = self.matrix.route_request(req, _make_snapshot(cfg_a, version=1), use_cache=False)
        rec_b = self.matrix.route_request(req, _make_snapshot(cfg_b, version=1), use_cache=False)

        self.assertEqual(rec_a.layer_decisions[0].rule_id, "rule_high_conservatory")
        self.assertEqual(rec_a.layer_decisions[0].rule_id, rec_b.layer_decisions[0].rule_id)
        self.assertEqual(rec_a.layer_decisions[0].variant_id, rec_b.layer_decisions[0].variant_id)
        self.assertEqual(len(rec_a.conflict_audit), 1)
        self.assertEqual(rec_a.conflict_audit[0].winner_rule_id, "rule_high_conservatory")
        self.assertEqual(rec_a.conflict_audit[0].suppressed_rule_ids, ("rule_low_general",))
        self.assertEqual(rec_a.conflict_audit, rec_b.conflict_audit)

    def test_equal_priority_rules_tiebreak_lexicographically_by_rule_id(self) -> None:
        r1 = copy.deepcopy(self.high_rule)
        r1["rule_id"] = "rule_alpha"
        r1["priority"] = 100
        r2 = copy.deepcopy(self.low_rule)
        r2["rule_id"] = "rule_beta"
        r2["priority"] = 100

        rec1 = self.matrix.route_request(self._req(), _make_snapshot(_make_config([r2, r1])), use_cache=False)
        rec2 = self.matrix.route_request(self._req(), _make_snapshot(_make_config([r1, r2])), use_cache=False)
        self.assertEqual(rec1.layer_decisions[0].rule_id, "rule_alpha")
        self.assertEqual(rec2.layer_decisions[0].rule_id, "rule_alpha")
        self.assertEqual(rec1.conflict_audit[0].suppressed_rule_ids, ("rule_beta",))

    def test_strict_half_open_utc_window_includes_start_and_excludes_end(self) -> None:
        cfg = _make_config([copy.deepcopy(self.high_rule)])
        snap = _make_snapshot(cfg)

        before_start = self.matrix.route_request(self._req("2026-11-30T23:59:59Z"), snap, use_cache=False)
        at_start = self.matrix.route_request(self._req("2026-12-01T00:00:00Z"), snap, use_cache=False)
        at_end = self.matrix.route_request(self._req("2026-12-31T00:00:00Z"), snap, use_cache=False)

        self.assertFalse(before_start.layer_decisions[0].matched)
        self.assertEqual(before_start.layer_decisions[0].status_code, "NO_ACTIVE_WINDOW_RULE")
        self.assertTrue(at_start.layer_decisions[0].matched)
        self.assertEqual(at_start.layer_decisions[0].rule_id, "rule_high_conservatory")
        self.assertFalse(at_end.layer_decisions[0].matched)
        self.assertIn("rule_high_conservatory", at_end.layer_decisions[0].inactive_window_rules)

    def test_overlapping_window_conflict_detection_distinguishes_touching_boundaries(self) -> None:
        overlap_cfg = _make_config([copy.deepcopy(self.high_rule), copy.deepcopy(self.low_rule)])
        overlaps = self.matrix.audit_window_overlaps(overlap_cfg)
        self.assertEqual(len(overlaps), 1)
        self.assertEqual(overlaps[0].higher_rule_id, "rule_high_conservatory")
        self.assertEqual(overlaps[0].lower_rule_id, "rule_low_general")

        # Back-to-back touching windows: first ends exactly when second starts -> ZERO overlap.
        r_first = copy.deepcopy(self.high_rule)
        r_first["end_utc"] = "2026-12-15T00:00:00Z"
        r_second = copy.deepcopy(self.low_rule)
        r_second["start_utc"] = "2026-12-15T00:00:00Z"
        touching_cfg = _make_config([r_first, r_second])
        self.assertEqual(len(self.matrix.audit_window_overlaps(touching_cfg)), 0)

    def test_timezone_offset_request_evaluated_in_utc_against_half_open_window(self) -> None:
        cfg = _make_config([copy.deepcopy(self.high_rule)])
        snap = _make_snapshot(cfg)
        # 2026-12-31T08:00:00+08:00 == 2026-12-31T00:00:00Z (exact end_utc -> must be excluded)
        at_end_cst = self.matrix.route_request(self._req("2026-12-31T08:00:00+08:00"), snap, use_cache=False)
        # 2026-12-01T08:00:00+08:00 == 2026-12-01T00:00:00Z (exact start_utc -> must be included)
        at_start_cst = self.matrix.route_request(self._req("2026-12-01T08:00:00+08:00"), snap, use_cache=False)
        self.assertFalse(at_end_cst.layer_decisions[0].matched)
        self.assertTrue(at_start_cst.layer_decisions[0].matched)

    def test_active_rollback_override_forces_original_control_variant(self) -> None:
        rollback = {
            "exp_high": {
                "experiment_id": "exp_high",
                "layer_id": "layer_tutor_rank",
                "control_variant": "ctrl_high",
                "voucher_id": "rbv_piano_001",
                "trigger_reason": "DROPOUT_RATE_BREACH",
                "applied_at_utc": "2026-12-06T09:00:00Z",
            }
        }
        cfg = _make_config([copy.deepcopy(self.high_rule)], active_rollbacks=rollback)
        snap = _make_snapshot(cfg, version=2)
        for idx in range(15):
            rec = self.matrix.route_request(self._req(family_id=f"fam_rb_{idx}"), snap, use_cache=False)
            dec = rec.layer_decisions[0]
            self.assertEqual(dec.status_code, "ROLLED_BACK_TO_CONTROL")
            self.assertEqual(dec.variant_id, "ctrl_high")
            self.assertTrue(dec.rolled_back_to_control)
            self.assertEqual(dec.rollback_voucher_id, "rbv_piano_001")

    def test_config_hash_invalidation_clears_routing_cache(self) -> None:
        cfg = _make_config([copy.deepcopy(self.high_rule)])
        snap = _make_snapshot(cfg, version=1)
        req = self._req()

        first = self.matrix.route_request(req, snap, use_cache=True)
        second = self.matrix.route_request(req, snap, use_cache=True)
        self.assertFalse(first.served_from_cache)
        self.assertTrue(second.served_from_cache)
        self.assertEqual(self.matrix.cache_size, 1)

        self.matrix.invalidate_on_config_change(
            InvalidationEvent(
                config_key="test_matrix",
                previous_hash=snap.config_hash,
                new_hash="new_hash_999",
                new_version=2,
                reason="test_publish",
                generation=1,
                notified_modules=("ortho_layer_matrix",),
            )
        )
        self.assertEqual(self.matrix.cache_size, 0)
        self.assertEqual(self.matrix.invalidation_count, 1)

    def test_invalid_rule_window_start_ge_end_raises_value_error(self) -> None:
        bad = copy.deepcopy(self.high_rule)
        bad["start_utc"] = "2026-12-10T00:00:00Z"
        bad["end_utc"] = "2026-12-10T00:00:00Z"
        with self.assertRaises(ValueError):
            self.matrix.audit_window_overlaps(_make_config([bad]))


if __name__ == "__main__":
    unittest.main()
