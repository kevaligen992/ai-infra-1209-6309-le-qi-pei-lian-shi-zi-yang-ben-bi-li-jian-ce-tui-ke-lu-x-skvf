"""Unit tests for M6 exp_state_registry: SQLite WAL BEGIN IMMEDIATE optimistic locks & invalidation."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from tutor_match_ab.core import ExpWalStore
from tutor_match_ab.exp_state_registry import ExpStateRegistryService


def _sample_config() -> dict:
    return {
        "config_key": "tutor_ab_registry_test",
        "bucket_space": 10000,
        "layers": [
            {
                "layer_id": "layer_tutor_rank",
                "layer_salt": "salt_rank_reg",
                "description": "Tutor ranking layer",
                "rules": [
                    {
                        "rule_id": "rule_piano_v1",
                        "experiment_id": "exp_piano_v1",
                        "layer_id": "layer_tutor_rank",
                        "priority": 100,
                        "instruments": ["piano", "violin"],
                        "min_grade": 1,
                        "max_grade": 8,
                        "slot_start": 0,
                        "slot_end": 10000,
                        "start_utc": "2026-11-01T00:00:00Z",
                        "end_utc": "2027-02-01T00:00:00Z",
                        "control_variant": "ctrl_v1",
                        "arms": [
                            {"variant_id": "ctrl_v1", "weight": 0.5, "is_control": True},
                            {"variant_id": "treat_v1", "weight": 0.5, "is_control": False},
                        ],
                    }
                ],
            }
        ],
    }


class TestExpStateRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(prefix="tutor_ab_m6_")
        self.db_path = Path(self.tmp_dir.name) / "registry.sqlite3"
        self.store = ExpWalStore(self.db_path)
        self.registry = ExpStateRegistryService(self.store, default_config_key="tutor_ab_registry_test")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_bootstrap_initializes_version_1_and_idempotently_reloads(self) -> None:
        snap1 = self.registry.bootstrap_config(_sample_config())
        snap2 = self.registry.bootstrap_config(_sample_config())
        self.assertEqual(snap1.version, 1)
        self.assertEqual(snap1.config_hash, snap2.config_hash)
        self.assertEqual(snap2.version, 1)

    def test_optimistic_lock_rejects_stale_config_publish_without_overwriting(self) -> None:
        v1 = self.registry.bootstrap_config(_sample_config())

        cfg_v2 = copy.deepcopy(v1.payload)
        cfg_v2["layers"][0]["rules"][0]["priority"] = 140
        out2 = self.registry.publish_config(cfg_v2, expected_version=1, change_reason="bump_v2")
        self.assertTrue(out2.accepted)
        self.assertEqual(out2.snapshot.version, 2)

        # Stale writer still holds expected_version=1
        cfg_stale = copy.deepcopy(v1.payload)
        cfg_stale["layers"][0]["rules"][0]["priority"] = 999
        stale = self.registry.publish_config(cfg_stale, expected_version=1, change_reason="stale_overwrite")
        self.assertFalse(stale.accepted)
        self.assertEqual(stale.status_code, "STALE_VERSION_CONFLICT")
        self.assertEqual(stale.current_version, 2)

        active = self.registry.get_active_snapshot()
        self.assertEqual(active.version, 2)
        self.assertEqual(active.payload["layers"][0]["rules"][0]["priority"], 140)

    def test_optimistic_lock_rejects_stale_breaker_rollback_commit(self) -> None:
        v1 = self.registry.bootstrap_config(_sample_config())
        cfg_v2 = copy.deepcopy(v1.payload)
        cfg_v2["layers"][0]["rules"][0]["priority"] = 120
        self.registry.publish_config(cfg_v2, expected_version=1)

        stale_rb = self.registry.commit_breaker_rollback(
            expected_version=1,
            experiment_id="exp_piano_v1",
            layer_id="layer_tutor_rank",
            control_variant="ctrl_v1",
            voucher_id="rbv_stale_01",
            trigger_reason="DROPOUT_RATE_BREACH",
        )
        self.assertFalse(stale_rb.accepted)
        self.assertEqual(stale_rb.status_code, "STALE_VERSION_CONFLICT")
        self.assertEqual(stale_rb.current_version, 2)

    def test_breaker_rollback_updates_config_hash_and_persists_voucher(self) -> None:
        v1 = self.registry.bootstrap_config(_sample_config())
        rb = self.registry.commit_breaker_rollback(
            expected_version=v1.version,
            experiment_id="exp_piano_v1",
            layer_id="layer_tutor_rank",
            control_variant="ctrl_v1",
            voucher_id="rbv_piano_099",
            trigger_reason="DROPOUT_RATE_BREACH",
        )
        self.assertTrue(rb.accepted)
        self.assertEqual(rb.snapshot.version, 2)
        self.assertNotEqual(rb.snapshot.config_hash, v1.config_hash)
        self.assertIn("exp_piano_v1", rb.snapshot.active_rollbacks)
        vouchers = self.registry.list_vouchers()
        self.assertEqual(len(vouchers), 1)
        self.assertEqual(vouchers[0]["voucher_id"], "rbv_piano_099")

    def test_publish_and_rollback_broadcast_invalidation_to_three_or_more_modules(self) -> None:
        events: dict[str, list[str]] = {"ortho_layer_matrix": [], "dropout_breaker": [], "ab_decision_ledger": []}
        for name in events:
            self.registry.register_invalidation_hook(name, lambda ev, n=name: events[n].append(ev.new_hash))

        v1 = self.registry.bootstrap_config(_sample_config())
        rb = self.registry.commit_breaker_rollback(
            expected_version=v1.version,
            experiment_id="exp_piano_v1",
            layer_id="layer_tutor_rank",
            control_variant="ctrl_v1",
            voucher_id="rbv_bcast_01",
            trigger_reason="SRM_CRITICAL_BREACH",
        )
        self.assertTrue(rb.accepted)
        self.assertEqual(len(rb.invalidation.notified_modules), 3)
        for name, hashes in events.items():
            self.assertEqual(len(hashes), 2)
            self.assertEqual(hashes[-1], rb.snapshot.config_hash)

    def test_canonical_config_hash_is_invariant_to_rule_and_arm_order(self) -> None:
        cfg_a = _sample_config()
        cfg_b = _sample_config()
        cfg_b["layers"][0]["rules"][0]["arms"].reverse()
        cfg_b["layers"][0]["rules"][0]["instruments"].reverse()
        self.assertEqual(
            self.registry.preview_config_hash(cfg_a),
            self.registry.preview_config_hash(cfg_b),
        )

    def test_readonly_or_blocked_db_path_falls_back_cleanly_to_tempdir(self) -> None:
        blocker = Path(self.tmp_dir.name) / "blocker_file"
        blocker.write_text("file_not_dir", encoding="utf-8")
        fallback_store = ExpWalStore(blocker / "nested.sqlite")
        self.assertTrue(fallback_store.degraded_storage)
        self.assertIn("STORAGE_FALLBACK_TEMPDIR", fallback_store.storage_fallback_reason or "")
        reg = ExpStateRegistryService(fallback_store, default_config_key="tutor_ab_registry_test")
        snap = reg.bootstrap_config(_sample_config())
        self.assertEqual(snap.version, 1)


if __name__ == "__main__":
    unittest.main()
