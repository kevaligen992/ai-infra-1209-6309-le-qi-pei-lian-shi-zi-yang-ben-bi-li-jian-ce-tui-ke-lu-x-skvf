"""End-to-end integration tests covering CLI, HTTP server, cross-module invalidation, and fallbacks."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tutor_match_ab.cli import run_degraded_scenario, run_demo_scenario
from tutor_match_ab.server import TutorMatchAbRuntime, create_http_server


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestEndToEndTutorMatchAb(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(prefix="tutor_ab_e2e_")
        self.base = Path(self.tmp_dir.name)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_cli_demo_and_degraded_subcommands_return_structured_json(self) -> None:
        env = {"PYTHONPATH": str(PROJECT_ROOT / "src")}
        for subcmd, expected_mode in (("demo", "demo"), ("degraded", "degraded")):
            proc = subprocess.run(
                [sys.executable, "-m", "tutor_match_ab.cli", subcmd],
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], expected_mode)

    def test_http_server_exposes_all_endpoints_and_enforces_optimistic_lock(self) -> None:
        sample_layers = json.loads((PROJECT_ROOT / "sample_data/experiment_layers.json").read_text(encoding="utf-8"))
        sample_reqs = json.loads((PROJECT_ROOT / "sample_data/parent_match_requests.json").read_text(encoding="utf-8"))
        sample_metrics = json.loads(
            (PROJECT_ROOT / "sample_data/dirty_guardrail_metrics.json").read_text(encoding="utf-8")
        )

        runtime = TutorMatchAbRuntime(
            db_path=self.base / "http.sqlite3",
            export_dir=self.base / "exports",
            config_dir=PROJECT_ROOT / "configs",
            initial_config=sample_layers,
        )
        server = create_http_server("127.0.0.1", 0, runtime)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            code, health = _http_json(f"{base_url}/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            v1_version = health["config_version"]
            v1_hash = health["config_hash"]

            code, routes = _http_json(f"{base_url}/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 7)

            code, routed = _http_json(f"{base_url}/api/ab/route", method="POST", payload=sample_reqs[0])
            self.assertEqual(code, 200)
            self.assertEqual(routed["config_hash"], v1_hash)

            code, guard = _http_json(
                f"{base_url}/api/ab/guardrail",
                method="POST",
                payload=sample_metrics["dropout_spike_and_srm"],
            )
            self.assertEqual(code, 200)
            self.assertEqual(guard["breaker"]["current_state"], "OPEN")
            self.assertNotEqual(guard["config_hash"], v1_hash)

            # Stale publish using v1_version must return HTTP 409 Conflict
            code, stale = _http_json(
                f"{base_url}/api/ab/publish",
                method="POST",
                payload={"expected_version": v1_version, "config": sample_layers},
            )
            self.assertEqual(code, 409)
            self.assertEqual(stale["status_code"], "STALE_VERSION_CONFLICT")

            # Manual rollback on current version succeeds and bumps config_hash again
            code, rb = _http_json(
                f"{base_url}/api/ab/rollback",
                method="POST",
                payload={
                    "expected_version": guard["config_version"],
                    "experiment_id": "exp_rhythm_match_v3",
                    "layer_id": "layer_tutor_rank",
                    "control_variant": "control_tempo_base",
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(rb["accepted"])

            code, ledger = _http_json(f"{base_url}/api/audit/ledger")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(ledger["cache_invalidation_counts"]["ortho_layer_matrix"], 3)
            self.assertGreaterEqual(ledger["cache_invalidation_counts"]["dropout_breaker"], 3)
            self.assertGreaterEqual(ledger["cache_invalidation_counts"]["ab_decision_ledger"], 3)
        finally:
            server.shutdown()
            server.server_close()

    def test_cross_module_breaker_rollback_propagates_hash_and_invalidates_three_caches(self) -> None:
        sample_layers = json.loads((PROJECT_ROOT / "sample_data/experiment_layers.json").read_text(encoding="utf-8"))
        sample_reqs = json.loads((PROJECT_ROOT / "sample_data/parent_match_requests.json").read_text(encoding="utf-8"))
        sample_metrics = json.loads(
            (PROJECT_ROOT / "sample_data/dirty_guardrail_metrics.json").read_text(encoding="utf-8")
        )
        runtime = TutorMatchAbRuntime(
            db_path=self.base / "prop.sqlite3",
            export_dir=self.base / "exports",
            config_dir=PROJECT_ROOT / "configs",
            initial_config=sample_layers,
        )
        # Warm caches in M2, M4, M7
        first_route = runtime.handle_route(sample_reqs[0])
        second_route = runtime.handle_route(sample_reqs[0])
        self.assertTrue(second_route["routing"]["served_from_cache"])
        runtime.handle_audit_ledger()
        self.assertGreaterEqual(runtime.matrix_service.cache_size, 1)
        self.assertGreaterEqual(runtime.ledger_service.cache_size, 1)

        inv_before = (
            runtime.matrix_service.invalidation_count,
            runtime.breaker_service.invalidation_count,
            runtime.ledger_service.invalidation_count,
        )

        # Trigger dropout spike -> commits rollback override -> broadcasts new config_hash to 3 modules
        guard_out = runtime.handle_guardrail(sample_metrics["dropout_spike_and_srm"])
        self.assertNotEqual(guard_out["config_hash"], first_route["config_hash"])
        self.assertEqual(runtime.matrix_service.invalidation_count, inv_before[0] + 1)
        self.assertEqual(runtime.breaker_service.invalidation_count, inv_before[1] + 1)
        self.assertEqual(runtime.ledger_service.invalidation_count, inv_before[2] + 1)
        self.assertEqual(runtime.matrix_service.cache_size, 0)
        self.assertEqual(runtime.ledger_service.cache_size, 0)

        # Next routing decision must miss cache and immediately serve control_legacy_cf
        after_route = runtime.handle_route(sample_reqs[0])
        self.assertFalse(after_route["routing"]["served_from_cache"])
        rank_dec = next(
            d for d in after_route["routing"]["layer_decisions"] if d["layer_id"] == "layer_tutor_rank"
        )
        self.assertTrue(rank_dec["rolled_back_to_control"])
        self.assertEqual(rank_dec["variant_id"], "control_legacy_cf")

    def test_dirty_and_degraded_sample_data_completes_without_crash(self) -> None:
        out = run_degraded_scenario(work_dir=self.base / "degraded_run")
        self.assertEqual(out["status"], "DEGRADED_HANDLED")
        self.assertTrue(out["degraded_storage"])
        self.assertEqual(out["spike_breaker_state"], "OPEN")
        self.assertEqual(out["empty_arm_status"], "EMPTY_ARM_ZERO_IMPRESSIONS")
        self.assertEqual(out["all_zero_status"], "EMPTY_EXPERIMENT_ALL_ZERO")
        self.assertEqual(out["stale_publish_outcome"]["status_code"], "STALE_VERSION_CONFLICT")
        self.assertTrue(all(item["decision_status"] == "OOD_REJECTED" for item in out["ood_rejections"]))

    def test_readonly_fallback_with_blocker_file_nested_sqlite_succeeds(self) -> None:
        blocker_file = self.base / "blocker_file"
        blocker_file.write_text("blocks nested path", encoding="utf-8")
        runtime = TutorMatchAbRuntime(
            db_path=blocker_file / "nested.sqlite",
            export_dir=blocker_file / "nested_exports",
            config_dir=PROJECT_ROOT / "configs",
        )
        self.assertTrue(runtime.store.degraded_storage)
        audit = runtime.handle_audit_ledger(export_filename="fallback_audit.json")
        self.assertTrue(audit["export"]["degraded_storage"])
        self.assertTrue(Path(audit["export"]["written_path"]).is_file())

    def test_idempotent_replay_produces_identical_routing_and_snapshot_ids(self) -> None:
        out_a = run_demo_scenario(work_dir=self.base / "replay_a")
        out_b = run_demo_scenario(work_dir=self.base / "replay_b")
        self.assertEqual(out_a["initial_hash"], out_b["initial_hash"])
        self.assertEqual(out_a["published_hash"], out_b["published_hash"])
        self.assertEqual(
            out_a["routing_sample"]["routing"]["layer_decisions"],
            out_b["routing_sample"]["routing"]["layer_decisions"],
        )
        self.assertEqual(
            out_a["audit_summary"]["snapshot_id"],
            out_b["audit_summary"]["snapshot_id"],
        )

    def test_reordered_sample_experiment_layers_produce_identical_routing_receipts(self) -> None:
        sample_layers = json.loads((PROJECT_ROOT / "sample_data/experiment_layers.json").read_text(encoding="utf-8"))
        sample_reqs = json.loads((PROJECT_ROOT / "sample_data/parent_match_requests.json").read_text(encoding="utf-8"))

        reversed_layers = copy.deepcopy(sample_layers)
        for layer in reversed_layers["layers"]:
            layer["rules"].reverse()
        reversed_layers["layers"].reverse()

        rt_a = TutorMatchAbRuntime(
            db_path=self.base / "order_a.sqlite3",
            export_dir=self.base / "exp_a",
            config_dir=PROJECT_ROOT / "configs",
            initial_config=sample_layers,
        )
        rt_b = TutorMatchAbRuntime(
            db_path=self.base / "order_b.sqlite3",
            export_dir=self.base / "exp_b",
            config_dir=PROJECT_ROOT / "configs",
            initial_config=reversed_layers,
        )
        self.assertEqual(rt_a.active_snapshot().config_hash, rt_b.active_snapshot().config_hash)
        for req in sample_reqs:
            ra = rt_a.handle_route(req)
            rb = rt_b.handle_route(req)
            self.assertEqual(ra["routing"]["layer_decisions"], rb["routing"]["layer_decisions"])
            self.assertEqual(ra["routing"]["conflict_audit"], rb["routing"]["conflict_audit"])


if __name__ == "__main__":
    unittest.main()
