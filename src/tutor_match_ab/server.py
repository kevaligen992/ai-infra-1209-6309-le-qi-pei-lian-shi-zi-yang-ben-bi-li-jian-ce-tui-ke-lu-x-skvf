"""HTTP server and unified service runtime for tutor_match_ab."""

from __future__ import annotations

import argparse
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from tutor_match_ab.ab_decision_ledger import AbDecisionLedgerService
from tutor_match_ab.core import ExpWalStore
from tutor_match_ab.dropout_breaker import BreakerPolicy, DropoutBreakerService
from tutor_match_ab.exp_state_registry import ExpStateRegistryService
from tutor_match_ab.lesson_req_router import LessonRequestRouterService, RequestValidationError
from tutor_match_ab.ortho_layer_matrix import OrthoLayerMatrixService
from tutor_match_ab.srm_guardrail_stat import SrmGuardrailStatService
from tutor_match_ab.uplift_cal_eval import CalibrationEnvelope, UpliftCalEvalService


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


class TutorMatchAbRuntime:
    """Wires the 7 independent modules with M6 config_hash cache invalidation hooks."""

    def __init__(
        self,
        *,
        db_path: str | Path,
        export_dir: str | Path,
        config_dir: str | Path | None = None,
        initial_config: dict[str, Any] | None = None,
        guardrail_rules: dict[str, Any] | None = None,
    ) -> None:
        cfg_dir = Path(config_dir) if config_dir is not None else (_default_project_root() / "configs")
        default_cfg = (
            initial_config
            if initial_config is not None
            else _load_json_file(cfg_dir / "ab_layer_defaults.json")
        )
        rules_cfg = (
            guardrail_rules
            if guardrail_rules is not None
            else _load_json_file(cfg_dir / "dropout_guardrail_rules.json")
        )

        self.config_dir = cfg_dir
        self.export_dir = Path(export_dir)
        self.config_key = str(default_cfg.get("config_key", "tutor_match_ab_default"))

        self.store = ExpWalStore(db_path)
        self.router_service = LessonRequestRouterService(
            default_bucket_space=int(default_cfg.get("bucket_space", 10000))
        )
        self.registry_service = ExpStateRegistryService(
            self.store,
            default_config_key=self.config_key,
        )
        self.matrix_service = OrthoLayerMatrixService(router_service=self.router_service)
        self.stat_service = SrmGuardrailStatService(
            srm_alpha=float(rules_cfg.get("srm_alpha", 0.001)),
            srm_critical_alpha=float(rules_cfg.get("srm_critical_alpha", 0.0001)),
        )
        self.breaker_service = DropoutBreakerService(policy=BreakerPolicy.from_dict(rules_cfg))
        self.uplift_service = UpliftCalEvalService(envelope=CalibrationEnvelope.from_dict(rules_cfg))
        self.ledger_service = AbDecisionLedgerService(store=self.store)

        # Subscribe >=3 downstream modules to M6 config_hash invalidation broadcasts.
        self.registry_service.register_invalidation_hook(
            "ortho_layer_matrix",
            self.matrix_service.invalidate_on_config_change,
        )
        self.registry_service.register_invalidation_hook(
            "dropout_breaker",
            self.breaker_service.invalidate_on_config_change,
        )
        self.registry_service.register_invalidation_hook(
            "ab_decision_ledger",
            self.ledger_service.invalidate_on_config_change,
        )

        self.registry_service.bootstrap_config(default_cfg, config_key=self.config_key)

    def active_snapshot(self):
        snapshot = self.registry_service.get_active_snapshot(self.config_key)
        if snapshot is None:
            raise RuntimeError("Active experiment configuration is missing")
        return snapshot

    def handle_route(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Parse request, arbitrate orthogonal layers, evaluate uplift calibration, and log decision."""
        snapshot = self.active_snapshot()
        normalized = self.router_service.parse_request(payload, strict_envelope=False)
        receipt = self.matrix_service.route_request(normalized, snapshot, use_cache=True)
        uplift = (
            self.uplift_service.evaluate_request(normalized)
            if normalized.candidate_logits or not normalized.is_supported_instrument or not normalized.is_grade_in_range
            else None
        )
        self.ledger_service.record_routing_decision(receipt, uplift=uplift)
        return {
            "request": normalized.to_dict(),
            "routing": receipt.to_dict(),
            "uplift": uplift.to_dict() if uplift is not None else None,
            "config_version": snapshot.version,
            "config_hash": snapshot.config_hash,
        }

    def handle_guardrail(self, payload: dict[str, Any], *, auto_commit_rollback: bool = True) -> dict[str, Any]:
        """Run SRM + Welford stats, advance dropout breaker FSM, and optionally persist rollback override."""
        snapshot = self.active_snapshot()
        stat_report = self.stat_service.evaluate_snapshot(payload)
        breaker_result = self.breaker_service.evaluate_guardrail(
            stat_report,
            config_hash=snapshot.config_hash,
            use_cache=False,
        )

        rollback_commit: dict[str, Any] | None = None
        if auto_commit_rollback and breaker_result.tripped and breaker_result.voucher is not None:
            outcome = self.registry_service.commit_breaker_rollback(
                expected_version=snapshot.version,
                experiment_id=breaker_result.experiment_id,
                layer_id=breaker_result.layer_id,
                control_variant=breaker_result.control_variant,
                voucher_id=breaker_result.voucher.voucher_id,
                trigger_reason=",".join(breaker_result.reason_codes),
                voucher_payload=breaker_result.voucher.to_dict(),
                config_key=self.config_key,
            )
            rollback_commit = outcome.to_dict()
            if outcome.accepted and outcome.snapshot is not None:
                snapshot = outcome.snapshot

        self.ledger_service.record_guardrail_event(
            stat_report,
            breaker_result,
            config_version=snapshot.version,
            config_hash=snapshot.config_hash,
        )
        return {
            "stat_report": stat_report.to_dict(),
            "breaker": breaker_result.to_dict(),
            "rollback_commit": rollback_commit,
            "config_version": snapshot.version,
            "config_hash": snapshot.config_hash,
        }

    def handle_publish(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish a new experiment configuration using optimistic-lock version check."""
        expected_version = int(payload["expected_version"])
        new_config = dict(payload["config"])
        change_reason = str(payload.get("change_reason", "api_publish"))
        updated_by = str(payload.get("updated_by", "operator"))
        outcome = self.registry_service.publish_config(
            new_config,
            expected_version=expected_version,
            change_reason=change_reason,
            updated_by=updated_by,
            config_key=self.config_key,
        )
        return outcome.to_dict()

    def handle_rollback(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Explicitly commit a control-group rollback voucher via optimistic lock."""
        snapshot = self.active_snapshot()
        expected_version = int(payload.get("expected_version", snapshot.version))
        experiment_id = str(payload["experiment_id"]).strip()
        layer_id = str(payload.get("layer_id", "layer_tutor_rank")).strip()
        control_variant = str(payload["control_variant"]).strip()
        voucher_id = str(payload.get("voucher_id", f"rbv_manual_{experiment_id}")).strip()
        trigger_reason = str(payload.get("trigger_reason", "MANUAL_ROLLBACK")).strip()
        outcome = self.registry_service.commit_breaker_rollback(
            expected_version=expected_version,
            experiment_id=experiment_id,
            layer_id=layer_id,
            control_variant=control_variant,
            voucher_id=voucher_id,
            trigger_reason=trigger_reason,
            updated_by=str(payload.get("updated_by", "operator")),
            config_key=self.config_key,
        )
        return outcome.to_dict()

    def handle_audit_ledger(self, *, export_filename: str | None = None) -> dict[str, Any]:
        """Build hash-bound audit snapshot and optionally export it atomically to JSON."""
        snapshot = self.active_snapshot()
        ledger = self.ledger_service.build_snapshot(
            config_version=snapshot.version,
            config_hash=snapshot.config_hash,
            use_cache=True,
        )
        export_summary = None
        if export_filename:
            export_res = self.ledger_service.export_snapshot_json(
                self.export_dir / export_filename,
                config_version=snapshot.version,
                config_hash=snapshot.config_hash,
            )
            export_summary = export_res.to_dict()
        return {
            "ledger": ledger.to_dict(),
            "export": export_summary,
            "cache_invalidation_counts": {
                "ortho_layer_matrix": self.matrix_service.invalidation_count,
                "dropout_breaker": self.breaker_service.invalidation_count,
                "ab_decision_ledger": self.ledger_service.invalidation_count,
            },
            "storage": {
                "active_db_path": str(self.store.active_db_path),
                "degraded_storage": self.store.degraded_storage,
                "fallback_reason": self.store.storage_fallback_reason,
            },
        }


EXPOSED_ROUTES: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service health, config version, and active config_hash"},
    {"method": "GET", "path": "/routes", "summary": "Exposed API endpoints and active orthogonal layers"},
    {"method": "POST", "path": "/api/ab/route", "summary": "Deterministic orthogonal A/B routing and uplift calibration"},
    {"method": "POST", "path": "/api/ab/guardrail", "summary": "SRM chi-square, Welford variance, and dropout breaker check"},
    {"method": "POST", "path": "/api/ab/publish", "summary": "Optimistic-lock config publish and cache invalidation"},
    {"method": "POST", "path": "/api/ab/rollback", "summary": "Persist control-group rollback voucher and refresh config_hash"},
    {"method": "GET", "path": "/api/audit/ledger", "summary": "Retrieve hash-bound decision and rollback audit ledger"},
]


def create_http_server(
    host: str,
    port: int,
    runtime: TutorMatchAbRuntime,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the provided TutorMatchAbRuntime."""

    class TutorAbRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/healthz":
                    snap = runtime.active_snapshot()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "service": "tutor_match_ab",
                            "config_key": snap.config_key,
                            "config_version": snap.version,
                            "config_hash": snap.config_hash,
                            "degraded_storage": runtime.store.degraded_storage,
                        },
                    )
                    return
                if path == "/routes":
                    snap = runtime.active_snapshot()
                    layers = [
                        {
                            "layer_id": layer["layer_id"],
                            "rule_count": len(layer.get("rules", [])),
                        }
                        for layer in snap.payload.get("layers", [])
                    ]
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "routes": EXPOSED_ROUTES,
                            "active_layers": layers,
                            "config_version": snap.version,
                            "config_hash": snap.config_hash,
                        },
                    )
                    return
                if path == "/api/audit/ledger":
                    self._send_json(HTTPStatus.OK, runtime.handle_audit_ledger())
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/ab/route":
                    self._send_json(HTTPStatus.OK, runtime.handle_route(body))
                    return
                if path == "/api/ab/guardrail":
                    auto_commit = bool(body.get("auto_commit_rollback", True))
                    self._send_json(
                        HTTPStatus.OK,
                        runtime.handle_guardrail(body, auto_commit_rollback=auto_commit),
                    )
                    return
                if path == "/api/ab/publish":
                    result = runtime.handle_publish(body)
                    code = HTTPStatus.OK if result["accepted"] else HTTPStatus.CONFLICT
                    self._send_json(code, result)
                    return
                if path == "/api/ab/rollback":
                    result = runtime.handle_rollback(body)
                    code = HTTPStatus.OK if result["accepted"] else HTTPStatus.CONFLICT
                    self._send_json(code, result)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
            except (RequestValidationError, KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), TutorAbRequestHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run tutor_match_ab HTTP server.")
    parser.add_argument("--host", default=os.environ.get("TUTOR_AB_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TUTOR_AB_PORT", "8000")))
    parser.add_argument(
        "--db-path",
        default=os.environ.get("TUTOR_AB_DB_PATH", str(_default_project_root() / "data" / "tutor_match_ab.sqlite3")),
    )
    parser.add_argument(
        "--export-dir",
        default=os.environ.get("TUTOR_AB_EXPORT_DIR", str(_default_project_root() / "data" / "exports")),
    )
    parser.add_argument(
        "--config-dir",
        default=os.environ.get("TUTOR_AB_CONFIG_DIR", str(_default_project_root() / "configs")),
    )
    args = parser.parse_args(argv)
    runtime = TutorMatchAbRuntime(
        db_path=args.db_path,
        export_dir=args.export_dir,
        config_dir=args.config_dir,
    )
    server = create_http_server(args.host, args.port, runtime)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
