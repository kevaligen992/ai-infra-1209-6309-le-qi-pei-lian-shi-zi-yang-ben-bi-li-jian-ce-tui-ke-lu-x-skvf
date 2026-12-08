"""Command-line interface for tutor_match_ab workflows and diagnostics."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from tutor_match_ab.server import TutorMatchAbRuntime


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_demo_scenario(work_dir: Path | None = None) -> dict[str, Any]:
    """Execute standard end-to-end routing, healthy guardrail, publish, and atomic export flow."""
    root = _project_root()
    sample_dir = root / "sample_data"
    config_dir = root / "configs"
    layers_cfg = _load_json(sample_dir / "experiment_layers.json")
    requests = _load_json(sample_dir / "parent_match_requests.json")
    metrics = _load_json(sample_dir / "dirty_guardrail_metrics.json")

    temp_ctx = tempfile.TemporaryDirectory(prefix="tutor_ab_demo_") if work_dir is None else None
    base_dir = Path(temp_ctx.name) if temp_ctx is not None else Path(work_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    try:
        runtime = TutorMatchAbRuntime(
            db_path=base_dir / "demo.sqlite3",
            export_dir=base_dir / "exports",
            config_dir=config_dir,
            initial_config=layers_cfg,
        )

        routing_outputs = [runtime.handle_route(req) for req in requests[:3]]
        guardrail_healthy = runtime.handle_guardrail(metrics["healthy_snapshot"])

        snap_before = runtime.active_snapshot()
        updated_cfg = copy.deepcopy(snap_before.payload)
        for layer in updated_cfg["layers"]:
            if layer["layer_id"] == "layer_tutor_rank":
                for rule in layer["rules"]:
                    if rule["rule_id"] == "rule_piano_conservatory_v2":
                        rule["priority"] = 135

        publish_out = runtime.handle_publish(
            {
                "expected_version": snap_before.version,
                "config": updated_cfg,
                "change_reason": "demo_priority_tune",
                "updated_by": "cli_demo",
            }
        )
        post_publish_route = runtime.handle_route(requests[0])
        audit_out = runtime.handle_audit_ledger(export_filename="demo_audit_ledger.json")

        return {
            "mode": "demo",
            "status": "OK",
            "initial_version": snap_before.version,
            "initial_hash": snap_before.config_hash,
            "published_version": publish_out["current_version"],
            "published_hash": publish_out["current_hash"],
            "routed_count": len(routing_outputs),
            "routing_sample": routing_outputs[0],
            "post_publish_route": post_publish_route,
            "guardrail_healthy": guardrail_healthy,
            "publish_outcome": publish_out,
            "audit_summary": {
                "snapshot_id": audit_out["ledger"]["snapshot_id"],
                "decision_count": audit_out["ledger"]["decision_count"],
                "cache_invalidation_counts": audit_out["cache_invalidation_counts"],
                "export_content_hash": audit_out["export"]["content_hash"],
            },
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def run_degraded_scenario(work_dir: Path | None = None) -> dict[str, Any]:
    """Exercise dropout spike rollback, SRM mismatch, empty arms, OOD rejection, stale lock, and fallback."""
    root = _project_root()
    sample_dir = root / "sample_data"
    config_dir = root / "configs"
    layers_cfg = _load_json(sample_dir / "experiment_layers.json")
    requests = _load_json(sample_dir / "parent_match_requests.json")
    metrics = _load_json(sample_dir / "dirty_guardrail_metrics.json")

    temp_ctx = tempfile.TemporaryDirectory(prefix="tutor_ab_degraded_") if work_dir is None else None
    base_dir = Path(temp_ctx.name) if temp_ctx is not None else Path(work_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    try:
        blocker_file = base_dir / "readonly_blocker"
        blocker_file.write_text("occupied_file_blocking_nested_dir", encoding="utf-8")

        runtime = TutorMatchAbRuntime(
            db_path=blocker_file / "nested.sqlite3",
            export_dir=blocker_file / "exports",
            config_dir=config_dir,
            initial_config=layers_cfg,
        )
        initial_snap = runtime.active_snapshot()

        # OOD instrument + out-of-range grade + low sample count requests
        ood_results = [runtime.handle_route(req) for req in requests[3:]]

        # Dropout spike + severe SRM trips breaker and commits control rollback override
        spike_guardrail = runtime.handle_guardrail(metrics["dropout_spike_and_srm"])

        # Subsequent route for piano must now resolve to rolled-back control variant
        post_rollback_route = runtime.handle_route(requests[0])

        # Empty single arm and all-zero experiment buckets must return explicit status codes
        empty_arm_res = runtime.handle_guardrail(metrics["empty_arm_bucket"])
        all_zero_res = runtime.handle_guardrail(metrics["all_zero_bucket"])

        # Stale optimistic lock attempt using outdated initial_snap.version
        stale_publish = runtime.handle_publish(
            {
                "expected_version": initial_snap.version,
                "config": initial_snap.payload,
                "change_reason": "stale_write_attempt",
                "updated_by": "cli_degraded",
            }
        )
        audit_out = runtime.handle_audit_ledger(export_filename="degraded_audit_ledger.json")

        return {
            "mode": "degraded",
            "status": "DEGRADED_HANDLED",
            "degraded_storage": runtime.store.degraded_storage,
            "storage_fallback_reason": runtime.store.storage_fallback_reason,
            "ood_rejections": [item["uplift"] for item in ood_results],
            "spike_breaker_state": spike_guardrail["breaker"]["current_state"],
            "rollback_voucher": spike_guardrail["breaker"]["voucher"],
            "post_rollback_route": post_rollback_route["routing"],
            "empty_arm_status": empty_arm_res["stat_report"]["status_code"],
            "all_zero_status": all_zero_res["stat_report"]["status_code"],
            "stale_publish_outcome": stale_publish,
            "audit_export": audit_out["export"],
            "cache_invalidation_counts": audit_out["cache_invalidation_counts"],
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tutor_match_ab",
        description="CLI for music-tutoring A/B traffic routing, SRM guardrails, and dropout breaker.",
    )
    parser.add_argument("--db-path", default=None, help="SQLite WAL database path.")
    parser.add_argument("--export-dir", default=None, help="Audit JSON export directory.")
    parser.add_argument("--config-dir", default=None, help="Default configs directory.")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run standard end-to-end A/B workflow demo.")
    sub.add_parser("degraded", help="Run degraded/dirty data, breaker rollback, and fallback demo.")

    p_route = sub.add_parser("route", help="Route a JSON parent match request file.")
    p_route.add_argument("--input", required=True, help="Path to request JSON file.")

    p_guard = sub.add_parser("guardrail", help="Evaluate a JSON guardrail telemetry file.")
    p_guard.add_argument("--input", required=True, help="Path to guardrail metrics JSON file.")
    p_guard.add_argument("--no-auto-rollback", action="store_true")

    p_pub = sub.add_parser("publish", help="Publish a new experiment config JSON with optimistic lock.")
    p_pub.add_argument("--input", required=True, help="Path to new experiment config JSON file.")
    p_pub.add_argument("--expected-version", type=int, required=True)
    p_pub.add_argument("--reason", default="cli_publish")
    p_pub.add_argument("--updated-by", default="cli_operator")

    p_rb = sub.add_parser("rollback", help="Commit a manual control-group rollback override.")
    p_rb.add_argument("--experiment-id", required=True)
    p_rb.add_argument("--layer-id", default="layer_tutor_rank")
    p_rb.add_argument("--control-variant", required=True)
    p_rb.add_argument("--expected-version", type=int, required=True)
    p_rb.add_argument("--reason", default="CLI_MANUAL_ROLLBACK")
    p_rb.add_argument("--scope", default="EXPERIMENT")
    p_rb.add_argument("--scope-instrument", action="append", default=[])

    p_retract = sub.add_parser(
        "retract-evidence",
        help="Withdraw dropout evidence and release an evidence-less rollback.",
    )
    p_retract.add_argument("--experiment-id", required=True)
    p_retract.add_argument("--voucher-id", default=None)
    p_retract.add_argument("--reason", default="CLI_EVIDENCE_RETRACTED")

    p_audit = sub.add_parser("audit", help="Build and optionally export the hash-bound audit ledger.")
    p_audit.add_argument("--export-file", default="audit_ledger.json")
    return parser


def _create_runtime(args: argparse.Namespace) -> TutorMatchAbRuntime:
    root = _project_root()
    db_path = args.db_path or str(root / "data" / "tutor_match_ab.sqlite3")
    export_dir = args.export_dir or str(root / "data" / "exports")
    config_dir = args.config_dir or str(root / "configs")
    return TutorMatchAbRuntime(
        db_path=db_path,
        export_dir=export_dir,
        config_dir=config_dir,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        result = run_demo_scenario()
    elif args.command == "degraded":
        result = run_degraded_scenario()
    else:
        runtime = _create_runtime(args)
        if args.command == "route":
            result = runtime.handle_route(_load_json(args.input))
        elif args.command == "guardrail":
            result = runtime.handle_guardrail(
                _load_json(args.input),
                auto_commit_rollback=not args.no_auto_rollback,
            )
        elif args.command == "publish":
            result = runtime.handle_publish(
                {
                    "expected_version": args.expected_version,
                    "config": _load_json(args.input),
                    "change_reason": args.reason,
                    "updated_by": args.updated_by,
                }
            )
        elif args.command == "rollback":
            result = runtime.handle_rollback(
                {
                    "expected_version": args.expected_version,
                    "experiment_id": args.experiment_id,
                    "layer_id": args.layer_id,
                    "control_variant": args.control_variant,
                    "trigger_reason": args.reason,
                    "scope": args.scope,
                    "scope_instruments": args.scope_instrument,
                }
            )
        elif args.command == "retract-evidence":
            result = runtime.handle_retract_evidence(
                {
                    "experiment_id": args.experiment_id,
                    "voucher_id": args.voucher_id,
                    "reason": args.reason,
                }
            )
        elif args.command == "audit":
            result = runtime.handle_audit_ledger(export_filename=args.export_file)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
