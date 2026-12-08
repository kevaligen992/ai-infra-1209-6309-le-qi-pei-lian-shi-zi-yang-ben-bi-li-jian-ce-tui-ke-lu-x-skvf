"""Canonical experiment config normalizer and optimistic-lock publisher engine."""

from __future__ import annotations

import copy
from typing import Any

from tutor_match_ab.core import ConfigVersionRecord, ExpWalStore, compute_canonical_hash

from .contracts import PublishedConfigSnapshot, RollbackOverride


def canonicalize_experiment_payload(raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize experiment config payload so equivalent rule sets produce identical config_hash."""
    if not isinstance(raw_payload, dict):
        raise ValueError("Experiment config payload must be a JSON object")

    payload = copy.deepcopy(raw_payload)
    layers = payload.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("Experiment config payload must contain a non-empty 'layers' list")

    bucket_space = int(payload.get("bucket_space", 10000))
    if bucket_space <= 0:
        raise ValueError("bucket_space must be a positive integer")
    payload["bucket_space"] = bucket_space

    normalized_layers = []
    seen_layers: set[str] = set()
    for layer in layers:
        layer_id = str(layer.get("layer_id", "")).strip()
        layer_salt = str(layer.get("layer_salt", "")).strip()
        if not layer_id or not layer_salt:
            raise ValueError("Each layer must define non-empty layer_id and layer_salt")
        if layer_id in seen_layers:
            raise ValueError(f"Duplicate layer_id in config: {layer_id}")
        seen_layers.add(layer_id)

        rules = layer.get("rules", [])
        if not isinstance(rules, list):
            raise ValueError(f"Layer '{layer_id}' rules must be a list")

        normalized_rules = []
        for rule in rules:
            rule_copy = copy.deepcopy(rule)
            rule_id = str(rule_copy.get("rule_id", "")).strip()
            exp_id = str(rule_copy.get("experiment_id", "")).strip()
            if not rule_id or not exp_id:
                raise ValueError(f"Rule in layer '{layer_id}' missing rule_id or experiment_id")
            rule_copy["layer_id"] = layer_id
            rule_copy["priority"] = int(rule_copy.get("priority", 0))
            rule_copy["slot_start"] = int(rule_copy.get("slot_start", 0))
            rule_copy["slot_end"] = int(rule_copy.get("slot_end", bucket_space))
            if not (0 <= rule_copy["slot_start"] < rule_copy["slot_end"] <= bucket_space):
                raise ValueError(
                    f"Rule '{rule_id}' slot range [{rule_copy['slot_start']}, {rule_copy['slot_end']}) "
                    f"is invalid for bucket_space={bucket_space}"
                )
            instruments = sorted({str(item).strip().lower() for item in rule_copy.get("instruments", [])})
            if not instruments:
                raise ValueError(f"Rule '{rule_id}' must specify at least one target instrument")
            rule_copy["instruments"] = instruments
            rule_copy["min_grade"] = int(rule_copy.get("min_grade", 1))
            rule_copy["max_grade"] = int(rule_copy.get("max_grade", 8))

            arms = rule_copy.get("arms", [])
            if not isinstance(arms, list) or not arms:
                raise ValueError(f"Rule '{rule_id}' must define non-empty arms")
            weight_sum = sum(float(arm.get("weight", 0.0)) for arm in arms)
            if abs(weight_sum - 1.0) > 1e-6:
                raise ValueError(f"Rule '{rule_id}' arm weights must sum to 1.0 (got {weight_sum})")
            rule_copy["arms"] = sorted(
                [
                    {
                        "variant_id": str(arm["variant_id"]).strip(),
                        "weight": round(float(arm["weight"]), 6),
                        "is_control": bool(arm.get("is_control", False)),
                    }
                    for arm in arms
                ],
                key=lambda item: item["variant_id"],
            )
            normalized_rules.append(rule_copy)

        normalized_rules.sort(key=lambda item: (-item["priority"], item["rule_id"]))
        normalized_layers.append(
            {
                "layer_id": layer_id,
                "layer_salt": layer_salt,
                "description": str(layer.get("description", "")),
                "rules": normalized_rules,
            }
        )

    normalized_layers.sort(key=lambda item: item["layer_id"])
    payload["layers"] = normalized_layers

    rollbacks = payload.get("active_rollbacks", {})
    if not isinstance(rollbacks, dict):
        raise ValueError("active_rollbacks must be a mapping when provided")
    payload["active_rollbacks"] = {
        str(k): RollbackOverride.from_dict(v).to_dict() if isinstance(v, dict) else v.to_dict()
        for k, v in sorted(rollbacks.items())
    }
    return payload


def resolve_experiment_control_variant(payload: dict[str, Any], experiment_id: str) -> str | None:
    """Return the config-authoritative control variant for an experiment, if declared.

    The rollback credential must target the same variant the router would actually send traffic
    to, so callers should derive the control from the active config rather than untrusted
    telemetry. Returns None when the experiment has no rule in the payload.
    """
    for layer in payload.get("layers", []) if isinstance(payload.get("layers"), list) else []:
        for rule in layer.get("rules", []) if isinstance(layer.get("rules"), list) else []:
            if str(rule.get("experiment_id", "")).strip() != experiment_id:
                continue
            control = str(rule.get("control_variant", "")).strip()
            arms = {str(arm.get("variant_id", "")).strip() for arm in rule.get("arms", [])}
            if control and control in arms:
                return control
            # Fall back to the first arm explicitly flagged as control.
            for arm in rule.get("arms", []):
                if bool(arm.get("is_control", False)):
                    return str(arm.get("variant_id", "")).strip()
    return None


def record_to_snapshot(record: ConfigVersionRecord) -> PublishedConfigSnapshot:
    """Convert low-level WAL record into a typed PublishedConfigSnapshot."""
    raw_rollbacks = record.payload.get("active_rollbacks", {})
    active_rollbacks = {
        exp_id: RollbackOverride.from_dict(item)
        for exp_id, item in sorted(raw_rollbacks.items())
    }
    return PublishedConfigSnapshot(
        config_key=record.config_key,
        version=record.version,
        config_hash=record.config_hash,
        payload=record.payload,
        active_rollbacks=active_rollbacks,
        change_reason=record.change_reason,
        updated_by=record.updated_by,
        updated_at_utc=record.updated_at_utc,
    )


def compute_experiment_config_hash(payload: dict[str, Any]) -> str:
    """Canonicalize and hash an experiment configuration payload."""
    canonical = canonicalize_experiment_payload(payload)
    return compute_canonical_hash(canonical)


def persist_canonical_version(
    store: ExpWalStore,
    config_key: str,
    expected_version: int,
    raw_payload: dict[str, Any],
    change_reason: str,
    updated_by: str,
) -> PublishedConfigSnapshot:
    """Validate, canonicalize, and commit a new config version via WAL optimistic lock."""
    canonical = canonicalize_experiment_payload(raw_payload)
    record = store.save_config_optimistic(
        config_key=config_key,
        expected_version=expected_version,
        payload=canonical,
        change_reason=change_reason,
        updated_by=updated_by,
    )
    return record_to_snapshot(record)
