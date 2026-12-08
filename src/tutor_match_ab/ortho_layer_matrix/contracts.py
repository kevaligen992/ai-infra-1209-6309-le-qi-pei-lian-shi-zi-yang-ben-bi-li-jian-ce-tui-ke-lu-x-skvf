"""Public contracts for orthogonal layer traffic arbitration and UTC window auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class ExperimentArm:
    """Single treatment or control arm inside an experiment rule."""

    variant_id: str
    weight: float
    is_control: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "weight": self.weight,
            "is_control": self.is_control,
        }


@dataclass(frozen=True)
class ExperimentRule:
    """Mutually exclusive traffic slot rule with explicit priority and half-open UTC window."""

    rule_id: str
    experiment_id: str
    layer_id: str
    priority: int
    instruments: tuple[str, ...]
    min_grade: int
    max_grade: int
    slot_start: int
    slot_end: int
    start_utc: datetime
    end_utc: datetime
    control_variant: str
    arms: tuple[ExperimentArm, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "experiment_id": self.experiment_id,
            "layer_id": self.layer_id,
            "priority": self.priority,
            "instruments": list(self.instruments),
            "min_grade": self.min_grade,
            "max_grade": self.max_grade,
            "slot_start": self.slot_start,
            "slot_end": self.slot_end,
            "start_utc": _iso_utc(self.start_utc),
            "end_utc": _iso_utc(self.end_utc),
            "control_variant": self.control_variant,
            "arms": [arm.to_dict() for arm in self.arms],
        }


@dataclass(frozen=True)
class OrthogonalLayer:
    """An orthogonal traffic layer whose internal experiment rules are mutually exclusive."""

    layer_id: str
    layer_salt: str
    description: str
    rules: tuple[ExperimentRule, ...]


@dataclass(frozen=True)
class WindowOverlapConflict:
    """Static or runtime audit record of two rules with intersecting slots and UTC windows."""

    layer_id: str
    higher_rule_id: str
    lower_rule_id: str
    overlap_slot_start: int
    overlap_slot_end: int
    overlap_start_utc: str
    overlap_end_utc: str
    shared_instruments: tuple[str, ...]
    resolution_rule: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "higher_rule_id": self.higher_rule_id,
            "lower_rule_id": self.lower_rule_id,
            "overlap_slot_start": self.overlap_slot_start,
            "overlap_slot_end": self.overlap_slot_end,
            "overlap_start_utc": self.overlap_start_utc,
            "overlap_end_utc": self.overlap_end_utc,
            "shared_instruments": list(self.shared_instruments),
            "resolution_rule": self.resolution_rule,
        }


@dataclass(frozen=True)
class ConflictAuditEntry:
    """Audit record emitted when multiple active rules match the same request in one layer."""

    layer_id: str
    bucket_id: int
    winner_rule_id: str
    winner_priority: int
    suppressed_rule_ids: tuple[str, ...]
    conflict_reason: str
    resolution_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "bucket_id": self.bucket_id,
            "winner_rule_id": self.winner_rule_id,
            "winner_priority": self.winner_priority,
            "suppressed_rule_ids": list(self.suppressed_rule_ids),
            "conflict_reason": self.conflict_reason,
            "resolution_key": self.resolution_key,
        }


@dataclass(frozen=True)
class LayerRoutingDecision:
    """Deterministic assignment result for one orthogonal layer."""

    layer_id: str
    bucket_id: int
    matched: bool
    status_code: str
    rule_id: str | None
    experiment_id: str | None
    variant_id: str | None
    is_control: bool
    rolled_back_to_control: bool
    rollback_voucher_id: str | None
    candidate_rule_count: int
    inactive_window_rules: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "bucket_id": self.bucket_id,
            "matched": self.matched,
            "status_code": self.status_code,
            "rule_id": self.rule_id,
            "experiment_id": self.experiment_id,
            "variant_id": self.variant_id,
            "is_control": self.is_control,
            "rolled_back_to_control": self.rolled_back_to_control,
            "rollback_voucher_id": self.rollback_voucher_id,
            "candidate_rule_count": self.candidate_rule_count,
            "inactive_window_rules": list(self.inactive_window_rules),
        }


@dataclass(frozen=True)
class MatrixRoutingReceipt:
    """Complete orthogonal routing decision across all layers plus conflict and window audits."""

    request_id: str
    family_id: str
    instrument: str
    exam_grade: int
    eval_time_utc: str
    config_version: int
    config_hash: str
    layer_decisions: tuple[LayerRoutingDecision, ...]
    conflict_audit: tuple[ConflictAuditEntry, ...]
    window_overlaps: tuple[WindowOverlapConflict, ...]
    served_from_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "family_id": self.family_id,
            "instrument": self.instrument,
            "exam_grade": self.exam_grade,
            "eval_time_utc": self.eval_time_utc,
            "config_version": self.config_version,
            "config_hash": self.config_hash,
            "layer_decisions": [d.to_dict() for d in self.layer_decisions],
            "conflict_audit": [c.to_dict() for c in self.conflict_audit],
            "window_overlaps": [w.to_dict() for w in self.window_overlaps],
            "served_from_cache": self.served_from_cache,
        }
