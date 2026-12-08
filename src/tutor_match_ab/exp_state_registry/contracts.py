"""Public contracts for experiment configuration versioning and cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RollbackOverride:
    """Forced control-variant override applied when a circuit breaker trips.

    ``scope`` mirrors the voucher adjudication: ``EXPERIMENT`` overrides the whole arm, while
    ``INSTRUMENTS`` overrides only the listed instruments. ``evidence_fingerprint`` binds the
    override to the evidence that justified it so retraction can invalidate it.
    """

    experiment_id: str
    layer_id: str
    control_variant: str
    voucher_id: str
    trigger_reason: str
    applied_at_utc: str
    scope: str = "EXPERIMENT"
    scope_instruments: tuple[str, ...] = ()
    evidence_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize rollback override into canonical dict."""
        return {
            "experiment_id": self.experiment_id,
            "layer_id": self.layer_id,
            "control_variant": self.control_variant,
            "voucher_id": self.voucher_id,
            "trigger_reason": self.trigger_reason,
            "applied_at_utc": self.applied_at_utc,
            "scope": self.scope,
            "scope_instruments": list(self.scope_instruments),
            "evidence_fingerprint": self.evidence_fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RollbackOverride":
        """Deserialize rollback override from dictionary."""
        return cls(
            experiment_id=str(data["experiment_id"]),
            layer_id=str(data["layer_id"]),
            control_variant=str(data["control_variant"]),
            voucher_id=str(data["voucher_id"]),
            trigger_reason=str(data["trigger_reason"]),
            applied_at_utc=str(data["applied_at_utc"]),
            scope=str(data.get("scope", "EXPERIMENT")),
            scope_instruments=tuple(str(x) for x in data.get("scope_instruments", ())),
            evidence_fingerprint=str(data.get("evidence_fingerprint", "")),
        )

    def covers_instrument(self, instrument: str) -> bool:
        """Return True when this override applies to the given instrument."""
        if self.scope != "INSTRUMENTS":
            return True
        return instrument in self.scope_instruments


@dataclass(frozen=True)
class PublishedConfigSnapshot:
    """Immutable active configuration snapshot with canonical config_hash."""

    config_key: str
    version: int
    config_hash: str
    payload: dict[str, Any]
    active_rollbacks: dict[str, RollbackOverride]
    change_reason: str
    updated_by: str
    updated_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot metadata and payload."""
        return {
            "config_key": self.config_key,
            "version": self.version,
            "config_hash": self.config_hash,
            "change_reason": self.change_reason,
            "updated_by": self.updated_by,
            "updated_at_utc": self.updated_at_utc,
            "active_rollbacks": {k: v.to_dict() for k, v in sorted(self.active_rollbacks.items())},
            "payload": self.payload,
        }


@dataclass(frozen=True)
class InvalidationEvent:
    """Event broadcast to downstream modules when config_hash changes."""

    config_key: str
    previous_hash: str | None
    new_hash: str
    new_version: int
    reason: str
    generation: int
    notified_modules: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize invalidation broadcast metadata."""
        return {
            "config_key": self.config_key,
            "previous_hash": self.previous_hash,
            "new_hash": self.new_hash,
            "new_version": self.new_version,
            "reason": self.reason,
            "generation": self.generation,
            "notified_modules": list(self.notified_modules),
        }


@dataclass(frozen=True)
class ConfigPublishOutcome:
    """Result of an optimistic-lock config publish or breaker rollback commit."""

    accepted: bool
    status_code: str
    snapshot: PublishedConfigSnapshot | None
    invalidation: InvalidationEvent | None
    error_message: str | None = None
    current_version: int | None = None
    current_hash: str | None = None
    degraded_storage: bool = False
    storage_fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome for API/CLI reporting."""
        return {
            "accepted": self.accepted,
            "status_code": self.status_code,
            "snapshot": self.snapshot.to_dict() if self.snapshot else None,
            "invalidation": self.invalidation.to_dict() if self.invalidation else None,
            "error_message": self.error_message,
            "current_version": self.current_version,
            "current_hash": self.current_hash,
            "degraded_storage": self.degraded_storage,
            "storage_fallback_reason": self.storage_fallback_reason,
        }
