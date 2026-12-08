"""Public contracts for the trial-lesson dropout circuit breaker and rollback vouchers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

STATE_CLOSED = "CLOSED"
STATE_OPEN = "OPEN"
STATE_HALF_OPEN = "HALF_OPEN"

# Rollback scope: which traffic a voucher/override cuts back to the original control arm.
SCOPE_EXPERIMENT = "EXPERIMENT"  # whole arm across every instrument (legacy/no-breakdown telemetry)
SCOPE_INSTRUMENTS = "INSTRUMENTS"  # only the listed instruments that actually degraded


@dataclass(frozen=True)
class BreakerPolicy:
    """Thresholds and cooldown timings governing automatic experiment circuit breaking."""

    max_dropout_rate: float = 0.22
    max_dropout_lift_abs: float = 0.05
    max_complaint_rate: float = 0.08
    min_arm_impressions: int = 30
    cooldown_seconds: int = 1800
    half_open_probe_ratio: float = 0.10
    half_open_success_required: int = 3

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BreakerPolicy":
        return cls(
            max_dropout_rate=float(data.get("max_dropout_rate", 0.22)),
            max_dropout_lift_abs=float(data.get("max_dropout_lift_abs", 0.05)),
            max_complaint_rate=float(data.get("max_complaint_rate", 0.08)),
            min_arm_impressions=int(data.get("min_arm_impressions", 30)),
            cooldown_seconds=int(data.get("cooldown_seconds", 1800)),
            half_open_probe_ratio=float(data.get("half_open_probe_ratio", 0.10)),
            half_open_success_required=int(data.get("half_open_success_required", 3)),
        )


@dataclass(frozen=True)
class RollbackVoucher:
    """Signed deterministic credential authorizing rollback to the original control arm.

    ``scope`` is adjudicated by the system from observed per-instrument evidence, not chosen by the
    caller: ``EXPERIMENT`` cuts the whole arm, ``INSTRUMENTS`` cuts only ``scope_instruments``. The
    credential records exactly which traffic it authorizes so the applied override and the routed
    destination can be audited against it.
    """

    voucher_id: str
    experiment_id: str
    layer_id: str
    control_variant: str
    trigger_reasons: tuple[str, ...]
    issued_at_utc: str
    cooldown_until_utc: str
    config_hash: str
    max_observed_dropout_rate: float | None
    srm_p_value: float
    scope: str = SCOPE_EXPERIMENT
    scope_instruments: tuple[str, ...] = ()
    # Fingerprint of the evidence that justified this rollback. When that evidence is later
    # retracted/revoked this scope must no longer be applied.
    evidence_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "voucher_id": self.voucher_id,
            "experiment_id": self.experiment_id,
            "layer_id": self.layer_id,
            "control_variant": self.control_variant,
            "trigger_reasons": list(self.trigger_reasons),
            "issued_at_utc": self.issued_at_utc,
            "cooldown_until_utc": self.cooldown_until_utc,
            "config_hash": self.config_hash,
            "max_observed_dropout_rate": self.max_observed_dropout_rate,
            "srm_p_value": self.srm_p_value,
            "scope": self.scope,
            "scope_instruments": list(self.scope_instruments),
            "evidence_fingerprint": self.evidence_fingerprint,
        }

    def covers_instrument(self, instrument: str) -> bool:
        """Return True when this credential authorizes rolling back the given instrument."""
        if self.scope == SCOPE_EXPERIMENT:
            return True
        return instrument in self.scope_instruments


@dataclass(frozen=True)
class BreakerStateRecord:
    """Current finite-state-machine snapshot for one experiment's circuit breaker."""

    experiment_id: str
    layer_id: str
    control_variant: str
    state: str = STATE_CLOSED
    opened_at_utc: str | None = None
    cooldown_until_utc: str | None = None
    half_open_successes: int = 0
    active_voucher: RollbackVoucher | None = None
    last_config_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "layer_id": self.layer_id,
            "control_variant": self.control_variant,
            "state": self.state,
            "opened_at_utc": self.opened_at_utc,
            "cooldown_until_utc": self.cooldown_until_utc,
            "half_open_successes": self.half_open_successes,
            "active_voucher": self.active_voucher.to_dict() if self.active_voucher else None,
            "last_config_hash": self.last_config_hash,
        }


@dataclass(frozen=True)
class BreakerEvaluationResult:
    """Result of evaluating a guardrail statistical report through the dropout breaker FSM."""

    experiment_id: str
    layer_id: str
    control_variant: str
    previous_state: str
    current_state: str
    tripped: bool
    recovered: bool
    action: str
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    voucher: RollbackVoucher | None = None
    allowed_traffic_ratio: float = 1.0
    half_open_successes: int = 0
    config_hash: str = ""
    served_from_cache: bool = False
    scope: str = SCOPE_EXPERIMENT
    scope_instruments: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "layer_id": self.layer_id,
            "control_variant": self.control_variant,
            "previous_state": self.previous_state,
            "current_state": self.current_state,
            "tripped": self.tripped,
            "recovered": self.recovered,
            "action": self.action,
            "reason_codes": list(self.reason_codes),
            "voucher": self.voucher.to_dict() if self.voucher else None,
            "allowed_traffic_ratio": self.allowed_traffic_ratio,
            "half_open_successes": self.half_open_successes,
            "config_hash": self.config_hash,
            "served_from_cache": self.served_from_cache,
            "scope": self.scope,
            "scope_instruments": list(self.scope_instruments),
        }
