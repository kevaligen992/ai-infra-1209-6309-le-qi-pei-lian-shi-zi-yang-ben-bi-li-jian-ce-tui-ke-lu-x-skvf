"""Public service facade for M4 trial-lesson dropout circuit breaker and cache invalidation."""

from __future__ import annotations

from tutor_match_ab.exp_state_registry.contracts import InvalidationEvent
from tutor_match_ab.srm_guardrail_stat.contracts import GuardrailStatReport

from .breaker_fsm import compute_evidence_fingerprint, transition_breaker_state
from .contracts import (
    SCOPE_EXPERIMENT,
    STATE_CLOSED,
    BreakerEvaluationResult,
    BreakerPolicy,
    BreakerStateRecord,
)


class DropoutBreakerService:
    """Manages per-experiment dropout breaker FSMs and config_hash-bound evaluation cache."""

    def __init__(self, policy: BreakerPolicy | None = None) -> None:
        self.policy = policy or BreakerPolicy()
        self._states: dict[str, BreakerStateRecord] = {}
        self._eval_cache: dict[tuple[str, str, str, str], BreakerEvaluationResult] = {}
        # Evidence retraction registry: an experiment whose supporting evidence was withdrawn can
        # no longer stay in an evidence-backed OPEN state or use it as a rollback justification.
        self._retractions: dict[str, str] = {}
        self._active_config_hash: str = ""
        self.invalidation_count: int = 0
        self.last_invalidated_hash: str | None = None

    @property
    def cache_size(self) -> int:
        """Number of cached guardrail breaker evaluations for the active config_hash."""
        return len(self._eval_cache)

    def invalidate_on_config_change(self, event: InvalidationEvent) -> None:
        """Evict cached breaker evaluation results whenever M6 updates config_hash."""
        self._eval_cache.clear()
        self._active_config_hash = event.new_hash
        self.last_invalidated_hash = event.new_hash
        self.invalidation_count += 1

    def get_state(
        self,
        experiment_id: str,
        layer_id: str = "",
        control_variant: str = "",
    ) -> BreakerStateRecord:
        """Fetch or initialize the circuit-breaker state for an experiment."""
        existing = self._states.get(experiment_id)
        if existing is not None:
            return existing
        return BreakerStateRecord(
            experiment_id=experiment_id,
            layer_id=layer_id,
            control_variant=control_variant,
            state=STATE_CLOSED,
            last_config_hash=self._active_config_hash,
        )

    def list_states(self) -> dict[str, BreakerStateRecord]:
        """Return shallow copy of all tracked breaker FSM states."""
        return dict(sorted(self._states.items()))

    def retract_evidence(
        self,
        experiment_id: str,
        *,
        voucher_id: str | None = None,
        evidence_fingerprint: str | None = None,
        reason: str = "EVIDENCE_RETRACTED",
    ) -> dict[str, object]:
        """Withdraw the evidence backing an experiment's open breaker and re-open the arm.

        After retraction the breaker can no longer cite that evidence to keep the experiment
        rolled back: an OPEN state without surviving evidence is returned to CLOSED and its
        active voucher is cleared, so a caller must re-observe fresh evidence to trip again.
        """
        state = self._states.get(experiment_id)
        marker = evidence_fingerprint or (state.active_voucher.evidence_fingerprint if state and state.active_voucher else "")
        self._retractions[experiment_id] = marker
        self._eval_cache.clear()

        cleared_rollback = False
        if state is not None and state.state != STATE_CLOSED:
            voucher = state.active_voucher
            if voucher is None or (marker and voucher.evidence_fingerprint == marker) or not marker:
                cleared_rollback = True
                self._states[experiment_id] = BreakerStateRecord(
                    experiment_id=state.experiment_id,
                    layer_id=state.layer_id,
                    control_variant=state.control_variant,
                    state=STATE_CLOSED,
                    opened_at_utc=None,
                    cooldown_until_utc=None,
                    half_open_successes=0,
                    active_voucher=None,
                    last_config_hash=state.last_config_hash,
                )
        return {
            "experiment_id": experiment_id,
            "retraction_recorded": True,
            "cleared_rollback": cleared_rollback,
            "reason": reason,
            "voucher_id": voucher_id,
            "evidence_fingerprint": marker,
        }

    def evidence_retracted(self, experiment_id: str, evidence_fingerprint: str) -> bool:
        """Return True when the specific evidence fingerprint has been retracted."""
        marker = self._retractions.get(experiment_id)
        if marker is None:
            return False
        return marker == "" or marker == evidence_fingerprint

    def evaluate_guardrail(
        self,
        report: GuardrailStatReport,
        *,
        config_hash: str,
        use_cache: bool = True,
    ) -> BreakerEvaluationResult:
        """Evaluate a guardrail stat report and advance the experiment's breaker state."""
        if self._active_config_hash and self._active_config_hash != config_hash:
            self._eval_cache.clear()
        self._active_config_hash = config_hash

        current = self.get_state(
            report.experiment_id,
            layer_id=report.layer_id,
            control_variant=report.control_variant,
        )
        evidence_fingerprint = compute_evidence_fingerprint(report)
        cache_key = (
            config_hash,
            report.experiment_id,
            report.eval_time_utc,
            (
                f"{current.state}:{current.half_open_successes}:{report.status_code}:"
                f"{report.max_treatment_dropout_rate}:{evidence_fingerprint[:16]}"
            ),
        )
        if use_cache and cache_key in self._eval_cache:
            cached = self._eval_cache[cache_key]
            return BreakerEvaluationResult(
                experiment_id=cached.experiment_id,
                layer_id=cached.layer_id,
                control_variant=cached.control_variant,
                previous_state=cached.previous_state,
                current_state=cached.current_state,
                tripped=cached.tripped,
                recovered=cached.recovered,
                action=cached.action,
                reason_codes=cached.reason_codes,
                voucher=cached.voucher,
                allowed_traffic_ratio=cached.allowed_traffic_ratio,
                half_open_successes=cached.half_open_successes,
                config_hash=cached.config_hash,
                served_from_cache=True,
                scope=cached.scope,
                scope_instruments=cached.scope_instruments,
            )

        next_state, result = transition_breaker_state(
            current=current,
            report=report,
            policy=self.policy,
            config_hash=config_hash,
        )
        # A retracted evidence fingerprint may not justify a *new* rollback: downgrade an OPEN
        # transition that cites the withdrawn evidence so it cannot keep the experiment cut off.
        if (
            next_state.state != STATE_CLOSED
            and next_state.active_voucher is not None
            and self.evidence_retracted(report.experiment_id, next_state.active_voucher.evidence_fingerprint)
        ):
            next_state = BreakerStateRecord(
                experiment_id=next_state.experiment_id,
                layer_id=next_state.layer_id,
                control_variant=next_state.control_variant,
                state=STATE_CLOSED,
                opened_at_utc=None,
                cooldown_until_utc=None,
                half_open_successes=0,
                active_voucher=None,
                last_config_hash=config_hash,
            )
            result = BreakerEvaluationResult(
                experiment_id=result.experiment_id,
                layer_id=result.layer_id,
                control_variant=result.control_variant,
                previous_state=result.previous_state,
                current_state=STATE_CLOSED,
                tripped=False,
                recovered=False,
                action="EVIDENCE_RETRACTED_HOLD",
                reason_codes=("EVIDENCE_RETRACTED_NO_ROLLBACK",),
                voucher=None,
                allowed_traffic_ratio=1.0,
                half_open_successes=0,
                config_hash=config_hash,
                scope=SCOPE_EXPERIMENT,
                scope_instruments=(),
            )
        self._states[report.experiment_id] = next_state
        if use_cache:
            self._eval_cache[cache_key] = result
        return result
