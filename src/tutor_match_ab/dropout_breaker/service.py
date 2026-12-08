"""Public service facade for M4 trial-lesson dropout circuit breaker and cache invalidation."""

from __future__ import annotations

from tutor_match_ab.exp_state_registry.contracts import InvalidationEvent
from tutor_match_ab.srm_guardrail_stat.contracts import GuardrailStatReport

from .breaker_fsm import transition_breaker_state
from .contracts import (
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
        cache_key = (
            config_hash,
            report.experiment_id,
            report.eval_time_utc,
            f"{current.state}:{current.half_open_successes}:{report.status_code}:{report.max_treatment_dropout_rate}",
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
            )

        next_state, result = transition_breaker_state(
            current=current,
            report=report,
            policy=self.policy,
            config_hash=config_hash,
        )
        self._states[report.experiment_id] = next_state
        if use_cache:
            self._eval_cache[cache_key] = result
        return result
