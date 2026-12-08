"""Finite-state machine transitions and deterministic rollback voucher generation."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

from tutor_match_ab.srm_guardrail_stat.contracts import GuardrailStatReport

from .contracts import (
    STATE_CLOSED,
    STATE_HALF_OPEN,
    STATE_OPEN,
    BreakerEvaluationResult,
    BreakerPolicy,
    BreakerStateRecord,
    RollbackVoucher,
)


def _parse_utc(ts: str) -> datetime:
    text = ts.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Breaker evaluation timestamp must be timezone-aware UTC: {ts}")
    return dt.astimezone(timezone.utc)


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def detect_guardrail_breaches(
    report: GuardrailStatReport,
    policy: BreakerPolicy,
) -> tuple[tuple[str, ...], bool]:
    """Identify threshold breaches and determine whether sample volume is sufficient."""
    breaches: list[str] = []

    if report.status_code == "EMPTY_EXPERIMENT_ALL_ZERO":
        return (), False

    populated_arms = [arm for arm in report.arm_summaries if arm.impressions > 0]
    has_sufficient_samples = (
        bool(populated_arms)
        and all(arm.impressions >= policy.min_arm_impressions for arm in populated_arms)
    )

    if report.srm.srm_critical:
        breaches.append("SRM_CRITICAL_BREACH")

    if has_sufficient_samples:
        if (
            report.max_treatment_dropout_rate is not None
            and report.max_treatment_dropout_rate > policy.max_dropout_rate
        ):
            breaches.append("DROPOUT_RATE_BREACH")
        if (
            report.max_dropout_lift_abs is not None
            and report.max_dropout_lift_abs > policy.max_dropout_lift_abs
        ):
            breaches.append("DROPOUT_LIFT_BREACH")
        if (
            report.max_treatment_complaint_rate is not None
            and report.max_treatment_complaint_rate > policy.max_complaint_rate
        ):
            breaches.append("COMPLAINT_RATE_BREACH")

    return tuple(breaches), has_sufficient_samples


def issue_rollback_voucher(
    *,
    report: GuardrailStatReport,
    reasons: tuple[str, ...],
    eval_dt: datetime,
    policy: BreakerPolicy,
    config_hash: str,
) -> RollbackVoucher:
    """Create a deterministic control-group rollback voucher with cooldown deadline."""
    issued_iso = _fmt_utc(eval_dt)
    cooldown_iso = _fmt_utc(eval_dt + timedelta(seconds=policy.cooldown_seconds))
    fingerprint_src = "|".join(
        [
            report.experiment_id,
            report.layer_id,
            report.control_variant,
            issued_iso,
            ",".join(reasons),
            config_hash[:16],
        ]
    )
    voucher_id = "rbv_" + hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:12]
    return RollbackVoucher(
        voucher_id=voucher_id,
        experiment_id=report.experiment_id,
        layer_id=report.layer_id,
        control_variant=report.control_variant,
        trigger_reasons=reasons,
        issued_at_utc=issued_iso,
        cooldown_until_utc=cooldown_iso,
        config_hash=config_hash,
        max_observed_dropout_rate=report.max_treatment_dropout_rate,
        srm_p_value=report.srm.p_value,
    )


def transition_breaker_state(
    current: BreakerStateRecord,
    report: GuardrailStatReport,
    policy: BreakerPolicy,
    config_hash: str,
) -> tuple[BreakerStateRecord, BreakerEvaluationResult]:
    """Advance the dropout circuit-breaker FSM deterministically given a guardrail stat report."""
    eval_dt = _parse_utc(report.eval_time_utc)
    breaches, sufficient = detect_guardrail_breaches(report, policy)
    prev_state = current.state

    if prev_state == STATE_CLOSED:
        if breaches:
            voucher = issue_rollback_voucher(
                report=report,
                reasons=breaches,
                eval_dt=eval_dt,
                policy=policy,
                config_hash=config_hash,
            )
            next_state = BreakerStateRecord(
                experiment_id=current.experiment_id,
                layer_id=current.layer_id,
                control_variant=current.control_variant,
                state=STATE_OPEN,
                opened_at_utc=voucher.issued_at_utc,
                cooldown_until_utc=voucher.cooldown_until_utc,
                half_open_successes=0,
                active_voucher=voucher,
                last_config_hash=config_hash,
            )
            return next_state, BreakerEvaluationResult(
                experiment_id=current.experiment_id,
                layer_id=current.layer_id,
                control_variant=current.control_variant,
                previous_state=prev_state,
                current_state=STATE_OPEN,
                tripped=True,
                recovered=False,
                action="FORCE_ROLLBACK_TO_CONTROL",
                reason_codes=breaches,
                voucher=voucher,
                allowed_traffic_ratio=0.0,
                half_open_successes=0,
                config_hash=config_hash,
            )

        reasons = ("HEALTHY_CLOSED",) if sufficient else ("INSUFFICIENT_IMPRESSIONS_HOLD",)
        next_state = BreakerStateRecord(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            state=STATE_CLOSED,
            opened_at_utc=None,
            cooldown_until_utc=None,
            half_open_successes=0,
            active_voucher=None,
            last_config_hash=config_hash,
        )
        return next_state, BreakerEvaluationResult(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            previous_state=prev_state,
            current_state=STATE_CLOSED,
            tripped=False,
            recovered=False,
            action="KEEP_EXPERIMENT_ACTIVE",
            reason_codes=reasons,
            voucher=None,
            allowed_traffic_ratio=1.0,
            half_open_successes=0,
            config_hash=config_hash,
        )

    if prev_state == STATE_OPEN:
        cooldown_dt = _parse_utc(current.cooldown_until_utc) if current.cooldown_until_utc else eval_dt
        if eval_dt < cooldown_dt:
            next_state = BreakerStateRecord(
                experiment_id=current.experiment_id,
                layer_id=current.layer_id,
                control_variant=current.control_variant,
                state=STATE_OPEN,
                opened_at_utc=current.opened_at_utc,
                cooldown_until_utc=current.cooldown_until_utc,
                half_open_successes=0,
                active_voucher=current.active_voucher,
                last_config_hash=config_hash,
            )
            return next_state, BreakerEvaluationResult(
                experiment_id=current.experiment_id,
                layer_id=current.layer_id,
                control_variant=current.control_variant,
                previous_state=prev_state,
                current_state=STATE_OPEN,
                tripped=False,
                recovered=False,
                action="HOLD_CONTROL_COOLDOWN",
                reason_codes=("COOLDOWN_ACTIVE_HOLD",),
                voucher=current.active_voucher,
                allowed_traffic_ratio=0.0,
                half_open_successes=0,
                config_hash=config_hash,
            )

        if breaches:
            voucher = issue_rollback_voucher(
                report=report,
                reasons=breaches,
                eval_dt=eval_dt,
                policy=policy,
                config_hash=config_hash,
            )
            next_state = BreakerStateRecord(
                experiment_id=current.experiment_id,
                layer_id=current.layer_id,
                control_variant=current.control_variant,
                state=STATE_OPEN,
                opened_at_utc=voucher.issued_at_utc,
                cooldown_until_utc=voucher.cooldown_until_utc,
                half_open_successes=0,
                active_voucher=voucher,
                last_config_hash=config_hash,
            )
            return next_state, BreakerEvaluationResult(
                experiment_id=current.experiment_id,
                layer_id=current.layer_id,
                control_variant=current.control_variant,
                previous_state=prev_state,
                current_state=STATE_OPEN,
                tripped=True,
                recovered=False,
                action="EXTEND_ROLLBACK_COOLDOWN",
                reason_codes=("OPEN_COOLDOWN_EXTENDED",) + breaches,
                voucher=voucher,
                allowed_traffic_ratio=0.0,
                half_open_successes=0,
                config_hash=config_hash,
            )

        next_state = BreakerStateRecord(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            state=STATE_HALF_OPEN,
            opened_at_utc=current.opened_at_utc,
            cooldown_until_utc=current.cooldown_until_utc,
            half_open_successes=0,
            active_voucher=current.active_voucher,
            last_config_hash=config_hash,
        )
        return next_state, BreakerEvaluationResult(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            previous_state=prev_state,
            current_state=STATE_HALF_OPEN,
            tripped=False,
            recovered=False,
            action="ENTER_HALF_OPEN_PROBE",
            reason_codes=("COOLDOWN_ELAPSED_PROBE_STARTED",),
            voucher=current.active_voucher,
            allowed_traffic_ratio=policy.half_open_probe_ratio,
            half_open_successes=0,
            config_hash=config_hash,
        )

    # STATE_HALF_OPEN
    if breaches:
        voucher = issue_rollback_voucher(
            report=report,
            reasons=("HALF_OPEN_PROBE_FAILED",) + breaches,
            eval_dt=eval_dt,
            policy=policy,
            config_hash=config_hash,
        )
        next_state = BreakerStateRecord(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            state=STATE_OPEN,
            opened_at_utc=voucher.issued_at_utc,
            cooldown_until_utc=voucher.cooldown_until_utc,
            half_open_successes=0,
            active_voucher=voucher,
            last_config_hash=config_hash,
        )
        return next_state, BreakerEvaluationResult(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            previous_state=prev_state,
            current_state=STATE_OPEN,
            tripped=True,
            recovered=False,
            action="FORCE_ROLLBACK_TO_CONTROL",
            reason_codes=("HALF_OPEN_PROBE_FAILED_REOPEN",) + breaches,
            voucher=voucher,
            allowed_traffic_ratio=0.0,
            half_open_successes=0,
            config_hash=config_hash,
        )

    if not sufficient:
        return current, BreakerEvaluationResult(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            previous_state=prev_state,
            current_state=STATE_HALF_OPEN,
            tripped=False,
            recovered=False,
            action="HOLD_HALF_OPEN_PROBE",
            reason_codes=("HALF_OPEN_INSUFFICIENT_IMPRESSIONS",),
            voucher=current.active_voucher,
            allowed_traffic_ratio=policy.half_open_probe_ratio,
            half_open_successes=current.half_open_successes,
            config_hash=config_hash,
        )

    new_successes = current.half_open_successes + 1
    if new_successes >= policy.half_open_success_required:
        next_state = BreakerStateRecord(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            state=STATE_CLOSED,
            opened_at_utc=None,
            cooldown_until_utc=None,
            half_open_successes=0,
            active_voucher=None,
            last_config_hash=config_hash,
        )
        return next_state, BreakerEvaluationResult(
            experiment_id=current.experiment_id,
            layer_id=current.layer_id,
            control_variant=current.control_variant,
            previous_state=prev_state,
            current_state=STATE_CLOSED,
            tripped=False,
            recovered=True,
            action="RECOVER_EXPERIMENT",
            reason_codes=("RECOVERED_TO_CLOSED",),
            voucher=None,
            allowed_traffic_ratio=1.0,
            half_open_successes=new_successes,
            config_hash=config_hash,
        )

    next_state = BreakerStateRecord(
        experiment_id=current.experiment_id,
        layer_id=current.layer_id,
        control_variant=current.control_variant,
        state=STATE_HALF_OPEN,
        opened_at_utc=current.opened_at_utc,
        cooldown_until_utc=current.cooldown_until_utc,
        half_open_successes=new_successes,
        active_voucher=current.active_voucher,
        last_config_hash=config_hash,
    )
    return next_state, BreakerEvaluationResult(
        experiment_id=current.experiment_id,
        layer_id=current.layer_id,
        control_variant=current.control_variant,
        previous_state=prev_state,
        current_state=STATE_HALF_OPEN,
        tripped=False,
        recovered=False,
        action="CONTINUE_HALF_OPEN_PROBE",
        reason_codes=("HALF_OPEN_PROBE_PASSED",),
        voucher=current.active_voucher,
        allowed_traffic_ratio=policy.half_open_probe_ratio,
        half_open_successes=new_successes,
        config_hash=config_hash,
    )
