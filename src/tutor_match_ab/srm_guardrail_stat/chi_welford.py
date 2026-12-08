"""Numerically stable Welford online variance and pure-stdlib Pearson chi-square SRM math."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    ArmGuardrailSummary,
    ArmTelemetryInput,
    GuardrailStatReport,
    InstrumentDropoutSummary,
    SrmChiSquareResult,
    WelfordSummary,
)


def welford_online_reduce(
    values: Sequence[float],
    *,
    reference: float | None = None,
) -> WelfordSummary:
    """Compute mean and variance in a single pass via a shift-invariant Welford recurrence.

    Observations are re-based onto ``x - reference`` before entering the recurrence. When the
    reference is close to the observations (same order of magnitude), the subtraction is exact
    by the Sterbenz lemma, so no catastrophic cancellation occurs even when the whole score
    distribution is translated to extreme magnitudes (e.g. shifted by ``1e5``..``1e12``). If no
    reference is supplied the first finite value is used. Passing one shared reference across
    treatment/control arms additionally keeps their difference exact for cross-arm z-scores.

    Memory stays O(1) regardless of series length: the input is never copied, sorted, or
    materialized into an auxiliary list.
    """
    count = 0
    offset = reference
    mean = 0.0  # Running mean of the shifted deviations (x - offset).
    m2 = 0.0
    first_val: float | None = None
    all_equal_offset: float | None = None

    for raw in values:
        x = float(raw)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite observation in guardrail series: {raw}")
        if first_val is None:
            first_val = x
            if offset is None:
                offset = x
            all_equal_offset = offset
        elif x != all_equal_offset:
            all_equal_offset = None
        count += 1
        shifted = x - offset
        delta = shifted - mean
        mean += delta / count
        m2 += delta * (shifted - mean)

    base_offset = 0.0 if offset is None else float(offset)

    if count == 0:
        return WelfordSummary(
            count=0,
            mean=0.0,
            sample_variance=0.0,
            population_variance=0.0,
            sample_std=0.0,
            is_constant=False,
            status_code="EMPTY_SERIES",
            deviation_mean=0.0,
            reference=base_offset,
        )
    if count == 1:
        return WelfordSummary(
            count=1,
            mean=first_val if first_val is not None else base_offset,
            sample_variance=0.0,
            population_variance=0.0,
            sample_std=0.0,
            is_constant=True,
            status_code="SINGLE_POINT_ZERO_VARIANCE",
            deviation_mean=first_val - base_offset if first_val is not None else 0.0,
            reference=base_offset,
        )

    if all_equal_offset is not None:
        return WelfordSummary(
            count=count,
            mean=first_val if first_val is not None else base_offset,
            sample_variance=0.0,
            population_variance=0.0,
            sample_std=0.0,
            is_constant=True,
            status_code="CONSTANT_SERIES_ZERO_VARIANCE",
            deviation_mean=0.0,
            reference=base_offset,
        )

    sample_var = max(0.0, m2 / (count - 1))
    pop_var = max(0.0, m2 / count)
    sample_std = math.sqrt(sample_var)
    is_const = sample_var == 0.0
    status = "CONSTANT_SERIES_ZERO_VARIANCE" if is_const else "OK"
    # Reconstruct the reported mean by re-applying the translation removed from each observation.
    return WelfordSummary(
        count=count,
        mean=base_offset + mean,
        sample_variance=sample_var,
        population_variance=pop_var,
        sample_std=sample_std,
        is_constant=is_const,
        status_code=status,
        deviation_mean=mean,
        reference=base_offset,
    )


def safe_welch_z_score(treat_stats: WelfordSummary, ctrl_stats: WelfordSummary) -> tuple[float, bool]:
    """Compute standardized difference between treatment and control without 0/0 division crashes."""
    if treat_stats.count == 0 or ctrl_stats.count == 0:
        return 0.0, True
    se_sq = (treat_stats.sample_variance / treat_stats.count) + (
        ctrl_stats.sample_variance / ctrl_stats.count
    )
    # When both arms share a reference offset the difference of their shifted deviation means is
    # exact; otherwise fall back to subtracting the reconstructed (translated) means.
    if treat_stats.reference == ctrl_stats.reference:
        diff = treat_stats.deviation_mean - ctrl_stats.deviation_mean
    else:
        diff = treat_stats.mean - ctrl_stats.mean
    if se_sq <= 0.0:
        if abs(diff) <= 1e-15:
            return 0.0, True
        return (100.0 if diff > 0.0 else -100.0), True
    return diff / math.sqrt(se_sq), False


def _regularized_gamma_p_series(a: float, x: float) -> float:
    """Compute lower regularized incomplete gamma P(a, x) via series expansion for x < a + 1."""
    if x <= 0.0:
        return 0.0
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(300):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    log_prefactor = -x + a * math.log(x) - math.lgamma(a)
    return min(1.0, max(0.0, total * math.exp(log_prefactor)))


def _regularized_gamma_q_cf(a: float, x: float) -> float:
    """Compute upper regularized incomplete gamma Q(a, x) via modified Lentz continued fraction."""
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    log_prefactor = -x + a * math.log(x) - math.lgamma(a)
    return min(1.0, max(0.0, math.exp(log_prefactor) * h))


def chi_square_upper_tail_p(chi2_stat: float, df: int) -> float:
    """Compute exact upper-tail p-value P(Chi2_df >= chi2_stat) using Python stdlib math."""
    if df <= 0:
        return 1.0
    if chi2_stat <= 0.0:
        return 1.0
    if not math.isfinite(chi2_stat):
        return 0.0
    if df == 1:
        return math.erfc(math.sqrt(chi2_stat / 2.0))
    if df == 2:
        return math.exp(-chi2_stat / 2.0)

    a = 0.5 * df
    x = 0.5 * chi2_stat
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _regularized_gamma_p_series(a, x)))
    return max(0.0, min(1.0, _regularized_gamma_q_cf(a, x)))


def compute_srm_chi_square(
    arms: Sequence[ArmTelemetryInput],
    *,
    alpha: float = 0.001,
    critical_alpha: float = 0.0001,
) -> SrmChiSquareResult:
    """Run Pearson chi-square SRM test with explicit handling of empty experiments and bad ratios."""
    if len(arms) < 2:
        return SrmChiSquareResult(
            total_impressions=sum(max(0, a.impressions) for a in arms),
            degrees_of_freedom=0,
            chi2_statistic=0.0,
            p_value=1.0,
            alpha=alpha,
            critical_alpha=critical_alpha,
            srm_detected=False,
            srm_critical=False,
            status_code="INSUFFICIENT_ARMS_FOR_SRM",
            expected_counts={a.variant_id: 0.0 for a in arms},
            observed_counts={a.variant_id: a.impressions for a in arms},
        )

    ratio_sum = sum(a.expected_ratio for a in arms)
    if any(a.expected_ratio <= 0.0 for a in arms) or abs(ratio_sum - 1.0) > 1e-6:
        return SrmChiSquareResult(
            total_impressions=sum(max(0, a.impressions) for a in arms),
            degrees_of_freedom=len(arms) - 1,
            chi2_statistic=0.0,
            p_value=1.0,
            alpha=alpha,
            critical_alpha=critical_alpha,
            srm_detected=False,
            srm_critical=False,
            status_code="INVALID_EXPECTED_RATIO",
            expected_counts={a.variant_id: 0.0 for a in arms},
            observed_counts={a.variant_id: a.impressions for a in arms},
        )

    if any(a.impressions < 0 for a in arms):
        raise ValueError("Arm impressions cannot be negative")

    total = sum(a.impressions for a in arms)
    observed = {a.variant_id: a.impressions for a in arms}
    if total == 0:
        return SrmChiSquareResult(
            total_impressions=0,
            degrees_of_freedom=len(arms) - 1,
            chi2_statistic=0.0,
            p_value=1.0,
            alpha=alpha,
            critical_alpha=critical_alpha,
            srm_detected=False,
            srm_critical=False,
            status_code="EMPTY_EXPERIMENT_ALL_ZERO",
            expected_counts={a.variant_id: 0.0 for a in arms},
            observed_counts=observed,
        )

    expected = {a.variant_id: total * a.expected_ratio for a in arms}
    chi2 = sum(((a.impressions - expected[a.variant_id]) ** 2) / expected[a.variant_id] for a in arms)
    df = len(arms) - 1
    p_val = chi_square_upper_tail_p(chi2, df)
    srm_detected = p_val < alpha
    srm_critical = p_val < critical_alpha
    status = "SRM_MISMATCH_DETECTED" if srm_detected else "OK"

    return SrmChiSquareResult(
        total_impressions=total,
        degrees_of_freedom=df,
        chi2_statistic=chi2,
        p_value=p_val,
        alpha=alpha,
        critical_alpha=critical_alpha,
        srm_detected=srm_detected,
        srm_critical=srm_critical,
        status_code=status,
        expected_counts=expected,
        observed_counts=observed,
    )


def _select_shared_reference(
    arms: Sequence[ArmTelemetryInput],
    control_variant: str,
) -> float:
    """Pick one finite observation (preferring the control arm) as a common shift reference."""
    control_arm = next((arm for arm in arms if arm.variant_id == control_variant), None)
    candidates = [arm for arm in (control_arm, *arms) if arm is not None]
    for arm in candidates:
        for value in arm.metric_series:
            observed = float(value)
            if math.isfinite(observed):
                return observed
            break
    return 0.0


def build_guardrail_stat_report(
    *,
    experiment_id: str,
    layer_id: str,
    control_variant: str,
    eval_time_utc: str,
    arms: Sequence[ArmTelemetryInput],
    srm_alpha: float = 0.001,
    srm_critical_alpha: float = 0.0001,
) -> GuardrailStatReport:
    """Combine SRM chi-square test, Welford series reduction, and safe rate calculations."""
    srm = compute_srm_chi_square(arms, alpha=srm_alpha, critical_alpha=srm_critical_alpha)

    # Select one shared reference so both arms' deviations and their difference stay exact when
    # the entire score distribution is translated to extreme magnitudes.
    shared_ref = _select_shared_reference(arms, control_variant)
    welford_by_arm = {
        arm.variant_id: welford_online_reduce(arm.metric_series, reference=shared_ref) for arm in arms
    }
    control_arm = next((a for a in arms if a.variant_id == control_variant), None)
    ctrl_dropout_rate: float | None = None
    if control_arm is not None and control_arm.impressions > 0:
        ctrl_dropout_rate = control_arm.trial_dropouts / control_arm.impressions
    ctrl_welford = (
        welford_by_arm[control_arm.variant_id]
        if control_arm is not None
        else welford_online_reduce(())
    )

    arm_summaries: list[ArmGuardrailSummary] = []
    empty_arms: list[str] = []
    constant_arms: list[str] = []
    reason_codes: list[str] = []

    if srm.status_code != "OK":
        reason_codes.append(srm.status_code)

    max_treat_dropout: float | None = None
    max_lift_abs: float | None = None
    max_treat_complaint: float | None = None

    for arm in arms:
        is_ctrl = arm.variant_id == control_variant
        w_stats = welford_by_arm[arm.variant_id]
        if w_stats.is_constant and w_stats.count >= 2:
            constant_arms.append(arm.variant_id)

        if arm.impressions == 0:
            empty_arms.append(arm.variant_id)
            arm_summaries.append(
                ArmGuardrailSummary(
                    variant_id=arm.variant_id,
                    is_control=is_ctrl,
                    impressions=0,
                    trial_dropouts=arm.trial_dropouts,
                    parent_complaints=arm.parent_complaints,
                    dropout_rate=None,
                    complaint_rate=None,
                    dropout_lift_vs_control=None,
                    arm_status="EMPTY_ARM_ZERO_IMPRESSIONS",
                    welford_metrics=w_stats,
                    z_score_vs_control=0.0,
                    zero_variance_protected=True,
                )
            )
            continue

        dropout_rate = arm.trial_dropouts / arm.impressions
        complaint_rate = arm.parent_complaints / arm.impressions
        lift = None if (is_ctrl or ctrl_dropout_rate is None) else (dropout_rate - ctrl_dropout_rate)
        z_score, zero_var_prot = (0.0, False) if is_ctrl else safe_welch_z_score(w_stats, ctrl_welford)

        if not is_ctrl:
            max_treat_dropout = (
                dropout_rate if max_treat_dropout is None else max(max_treat_dropout, dropout_rate)
            )
            max_treat_complaint = (
                complaint_rate
                if max_treat_complaint is None
                else max(max_treat_complaint, complaint_rate)
            )
            if lift is not None:
                max_lift_abs = lift if max_lift_abs is None else max(max_lift_abs, lift)

        arm_status = "CONSTANT_SERIES_ZERO_VARIANCE" if (w_stats.is_constant and w_stats.count >= 2) else "OK"
        arm_summaries.append(
            ArmGuardrailSummary(
                variant_id=arm.variant_id,
                is_control=is_ctrl,
                impressions=arm.impressions,
                trial_dropouts=arm.trial_dropouts,
                parent_complaints=arm.parent_complaints,
                dropout_rate=round(dropout_rate, 6),
                complaint_rate=round(complaint_rate, 6),
                dropout_lift_vs_control=None if lift is None else round(lift, 6),
                arm_status=arm_status,
                welford_metrics=w_stats,
                z_score_vs_control=round(z_score, 6),
                zero_variance_protected=zero_var_prot,
            )
        )

    if empty_arms and srm.status_code != "EMPTY_EXPERIMENT_ALL_ZERO":
        reason_codes.append("EMPTY_ARM_ZERO_IMPRESSIONS")
    if constant_arms:
        reason_codes.append("CONSTANT_SERIES_ZERO_VARIANCE")

    if srm.status_code == "EMPTY_EXPERIMENT_ALL_ZERO":
        overall_status = "EMPTY_EXPERIMENT_ALL_ZERO"
    elif srm.status_code == "INVALID_EXPECTED_RATIO":
        overall_status = "INVALID_EXPECTED_RATIO"
    elif empty_arms:
        overall_status = "EMPTY_ARM_ZERO_IMPRESSIONS"
    elif srm.srm_detected:
        overall_status = "SRM_MISMATCH_DETECTED"
    elif constant_arms:
        overall_status = "CONSTANT_SERIES_ZERO_VARIANCE"
    else:
        overall_status = "OK"

    instrument_summaries = _compute_instrument_attribution(
        arms=arms,
        control_variant=control_variant,
    )

    return GuardrailStatReport(
        experiment_id=experiment_id,
        layer_id=layer_id,
        control_variant=control_variant,
        eval_time_utc=eval_time_utc,
        status_code=overall_status,
        reason_codes=tuple(dict.fromkeys(reason_codes)),
        empty_arm_ids=tuple(empty_arms),
        srm=srm,
        arm_summaries=tuple(arm_summaries),
        max_treatment_dropout_rate=None if max_treat_dropout is None else round(max_treat_dropout, 6),
        max_dropout_lift_abs=None if max_lift_abs is None else round(max_lift_abs, 6),
        max_treatment_complaint_rate=None if max_treat_complaint is None else round(max_treat_complaint, 6),
        constant_series_arms=tuple(constant_arms),
        instrument_summaries=instrument_summaries,
    )


def _compute_instrument_attribution(
    *,
    arms: Sequence[ArmTelemetryInput],
    control_variant: str,
) -> tuple[InstrumentDropoutSummary, ...]:
    """Aggregate per-instrument treatment-vs-control dropout telemetry for rollback scoping.

    The control arm's breakdown is the reference baseline per 乐种. For each instrument, the
    treatment-side impressions/dropouts are pooled across all non-control arms so a single
    degraded instrument can be isolated while healthy instruments keep their traffic.
    """
    control_arm = next((a for a in arms if a.variant_id == control_variant), None)
    if control_arm is None or not control_arm.instrument_breakdown:
        return ()

    treatment_impressions: dict[str, int] = {}
    treatment_dropouts: dict[str, int] = {}
    treatment_complaints: dict[str, int] = {}
    for arm in arms:
        if arm.variant_id == control_variant:
            continue
        for inst, stats in arm.instrument_breakdown.items():
            treatment_impressions[inst] = treatment_impressions.get(inst, 0) + int(stats.get("impressions", 0))
            treatment_dropouts[inst] = treatment_dropouts.get(inst, 0) + int(stats.get("trial_dropouts", 0))
            treatment_complaints[inst] = treatment_complaints.get(inst, 0) + int(
                stats.get("parent_complaints", 0)
            )

    summaries: list[InstrumentDropoutSummary] = []
    for inst in sorted(set(control_arm.instrument_breakdown) | set(treatment_impressions)):
        ctrl_stats = control_arm.instrument_breakdown.get(inst, {})
        ctrl_imp = int(ctrl_stats.get("impressions", 0))
        ctrl_drop = int(ctrl_stats.get("trial_dropouts", 0))
        ctrl_comp = int(ctrl_stats.get("parent_complaints", 0))
        treat_imp = treatment_impressions.get(inst, 0)
        treat_drop = treatment_dropouts.get(inst, 0)
        treat_comp = treatment_complaints.get(inst, 0)
        ctrl_rate = (ctrl_drop / ctrl_imp) if ctrl_imp > 0 else None
        treat_rate = (treat_drop / treat_imp) if treat_imp > 0 else None
        lift = (treat_rate - ctrl_rate) if (treat_rate is not None and ctrl_rate is not None) else None
        summaries.append(
            InstrumentDropoutSummary(
                instrument=inst,
                control_impressions=ctrl_imp,
                treatment_impressions=treat_imp,
                control_dropouts=ctrl_drop,
                treatment_dropouts=treat_drop,
                control_dropout_rate=None if ctrl_rate is None else round(ctrl_rate, 6),
                treatment_dropout_rate=None if treat_rate is None else round(treat_rate, 6),
                dropout_lift_abs=None if lift is None else round(lift, 6),
                control_complaint_rate=round(ctrl_comp / ctrl_imp, 6) if ctrl_imp > 0 else None,
                treatment_complaint_rate=round(treat_comp / treat_imp, 6) if treat_imp > 0 else None,
            )
        )
    return tuple(summaries)
