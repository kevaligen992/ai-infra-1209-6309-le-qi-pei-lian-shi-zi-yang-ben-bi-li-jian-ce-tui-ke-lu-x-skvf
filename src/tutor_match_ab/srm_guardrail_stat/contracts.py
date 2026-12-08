"""Public contracts for SRM chi-square verification and Welford guardrail statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class ArmTelemetryInput:
    """Observed exposure, dropout, complaint, and metric series for one experiment arm.

    ``instrument_breakdown`` carries the same observation aggregated per instrument (乐种), e.g.
    ``{"piano": {"impressions": 320, "trial_dropouts": 70, ...}, ...}``. It lets the breaker scope a
    rollback to the instruments whose dropout actually degraded instead of cutting the whole arm.
    """

    variant_id: str
    expected_ratio: float
    impressions: int
    trial_dropouts: int
    parent_complaints: int
    metric_series: Sequence[float] = ()
    instrument_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArmTelemetryInput":
        # Preserve the caller's sequence as-is instead of copying it into a tuple: a 100k-point
        # score series is consumed lazily by the single-pass Welford reduction, so no auxiliary
        # O(n) buffer is ever allocated (keeping compute peak memory bounded).
        series = data.get("latency_or_score_series", data.get("metric_series", ()))
        raw_breakdown = data.get("instrument_breakdown", data.get("per_instrument", {}))
        breakdown: dict[str, dict[str, Any]] = {}
        if isinstance(raw_breakdown, dict):
            for raw_inst, raw_stats in raw_breakdown.items():
                if not isinstance(raw_stats, dict):
                    continue
                breakdown[str(raw_inst).strip().lower()] = dict(raw_stats)
        return cls(
            variant_id=str(data["variant_id"]).strip(),
            expected_ratio=float(data["expected_ratio"]),
            impressions=int(data["impressions"]),
            trial_dropouts=int(data["trial_dropouts"]),
            parent_complaints=int(data["parent_complaints"]),
            metric_series=series if isinstance(series, Sequence) else tuple(series),
            instrument_breakdown=breakdown,
        )


@dataclass(frozen=True)
class InstrumentDropoutSummary:
    """Per-instrument dropout attribution used to scope a rollback to the degraded 乐种."""

    instrument: str
    control_impressions: int
    treatment_impressions: int
    control_dropouts: int
    treatment_dropouts: int
    control_dropout_rate: float | None
    treatment_dropout_rate: float | None
    dropout_lift_abs: float | None
    control_complaint_rate: float | None = None
    treatment_complaint_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument,
            "control_impressions": self.control_impressions,
            "treatment_impressions": self.treatment_impressions,
            "control_dropouts": self.control_dropouts,
            "treatment_dropouts": self.treatment_dropouts,
            "control_dropout_rate": self.control_dropout_rate,
            "treatment_dropout_rate": self.treatment_dropout_rate,
            "dropout_lift_abs": self.dropout_lift_abs,
            "control_complaint_rate": self.control_complaint_rate,
            "treatment_complaint_rate": self.treatment_complaint_rate,
        }


@dataclass(frozen=True)
class WelfordSummary:
    """Numerically stable single-pass Welford mean/variance statistics."""

    count: int
    mean: float
    sample_variance: float
    population_variance: float
    sample_std: float
    is_constant: bool
    status_code: str
    # Mean of the observations after subtracting the shared `reference` offset. Kept alongside
    # `mean` so cross-arm z-scores stay exact even when the whole score distribution is
    # translated to extreme magnitudes (where `treat.mean - ctrl.mean` loses precision).
    deviation_mean: float = 0.0
    reference: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "sample_variance": self.sample_variance,
            "population_variance": self.population_variance,
            "sample_std": self.sample_std,
            "is_constant": self.is_constant,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class SrmChiSquareResult:
    """Pearson chi-square Sample Ratio Mismatch statistical test output."""

    total_impressions: int
    degrees_of_freedom: int
    chi2_statistic: float
    p_value: float
    alpha: float
    critical_alpha: float
    srm_detected: bool
    srm_critical: bool
    status_code: str
    expected_counts: dict[str, float]
    observed_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_impressions": self.total_impressions,
            "degrees_of_freedom": self.degrees_of_freedom,
            "chi2_statistic": self.chi2_statistic,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "critical_alpha": self.critical_alpha,
            "srm_detected": self.srm_detected,
            "srm_critical": self.srm_critical,
            "status_code": self.status_code,
            "expected_counts": self.expected_counts,
            "observed_counts": self.observed_counts,
        }


@dataclass(frozen=True)
class ArmGuardrailSummary:
    """Per-arm dropout/complaint rates and Welford variance metrics with zero-impression safety."""

    variant_id: str
    is_control: bool
    impressions: int
    trial_dropouts: int
    parent_complaints: int
    dropout_rate: float | None
    complaint_rate: float | None
    dropout_lift_vs_control: float | None
    arm_status: str
    welford_metrics: WelfordSummary
    z_score_vs_control: float
    zero_variance_protected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "is_control": self.is_control,
            "impressions": self.impressions,
            "trial_dropouts": self.trial_dropouts,
            "parent_complaints": self.parent_complaints,
            "dropout_rate": self.dropout_rate,
            "complaint_rate": self.complaint_rate,
            "dropout_lift_vs_control": self.dropout_lift_vs_control,
            "arm_status": self.arm_status,
            "welford_metrics": self.welford_metrics.to_dict(),
            "z_score_vs_control": self.z_score_vs_control,
            "zero_variance_protected": self.zero_variance_protected,
        }


@dataclass(frozen=True)
class GuardrailStatReport:
    """Aggregated SRM and trial-lesson guardrail statistical evaluation report."""

    experiment_id: str
    layer_id: str
    control_variant: str
    eval_time_utc: str
    status_code: str
    reason_codes: tuple[str, ...]
    empty_arm_ids: tuple[str, ...]
    srm: SrmChiSquareResult
    arm_summaries: tuple[ArmGuardrailSummary, ...]
    max_treatment_dropout_rate: float | None
    max_dropout_lift_abs: float | None
    max_treatment_complaint_rate: float | None
    constant_series_arms: tuple[str, ...] = field(default_factory=tuple)
    # Per-instrument attribution. Empty when telemetry carried no instrument breakdown; the breaker
    # then falls back to a whole-experiment (whole-arm) rollback scope.
    instrument_summaries: tuple[InstrumentDropoutSummary, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "layer_id": self.layer_id,
            "control_variant": self.control_variant,
            "eval_time_utc": self.eval_time_utc,
            "status_code": self.status_code,
            "reason_codes": list(self.reason_codes),
            "empty_arm_ids": list(self.empty_arm_ids),
            "srm": self.srm.to_dict(),
            "arm_summaries": [arm.to_dict() for arm in self.arm_summaries],
            "max_treatment_dropout_rate": self.max_treatment_dropout_rate,
            "max_dropout_lift_abs": self.max_dropout_lift_abs,
            "max_treatment_complaint_rate": self.max_treatment_complaint_rate,
            "constant_series_arms": list(self.constant_series_arms),
            "instrument_summaries": [s.to_dict() for s in self.instrument_summaries],
        }
