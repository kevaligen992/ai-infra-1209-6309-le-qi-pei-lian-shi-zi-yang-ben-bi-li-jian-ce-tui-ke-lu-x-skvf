"""Public contracts for SRM chi-square verification and Welford guardrail statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ArmTelemetryInput:
    """Observed exposure, dropout, complaint, and metric series for one experiment arm."""

    variant_id: str
    expected_ratio: float
    impressions: int
    trial_dropouts: int
    parent_complaints: int
    metric_series: tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArmTelemetryInput":
        series = data.get("latency_or_score_series", data.get("metric_series", ()))
        return cls(
            variant_id=str(data["variant_id"]).strip(),
            expected_ratio=float(data["expected_ratio"]),
            impressions=int(data["impressions"]),
            trial_dropouts=int(data["trial_dropouts"]),
            parent_complaints=int(data["parent_complaints"]),
            metric_series=tuple(float(x) for x in series),
        )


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
        }
