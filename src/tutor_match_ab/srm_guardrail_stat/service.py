"""Public service facade for M3 SRM statistical verification and Welford variance analysis."""

from __future__ import annotations

from typing import Any, Sequence

from .chi_welford import (
    build_guardrail_stat_report,
    chi_square_upper_tail_p,
    compute_srm_chi_square,
    welford_online_reduce,
)
from .contracts import (
    ArmTelemetryInput,
    GuardrailStatReport,
    SrmChiSquareResult,
    WelfordSummary,
)


class SrmGuardrailStatService:
    """Evaluates SRM chi-square health and trial-lesson guardrail metrics safely."""

    def __init__(self, srm_alpha: float = 0.001, srm_critical_alpha: float = 0.0001) -> None:
        self.srm_alpha = srm_alpha
        self.srm_critical_alpha = srm_critical_alpha

    def evaluate_snapshot(self, payload: dict[str, Any]) -> GuardrailStatReport:
        """Evaluate a dictionary telemetry snapshot containing experiment arms and observations."""
        raw_arms = payload.get("arms", [])
        arms = [
            arm if isinstance(arm, ArmTelemetryInput) else ArmTelemetryInput.from_dict(arm)
            for arm in raw_arms
        ]
        return build_guardrail_stat_report(
            experiment_id=str(payload["experiment_id"]).strip(),
            layer_id=str(payload["layer_id"]).strip(),
            control_variant=str(payload["control_variant"]).strip(),
            eval_time_utc=str(payload.get("eval_time_utc", "")).strip(),
            arms=arms,
            srm_alpha=float(payload.get("srm_alpha", self.srm_alpha)),
            srm_critical_alpha=float(payload.get("srm_critical_alpha", self.srm_critical_alpha)),
        )

    def evaluate_arms(
        self,
        *,
        experiment_id: str,
        layer_id: str,
        control_variant: str,
        eval_time_utc: str,
        arms: Sequence[ArmTelemetryInput],
    ) -> GuardrailStatReport:
        """Evaluate typed arm telemetry inputs directly."""
        return build_guardrail_stat_report(
            experiment_id=experiment_id,
            layer_id=layer_id,
            control_variant=control_variant,
            eval_time_utc=eval_time_utc,
            arms=arms,
            srm_alpha=self.srm_alpha,
            srm_critical_alpha=self.srm_critical_alpha,
        )

    def run_welford(self, values: Sequence[float]) -> WelfordSummary:
        """Run single-pass Welford online mean/variance calculation on a metric series."""
        return welford_online_reduce(values)

    def run_srm_test(self, arms: Sequence[ArmTelemetryInput]) -> SrmChiSquareResult:
        """Run Pearson chi-square SRM test directly on arm telemetry."""
        return compute_srm_chi_square(
            arms,
            alpha=self.srm_alpha,
            critical_alpha=self.srm_critical_alpha,
        )

    @staticmethod
    def chi_square_p_value(chi2_stat: float, df: int) -> float:
        """Return exact upper-tail p-value for a chi-square statistic and degrees of freedom."""
        return chi_square_upper_tail_p(chi2_stat, df)
