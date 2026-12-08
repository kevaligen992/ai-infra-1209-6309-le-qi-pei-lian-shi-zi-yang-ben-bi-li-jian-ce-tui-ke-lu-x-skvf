"""M3: Pearson chi-square SRM testing, Welford single-pass online variance, and empty-arm protection."""

from .contracts import (
    ArmGuardrailSummary,
    ArmTelemetryInput,
    GuardrailStatReport,
    SrmChiSquareResult,
    WelfordSummary,
)
from .service import SrmGuardrailStatService

__all__ = [
    "ArmGuardrailSummary",
    "ArmTelemetryInput",
    "GuardrailStatReport",
    "SrmChiSquareResult",
    "WelfordSummary",
    "SrmGuardrailStatService",
]
