"""M5: Tutor completion uplift evaluation, max-shifted LogSumExp/Softmax, calibration, and OOD rejection."""

from .contracts import (
    CalibrationBinSummary,
    CalibrationEnvelope,
    UpliftEvalInput,
    UpliftEvalResult,
)
from .service import UpliftCalEvalService

__all__ = [
    "CalibrationBinSummary",
    "CalibrationEnvelope",
    "UpliftEvalInput",
    "UpliftEvalResult",
    "UpliftCalEvalService",
]
