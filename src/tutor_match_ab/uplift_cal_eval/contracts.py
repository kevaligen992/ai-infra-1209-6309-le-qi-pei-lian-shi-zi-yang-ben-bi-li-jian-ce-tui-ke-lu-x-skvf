"""Public contracts for tutor completion uplift calibration and OOD envelope gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tutor_match_ab.lesson_req_router.contracts import (
    MAX_EXAM_GRADE,
    MIN_EXAM_GRADE,
    SUPPORTED_INSTRUMENTS,
)


@dataclass(frozen=True)
class CalibrationEnvelope:
    """Domain envelope and temperature scaling settings for uplift evaluation."""

    temperature: float = 1.25
    min_samples: int = 30
    prior_strength: float = 20.0
    supported_instruments: tuple[str, ...] = SUPPORTED_INSTRUMENTS
    min_grade: int = MIN_EXAM_GRADE
    max_grade: int = MAX_EXAM_GRADE

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationEnvelope":
        instruments = tuple(
            str(item).strip().lower()
            for item in data.get("supported_instruments", SUPPORTED_INSTRUMENTS)
        )
        return cls(
            temperature=float(data.get("calibration_temperature", data.get("temperature", 1.25))),
            min_samples=int(data.get("min_calibration_samples", data.get("min_samples", 30))),
            prior_strength=float(data.get("prior_strength", 20.0)),
            supported_instruments=instruments or SUPPORTED_INSTRUMENTS,
            min_grade=int(data.get("min_exam_grade", data.get("min_grade", MIN_EXAM_GRADE))),
            max_grade=int(data.get("max_exam_grade", data.get("max_grade", MAX_EXAM_GRADE))),
        )


@dataclass(frozen=True)
class UpliftEvalInput:
    """Input payload describing candidate tutor uplift logits and domain context."""

    request_id: str
    instrument: str
    exam_grade: int
    sample_count: int
    candidate_logits: tuple[float, ...]
    baseline_completion_rate: float = 0.72


@dataclass(frozen=True)
class CalibrationBinSummary:
    """Single reliability bin summary for Expected Calibration Error computation."""

    bin_index: int
    lower_bound: float
    upper_bound: float
    count: int
    avg_confidence: float
    empirical_accuracy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_index": self.bin_index,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "count": self.count,
            "avg_confidence": self.avg_confidence,
            "empirical_accuracy": self.empirical_accuracy,
        }


@dataclass(frozen=True)
class UpliftEvalResult:
    """Calibrated uplift score distribution with explicit OOD abstention status."""

    request_id: str
    instrument: str
    exam_grade: int
    sample_count: int
    decision_status: str
    abstain: bool
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    temperature: float = 1.25
    logsumexp_value: float | None = None
    softmax_probs: tuple[float, ...] = ()
    recommended_candidate_idx: int = 0
    calibrated_confidence: float = 0.0
    uplift_delta_estimate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "instrument": self.instrument,
            "exam_grade": self.exam_grade,
            "sample_count": self.sample_count,
            "decision_status": self.decision_status,
            "abstain": self.abstain,
            "reason_codes": list(self.reason_codes),
            "temperature": self.temperature,
            "logsumexp_value": self.logsumexp_value,
            "softmax_probs": list(self.softmax_probs),
            "recommended_candidate_idx": self.recommended_candidate_idx,
            "calibrated_confidence": self.calibrated_confidence,
            "uplift_delta_estimate": self.uplift_delta_estimate,
        }
