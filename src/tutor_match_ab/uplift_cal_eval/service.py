"""Public service facade for M5 tutor completion uplift calibration and OOD gating."""

from __future__ import annotations

from typing import Sequence

from tutor_match_ab.lesson_req_router.contracts import NormalizedLessonRequest

from .calibrator import (
    compute_expected_calibration_error,
    evaluate_uplift_with_ood_gate,
    stable_logsumexp,
    stable_sigmoid,
    stable_softmax,
)
from .contracts import (
    CalibrationBinSummary,
    CalibrationEnvelope,
    UpliftEvalInput,
    UpliftEvalResult,
)


class UpliftCalEvalService:
    """Evaluates tutor completion uplift distributions with numerical stability and OOD rejection."""

    def __init__(self, envelope: CalibrationEnvelope | None = None) -> None:
        self.envelope = envelope or CalibrationEnvelope()

    def evaluate_request(
        self,
        request: NormalizedLessonRequest,
        *,
        baseline_completion_rate: float = 0.72,
    ) -> UpliftEvalResult:
        """Evaluate uplift logits attached to a normalized music-tutoring request."""
        eval_input = UpliftEvalInput(
            request_id=request.request_id,
            instrument=request.instrument,
            exam_grade=request.exam_grade,
            sample_count=request.sample_count,
            candidate_logits=request.candidate_logits,
            baseline_completion_rate=baseline_completion_rate,
        )
        return evaluate_uplift_with_ood_gate(eval_input, self.envelope)

    def evaluate_candidates(
        self,
        *,
        request_id: str,
        instrument: str,
        exam_grade: int,
        sample_count: int,
        candidate_logits: Sequence[float],
        baseline_completion_rate: float = 0.72,
    ) -> UpliftEvalResult:
        """Evaluate raw candidate tutor uplift logits directly against the calibration envelope."""
        eval_input = UpliftEvalInput(
            request_id=request_id,
            instrument=instrument,
            exam_grade=exam_grade,
            sample_count=sample_count,
            candidate_logits=tuple(float(v) for v in candidate_logits),
            baseline_completion_rate=baseline_completion_rate,
        )
        return evaluate_uplift_with_ood_gate(eval_input, self.envelope)

    def compute_logsumexp(self, logits: Sequence[float], temperature: float | None = None) -> float:
        """Compute max-shifted LogSumExp under configured or explicit temperature."""
        temp = self.envelope.temperature if temperature is None else temperature
        return stable_logsumexp(logits, temperature=temp)

    def compute_softmax(
        self,
        logits: Sequence[float],
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Compute max-shifted temperature-scaled Softmax probabilities."""
        temp = self.envelope.temperature if temperature is None else temperature
        return stable_softmax(logits, temperature=temp)

    @staticmethod
    def compute_sigmoid(logit: float) -> float:
        """Compute overflow-safe logistic sigmoid."""
        return stable_sigmoid(logit)

    @staticmethod
    def compute_ece(
        confidences: Sequence[float],
        outcomes: Sequence[int],
        num_bins: int = 10,
    ) -> tuple[float, tuple[CalibrationBinSummary, ...]]:
        """Compute Expected Calibration Error across reliability bins."""
        return compute_expected_calibration_error(confidences, outcomes, num_bins=num_bins)
