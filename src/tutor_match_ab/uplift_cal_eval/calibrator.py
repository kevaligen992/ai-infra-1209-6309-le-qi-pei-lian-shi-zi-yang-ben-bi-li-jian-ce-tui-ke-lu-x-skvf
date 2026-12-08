"""Numerically stable max-shifted LogSumExp/Softmax, temperature calibration, and OOD gating."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    CalibrationBinSummary,
    CalibrationEnvelope,
    UpliftEvalInput,
    UpliftEvalResult,
)


def stable_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute max-shifted log(sum(exp(z / T))) safely for extreme logits such as ±500."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"Temperature must be positive and finite, got {temperature}")
    if not logits:
        raise ValueError("logits sequence must not be empty")

    scaled = [float(z) / temperature for z in logits]
    if any(not math.isfinite(v) for v in scaled):
        raise ValueError("All logits must be finite floats")

    max_val = max(scaled)
    exp_sum = sum(math.exp(v - max_val) for v in scaled)
    return max_val + math.log(exp_sum)


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute temperature-scaled Softmax probabilities via max-shifted LogSumExp."""
    lse = stable_logsumexp(logits, temperature=temperature)
    probs = [math.exp((float(z) / temperature) - lse) for z in logits]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(probs)
        return tuple(uniform for _ in probs)
    return tuple(p / total for p in probs)


def stable_sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid avoiding exp overflow on extreme values."""
    x = float(logit)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite logit for sigmoid: {logit}")
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def compute_expected_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[int],
    num_bins: int = 10,
) -> tuple[float, tuple[CalibrationBinSummary, ...]]:
    """Compute Expected Calibration Error (ECE) across equally spaced probability bins."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length")
    if not confidences or num_bins <= 0:
        return 0.0, ()

    n = len(confidences)
    bins_conf: list[list[float]] = [[] for _ in range(num_bins)]
    bins_out: list[list[int]] = [[] for _ in range(num_bins)]

    for prob, label in zip(confidences, outcomes):
        clamped = min(1.0, max(0.0, float(prob)))
        idx = min(num_bins - 1, int(clamped * num_bins))
        bins_conf[idx].append(clamped)
        bins_out[idx].append(1 if int(label) > 0 else 0)

    ece = 0.0
    summaries: list[CalibrationBinSummary] = []
    for idx in range(num_bins):
        lo = idx / num_bins
        hi = (idx + 1) / num_bins
        count = len(bins_conf[idx])
        if count == 0:
            summaries.append(
                CalibrationBinSummary(
                    bin_index=idx,
                    lower_bound=round(lo, 4),
                    upper_bound=round(hi, 4),
                    count=0,
                    avg_confidence=0.0,
                    empirical_accuracy=0.0,
                )
            )
            continue
        avg_conf = sum(bins_conf[idx]) / count
        acc = sum(bins_out[idx]) / count
        ece += (count / n) * abs(acc - avg_conf)
        summaries.append(
            CalibrationBinSummary(
                bin_index=idx,
                lower_bound=round(lo, 4),
                upper_bound=round(hi, 4),
                count=count,
                avg_confidence=round(avg_conf, 6),
                empirical_accuracy=round(acc, 6),
            )
        )
    return round(ece, 6), tuple(summaries)


def evaluate_uplift_with_ood_gate(
    eval_input: UpliftEvalInput,
    envelope: CalibrationEnvelope,
) -> UpliftEvalResult:
    """Score tutor uplift candidates with temperature calibration and strict OOD abstention."""
    reasons: list[str] = []
    inst = eval_input.instrument.strip().lower()

    if inst not in envelope.supported_instruments:
        reasons.append("OOD_UNSUPPORTED_INSTRUMENT")
    if not (envelope.min_grade <= eval_input.exam_grade <= envelope.max_grade):
        reasons.append("OOD_GRADE_OUT_OF_RANGE")
    if eval_input.sample_count < envelope.min_samples:
        reasons.append("OOD_LOW_SAMPLE_SIZE")
    if not eval_input.candidate_logits:
        reasons.append("OOD_EMPTY_CANDIDATE_LOGITS")

    has_finite_logits = bool(eval_input.candidate_logits) and all(
        math.isfinite(float(v)) for v in eval_input.candidate_logits
    )
    if eval_input.candidate_logits and not has_finite_logits:
        reasons.append("OOD_NON_FINITE_LOGIT")

    lse_val: float | None = None
    probs: tuple[float, ...] = ()
    if has_finite_logits:
        lse_val = stable_logsumexp(eval_input.candidate_logits, temperature=envelope.temperature)
        probs = stable_softmax(eval_input.candidate_logits, temperature=envelope.temperature)

    if reasons:
        return UpliftEvalResult(
            request_id=eval_input.request_id,
            instrument=inst,
            exam_grade=eval_input.exam_grade,
            sample_count=eval_input.sample_count,
            decision_status="OOD_REJECTED",
            abstain=True,
            reason_codes=tuple(reasons),
            temperature=envelope.temperature,
            logsumexp_value=None if lse_val is None else round(lse_val, 6),
            softmax_probs=tuple(round(p, 8) for p in probs),
            recommended_candidate_idx=0,
            calibrated_confidence=0.0,
            uplift_delta_estimate=0.0,
        )

    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    top_prob = probs[best_idx]
    uniform_prob = 1.0 / len(probs)
    shrinkage = eval_input.sample_count / (eval_input.sample_count + max(1.0, envelope.prior_strength))
    calibrated_conf = uniform_prob + shrinkage * (top_prob - uniform_prob)

    # Estimate relative completion-rate uplift over control arm index 0 using logit margin.
    control_logit = float(eval_input.candidate_logits[0])
    best_logit = float(eval_input.candidate_logits[best_idx])
    margin = (best_logit - control_logit) / envelope.temperature
    uplift_prob = stable_sigmoid(margin) - 0.5
    estimated_delta = shrinkage * uplift_prob * (1.0 - eval_input.baseline_completion_rate)

    return UpliftEvalResult(
        request_id=eval_input.request_id,
        instrument=inst,
        exam_grade=eval_input.exam_grade,
        sample_count=eval_input.sample_count,
        decision_status="CALIBRATED_OK",
        abstain=False,
        reason_codes=("IN_ENVELOPE_CALIBRATED",),
        temperature=envelope.temperature,
        logsumexp_value=round(lse_val if lse_val is not None else 0.0, 6),
        softmax_probs=tuple(round(p, 8) for p in probs),
        recommended_candidate_idx=best_idx,
        calibrated_confidence=round(calibrated_conf, 6),
        uplift_delta_estimate=round(estimated_delta, 6),
    )
