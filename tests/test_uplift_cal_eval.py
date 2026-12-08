"""Unit tests for M5 uplift_cal_eval: max-shifted LogSumExp/Softmax, temperature scaling, OOD rejection."""

from __future__ import annotations

import math
import unittest

from tutor_match_ab.uplift_cal_eval import CalibrationEnvelope, UpliftCalEvalService


class TestUpliftCalEval(unittest.TestCase):
    def setUp(self) -> None:
        self.service = UpliftCalEvalService(
            envelope=CalibrationEnvelope(
                temperature=1.25,
                min_samples=30,
                prior_strength=20.0,
                supported_instruments=("piano", "violin", "guzheng", "drums"),
                min_grade=1,
                max_grade=8,
            )
        )

    def test_extreme_positive_500_logits_stay_finite_without_overflow(self) -> None:
        logits = (500.0, 499.0, 498.0)
        lse = self.service.compute_logsumexp(logits, temperature=1.0)
        probs = self.service.compute_softmax(logits, temperature=1.0)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(1.0 + math.exp(-1.0) + math.exp(-2.0)), places=10)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertGreater(probs[0], probs[1])
        self.assertGreater(probs[1], probs[2])

    def test_extreme_negative_500_logits_stay_finite_without_underflow(self) -> None:
        logits = (-500.0, -499.0, -501.0)
        lse = self.service.compute_logsumexp(logits, temperature=1.0)
        probs = self.service.compute_softmax(logits, temperature=1.0)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertEqual(probs.index(max(probs)), 1)

        res = self.service.evaluate_candidates(
            request_id="req_neg500",
            instrument="guzheng",
            exam_grade=4,
            sample_count=120,
            candidate_logits=logits,
        )
        self.assertEqual(res.decision_status, "CALIBRATED_OK")
        self.assertFalse(res.abstain)
        self.assertEqual(res.recommended_candidate_idx, 1)

    def test_temperature_scaling_softens_distribution_and_preserves_ranking(self) -> None:
        logits = (1.0, 3.0, 0.5)
        sharp = self.service.compute_softmax(logits, temperature=0.5)
        smooth = self.service.compute_softmax(logits, temperature=2.5)
        self.assertGreater(max(sharp), max(smooth))
        self.assertEqual(sharp.index(max(sharp)), smooth.index(max(smooth)))
        self.assertAlmostEqual(sum(smooth), 1.0, places=12)

    def test_ood_unsupported_instrument_triggers_rejection_and_control_fallback(self) -> None:
        res = self.service.evaluate_candidates(
            request_id="req_ood_inst",
            instrument="bagpipes",
            exam_grade=5,
            sample_count=200,
            candidate_logits=(1.0, 2.5, 0.8),
        )
        self.assertEqual(res.decision_status, "OOD_REJECTED")
        self.assertTrue(res.abstain)
        self.assertIn("OOD_UNSUPPORTED_INSTRUMENT", res.reason_codes)
        self.assertEqual(res.recommended_candidate_idx, 0)
        self.assertEqual(res.calibrated_confidence, 0.0)

    def test_ood_low_sample_size_and_out_of_range_grade_are_rejected(self) -> None:
        low_n = self.service.evaluate_candidates(
            request_id="req_low_n",
            instrument="piano",
            exam_grade=6,
            sample_count=12,
            candidate_logits=(0.5, 1.9),
        )
        self.assertEqual(low_n.decision_status, "OOD_REJECTED")
        self.assertIn("OOD_LOW_SAMPLE_SIZE", low_n.reason_codes)

        bad_grade = self.service.evaluate_candidates(
            request_id="req_bad_grade",
            instrument="violin",
            exam_grade=10,
            sample_count=100,
            candidate_logits=(0.5, 1.9),
        )
        self.assertEqual(bad_grade.decision_status, "OOD_REJECTED")
        self.assertIn("OOD_GRADE_OUT_OF_RANGE", bad_grade.reason_codes)

    def test_non_finite_logits_are_rejected_without_crash(self) -> None:
        res = self.service.evaluate_candidates(
            request_id="req_nan",
            instrument="drums",
            exam_grade=3,
            sample_count=80,
            candidate_logits=(1.0, float("nan"), 0.5),
        )
        self.assertEqual(res.decision_status, "OOD_REJECTED")
        self.assertIn("OOD_NON_FINITE_LOGIT", res.reason_codes)
        self.assertIsNone(res.logsumexp_value)

    def test_expected_calibration_error_and_extreme_sigmoid_stability(self) -> None:
        self.assertAlmostEqual(self.service.compute_sigmoid(500.0), 1.0, places=12)
        self.assertAlmostEqual(self.service.compute_sigmoid(-500.0), 0.0, places=12)

        ece_perfect, bins = self.service.compute_ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], num_bins=5)
        self.assertEqual(len(bins), 5)
        self.assertAlmostEqual(ece_perfect, 0.1, places=4)


if __name__ == "__main__":
    unittest.main()
