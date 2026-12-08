"""Unit tests for M3 srm_guardrail_stat: chi-square SRM, Welford stability, and empty-arm safety."""

from __future__ import annotations

import math
import unittest

from tutor_match_ab.srm_guardrail_stat import (
    ArmTelemetryInput,
    SrmGuardrailStatService,
)


class TestSrmGuardrailStat(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SrmGuardrailStatService(srm_alpha=0.001, srm_critical_alpha=0.0001)

    def test_welford_handles_1e5_offset_without_catastrophic_cancellation(self) -> None:
        base_values = [0.10, 0.12, 0.14, 0.16, 0.18]
        shifted_values = [100000.0 + v for v in base_values]

        ref = self.service.run_welford(base_values)
        shifted = self.service.run_welford(shifted_values)

        self.assertAlmostEqual(ref.sample_variance, 0.001, places=12)
        self.assertAlmostEqual(shifted.sample_variance, ref.sample_variance, places=9)
        self.assertAlmostEqual(shifted.mean, 100000.14, places=9)
        self.assertEqual(shifted.status_code, "OK")
        self.assertFalse(shifted.is_constant)

    def test_welford_constant_dropout_series_avoids_zero_division(self) -> None:
        constant_series = [100000.12, 100000.12, 100000.12, 100000.12]
        summary = self.service.run_welford(constant_series)
        self.assertEqual(summary.sample_variance, 0.0)
        self.assertEqual(summary.sample_std, 0.0)
        self.assertTrue(summary.is_constant)
        self.assertEqual(summary.status_code, "CONSTANT_SERIES_ZERO_VARIANCE")

        report = self.service.evaluate_arms(
            experiment_id="exp_const",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput("ctrl", 0.5, 500, 50, 5, tuple(constant_series)),
                ArmTelemetryInput("treat", 0.5, 500, 55, 5, tuple(constant_series)),
            ],
        )
        self.assertEqual(report.status_code, "CONSTANT_SERIES_ZERO_VARIANCE")
        self.assertIn("CONSTANT_SERIES_ZERO_VARIANCE", report.reason_codes)
        treat_summary = next(a for a in report.arm_summaries if a.variant_id == "treat")
        self.assertTrue(treat_summary.zero_variance_protected)
        self.assertTrue(math.isfinite(treat_summary.z_score_vs_control))

    def test_empty_single_arm_returns_explicit_status_without_zero_division(self) -> None:
        report = self.service.evaluate_arms(
            experiment_id="exp_partial_empty",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput("ctrl", 0.5, 400, 40, 4, (0.10, 0.11, 0.09)),
                ArmTelemetryInput("treat", 0.5, 0, 0, 0, ()),
            ],
        )
        self.assertEqual(report.status_code, "EMPTY_ARM_ZERO_IMPRESSIONS")
        self.assertEqual(report.empty_arm_ids, ("treat",))
        treat = next(a for a in report.arm_summaries if a.variant_id == "treat")
        self.assertIsNone(treat.dropout_rate)
        self.assertIsNone(treat.complaint_rate)
        self.assertEqual(treat.arm_status, "EMPTY_ARM_ZERO_IMPRESSIONS")
        self.assertTrue(report.srm.srm_detected)

    def test_all_zero_experiment_returns_explicit_empty_experiment_status(self) -> None:
        report = self.service.evaluate_arms(
            experiment_id="exp_all_zero",
            layer_id="layer_trial_schedule",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput("ctrl", 0.5, 0, 0, 0, ()),
                ArmTelemetryInput("treat", 0.5, 0, 0, 0, ()),
            ],
        )
        self.assertEqual(report.status_code, "EMPTY_EXPERIMENT_ALL_ZERO")
        self.assertEqual(report.srm.status_code, "EMPTY_EXPERIMENT_ALL_ZERO")
        self.assertFalse(report.srm.srm_detected)
        self.assertEqual(report.srm.p_value, 1.0)
        self.assertEqual(set(report.empty_arm_ids), {"ctrl", "treat"})

    def test_pearson_chi_square_detects_severe_srm_and_passes_balanced_traffic(self) -> None:
        balanced = self.service.run_srm_test(
            [
                ArmTelemetryInput("ctrl", 0.5, 1012, 100, 10),
                ArmTelemetryInput("treat", 0.5, 988, 95, 9),
            ]
        )
        self.assertEqual(balanced.status_code, "OK")
        self.assertFalse(balanced.srm_detected)
        self.assertGreater(balanced.p_value, 0.5)

        skewed = self.service.run_srm_test(
            [
                ArmTelemetryInput("ctrl", 0.5, 1300, 130, 10),
                ArmTelemetryInput("treat", 0.5, 700, 70, 10),
            ]
        )
        self.assertEqual(skewed.status_code, "SRM_MISMATCH_DETECTED")
        self.assertTrue(skewed.srm_detected)
        self.assertTrue(skewed.srm_critical)
        self.assertLess(skewed.p_value, 1e-10)

    def test_chi_square_upper_tail_p_matches_known_critical_values(self) -> None:
        # df=1: chi2=3.8414588 -> p ~ 0.05
        self.assertAlmostEqual(self.service.chi_square_p_value(3.8414588, 1), 0.05, places=5)
        # df=2: chi2=5.9914645 -> p ~ 0.05
        self.assertAlmostEqual(self.service.chi_square_p_value(5.9914645, 2), 0.05, places=5)
        # df=3: chi2=7.8147279 -> p ~ 0.05
        self.assertAlmostEqual(self.service.chi_square_p_value(7.8147279, 3), 0.05, places=5)
        # df=4: chi2=13.276704 -> p ~ 0.01
        self.assertAlmostEqual(self.service.chi_square_p_value(13.276704, 4), 0.01, places=5)

    def test_invalid_expected_ratio_returns_explicit_status_code(self) -> None:
        srm = self.service.run_srm_test(
            [
                ArmTelemetryInput("ctrl", 0.4, 500, 20, 2),
                ArmTelemetryInput("treat", 0.4, 500, 20, 2),
            ]
        )
        self.assertEqual(srm.status_code, "INVALID_EXPECTED_RATIO")
        self.assertFalse(srm.srm_detected)

    def test_dropout_lift_computed_accurately_across_multi_arm_experiment(self) -> None:
        report = self.service.evaluate_arms(
            experiment_id="exp_multi",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput("ctrl", 0.34, 340, 34, 3, (0.10, 0.11)),
                ArmTelemetryInput("treat_a", 0.33, 330, 66, 6, (0.20, 0.21)),
                ArmTelemetryInput("treat_b", 0.33, 330, 99, 10, (0.30, 0.32)),
            ],
        )
        self.assertAlmostEqual(report.max_treatment_dropout_rate or 0.0, 0.30, places=6)
        self.assertAlmostEqual(report.max_dropout_lift_abs or 0.0, 0.20, places=6)


if __name__ == "__main__":
    unittest.main()
