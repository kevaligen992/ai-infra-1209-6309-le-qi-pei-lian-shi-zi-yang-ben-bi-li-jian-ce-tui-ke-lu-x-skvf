"""Unit tests for scoped rollback, evidence retraction, credential/dispatch alignment, and memory bounds."""

from __future__ import annotations

import json
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from tutor_match_ab.dropout_breaker import BreakerPolicy, DropoutBreakerService
from tutor_match_ab.srm_guardrail_stat import ArmTelemetryInput, SrmGuardrailStatService


POLICY = BreakerPolicy(
    max_dropout_rate=0.22,
    max_dropout_lift_abs=0.05,
    max_complaint_rate=0.08,
    min_arm_impressions=30,
    cooldown_seconds=1800,
    half_open_probe_ratio=0.10,
    half_open_success_required=2,
)


def _report(*, eval_time_utc: str, breakdown_piano, breakdown_violin, control_cv="control_legacy_cf"):
    """Build a guardrail report with per-instrument breakdowns for piano/violin."""
    stat = SrmGuardrailStatService()
    return stat.evaluate_arms(
        experiment_id="exp_piano_rank_v2",
        layer_id="layer_tutor_rank",
        control_variant=control_cv,
        eval_time_utc=eval_time_utc,
        arms=[
            ArmTelemetryInput(
                control_cv,
                0.5,
                breakdown_piano["impressions"] + breakdown_violin["impressions"],
                breakdown_piano["trial_dropouts"] + breakdown_violin["trial_dropouts"],
                breakdown_piano["parent_complaints"] + breakdown_violin["parent_complaints"],
                (0.10, 0.11, 0.09),
                instrument_breakdown={
                    "piano": breakdown_piano,
                    "violin": breakdown_violin,
                },
            ),
            ArmTelemetryInput(
                "treat_conservatory_graph",
                0.5,
                breakdown_piano["impressions"] + breakdown_violin["impressions"],
                breakdown_piano["trial_dropouts"] + breakdown_violin["trial_dropouts"],
                breakdown_piano["parent_complaints"] + breakdown_violin["parent_complaints"],
                (0.11, 0.12, 0.10),
                instrument_breakdown={
                    "piano": breakdown_piano,
                    "violin": breakdown_violin,
                },
            ),
        ],
    )


class TestScopedRollback(unittest.TestCase):
    def test_only_degraded_instrument_is_scoped_when_others_healthy(self) -> None:
        healthy = {"impressions": 900, "trial_dropouts": 90, "parent_complaints": 9}
        # violin treatment dropout 0.45 vs control 0.10 (via control breakdown below)
        control_violin = {"impressions": 100, "trial_dropouts": 10, "parent_complaints": 1}
        treat_violin = {"impressions": 100, "trial_dropouts": 45, "parent_complaints": 6}
        stat = SrmGuardrailStatService()
        report = stat.evaluate_arms(
            experiment_id="exp_piano_rank_v2",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput(
                    "ctrl", 0.5, 1000, 100, 10, (0.1, 0.11),
                    instrument_breakdown={"piano": healthy, "violin": control_violin},
                ),
                ArmTelemetryInput(
                    "treat", 0.5, 1000, 135, 15, (0.12, 0.13),
                    instrument_breakdown={"piano": healthy, "violin": treat_violin},
                ),
            ],
        )
        breaker = DropoutBreakerService(policy=POLICY)
        res = breaker.evaluate_guardrail(report, config_hash="h1", use_cache=False)
        self.assertTrue(res.tripped)
        self.assertEqual(res.scope, "INSTRUMENTS")
        self.assertEqual(res.scope_instruments, ("violin",))
        self.assertEqual(res.voucher.scope, "INSTRUMENTS")
        self.assertEqual(res.voucher.scope_instruments, ("violin",))

    def test_instrument_level_degradation_trips_even_below_aggregate_threshold(self) -> None:
        # Piano dominates (900/1000) and stays healthy; violin (100) degrades. Pooled rate stays low.
        piano = {"impressions": 900, "trial_dropouts": 90, "parent_complaints": 9}
        ctrl_violin = {"impressions": 100, "trial_dropouts": 10, "parent_complaints": 1}
        treat_violin = {"impressions": 100, "trial_dropouts": 30, "parent_complaints": 4}
        stat = SrmGuardrailStatService()
        report = stat.evaluate_arms(
            experiment_id="exp_piano_rank_v2",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput(
                    "ctrl", 0.5, 1000, 100, 10, (0.1, 0.11),
                    instrument_breakdown={"piano": piano, "violin": ctrl_violin},
                ),
                ArmTelemetryInput(
                    "treat", 0.5, 1000, 120, 13, (0.12, 0.13),
                    instrument_breakdown={"piano": piano, "violin": treat_violin},
                ),
            ],
        )
        # Aggregate lift is only 0.02 and rate 0.12, both below caps.
        self.assertIsNotNone(report.max_dropout_lift_abs)
        self.assertLess(report.max_dropout_lift_abs or 0.0, POLICY.max_dropout_lift_abs)
        self.assertLess(report.max_treatment_dropout_rate or 0.0, POLICY.max_dropout_rate)
        breaker = DropoutBreakerService(policy=POLICY)
        res = breaker.evaluate_guardrail(report, config_hash="h1", use_cache=False)
        self.assertTrue(res.tripped)
        self.assertIn("INSTRUMENT_DROPOUT_BREACH", res.reason_codes)
        self.assertEqual(res.scope, "INSTRUMENTS")
        self.assertEqual(res.scope_instruments, ("violin",))

    def test_srm_critical_forces_whole_experiment_scope_even_with_breakdown(self) -> None:
        stat = SrmGuardrailStatService()
        report = stat.evaluate_arms(
            experiment_id="exp_piano_rank_v2",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput(
                    "ctrl", 0.5, 800, 80, 8, (0.1, 0.11),
                    instrument_breakdown={
                        "piano": {"impressions": 500, "trial_dropouts": 50, "parent_complaints": 5},
                        "violin": {"impressions": 300, "trial_dropouts": 30, "parent_complaints": 3},
                    },
                ),
                ArmTelemetryInput(
                    "treat", 0.5, 200, 40, 4, (0.2, 0.21),
                    instrument_breakdown={
                        "piano": {"impressions": 100, "trial_dropouts": 10, "parent_complaints": 1},
                        "violin": {"impressions": 100, "trial_dropouts": 30, "parent_complaints": 6},
                    },
                ),
            ],
        )
        breaker = DropoutBreakerService(policy=POLICY)
        res = breaker.evaluate_guardrail(report, config_hash="h1", use_cache=False)
        self.assertTrue(res.tripped)
        self.assertEqual(res.scope, "EXPERIMENT")
        self.assertEqual(res.scope_instruments, ())

    def test_all_instruments_degraded_falls_back_to_whole_experiment(self) -> None:
        ctrl_break = {
            "piano": {"impressions": 300, "trial_dropouts": 30, "parent_complaints": 3},
            "violin": {"impressions": 300, "trial_dropouts": 30, "parent_complaints": 3},
        }
        treat_break = {
            "piano": {"impressions": 300, "trial_dropouts": 90, "parent_complaints": 9},
            "violin": {"impressions": 300, "trial_dropouts": 90, "parent_complaints": 9},
        }
        stat = SrmGuardrailStatService()
        report = stat.evaluate_arms(
            experiment_id="exp_piano_rank_v2",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput("ctrl", 0.5, 600, 60, 6, (0.1, 0.11), instrument_breakdown=ctrl_break),
                ArmTelemetryInput("treat", 0.5, 600, 180, 18, (0.3, 0.31), instrument_breakdown=treat_break),
            ],
        )
        breaker = DropoutBreakerService(policy=POLICY)
        res = breaker.evaluate_guardrail(report, config_hash="h1", use_cache=False)
        self.assertTrue(res.tripped)
        self.assertEqual(res.scope, "EXPERIMENT")


class TestEvidenceRetraction(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = SrmGuardrailStatService()
        self.breaker = DropoutBreakerService(policy=POLICY)

    def _spike(self, eval_time_utc="2026-12-06T10:00:00Z"):
        return self.stat.evaluate_arms(
            experiment_id="exp_piano_rank_v2",
            layer_id="layer_tutor_rank",
            control_variant="control_legacy_cf",
            eval_time_utc=eval_time_utc,
            arms=[
                ArmTelemetryInput("control_legacy_cf", 0.5, 500, 50, 5, (0.10, 0.11)),
                ArmTelemetryInput("treat_conservatory_graph", 0.5, 500, 160, 50, (0.32, 0.33)),
            ],
        )

    def test_retraction_releases_open_state_and_blocks_re_trip_on_same_evidence(self) -> None:
        res = self.breaker.evaluate_guardrail(self._spike(), config_hash="h1", use_cache=False)
        self.assertTrue(res.tripped)
        self.assertIsNotNone(res.voucher)
        fingerprint = res.voucher.evidence_fingerprint

        out = self.breaker.retract_evidence(
            "exp_piano_rank_v2",
            voucher_id=res.voucher.voucher_id,
            evidence_fingerprint=fingerprint,
        )
        self.assertTrue(out["cleared_rollback"])
        state = self.breaker.get_state("exp_piano_rank_v2")
        self.assertEqual(state.state, "CLOSED")
        self.assertIsNone(state.active_voucher)

        # Re-evaluating the exact same withdrawn evidence must not re-trip or re-issue a voucher.
        again = self.breaker.evaluate_guardrail(self._spike(), config_hash="h1", use_cache=False)
        self.assertFalse(again.tripped)
        self.assertEqual(again.action, "EVIDENCE_RETRACTED_HOLD")
        self.assertIsNone(again.voucher)

    def test_fresh_evidence_after_retraction_can_trip_again(self) -> None:
        res = self.breaker.evaluate_guardrail(self._spike("2026-12-06T10:00:00Z"), config_hash="h1", use_cache=False)
        self.breaker.retract_evidence(
            "exp_piano_rank_v2",
            voucher_id=res.voucher.voucher_id,
            evidence_fingerprint=res.voucher.evidence_fingerprint,
        )
        fresh = self._spike("2026-12-06T10:05:00Z")
        res2 = self.breaker.evaluate_guardrail(fresh, config_hash="h1", use_cache=False)
        self.assertTrue(res2.tripped)
        self.assertNotEqual(res2.voucher.evidence_fingerprint, res.voucher.evidence_fingerprint)


class TestScoreShiftConsistency(unittest.TestCase):
    def _decision(self, shift: float) -> tuple:
        stat = SrmGuardrailStatService()
        series_ctrl = tuple(shift + x for x in (0.10, 0.12, 0.14, 0.16, 0.18))
        series_treat = tuple(shift + x for x in (0.20, 0.22, 0.24, 0.26, 0.28))
        report = stat.evaluate_arms(
            experiment_id="exp_piano_rank_v2",
            layer_id="layer_tutor_rank",
            control_variant="ctrl",
            eval_time_utc="2026-12-06T10:00:00Z",
            arms=[
                ArmTelemetryInput("ctrl", 0.5, 500, 50, 5, series_ctrl),
                ArmTelemetryInput("treat", 0.5, 500, 150, 45, series_treat),
            ],
        )
        breaker = DropoutBreakerService(policy=POLICY)
        res = breaker.evaluate_guardrail(report, config_hash="h1", use_cache=False)
        return (
            res.current_state,
            res.tripped,
            res.scope,
            tuple(res.reason_codes),
            res.voucher.voucher_id if res.voucher else None,
            res.voucher.max_observed_dropout_rate if res.voucher else None,
        )

    def test_identical_risk_judgment_and_variance_under_large_score_translation(self) -> None:
        base = self._decision(0.0)
        for shift in (100_000.0, 1_000_000.0, 10_000_000.0):
            self.assertEqual(self._decision(shift), base)

        # Variance must be numerically identical (translation is exact for these magnitudes).
        stat = SrmGuardrailStatService()
        ref = stat.run_welford([0.10, 0.12, 0.14, 0.16, 0.18])
        for shift in (100_000.0, 1_000_000.0):
            shifted = stat.run_welford([shift + v for v in (0.10, 0.12, 0.14, 0.16, 0.18)])
            self.assertAlmostEqual(
                shifted.sample_variance, ref.sample_variance, delta=abs(ref.sample_variance) * 1e-7
            )


class TestWorkerMemoryBound(unittest.TestCase):
    def test_100k_score_computation_peak_under_2mb_excluding_raw_input(self) -> None:
        stat = SrmGuardrailStatService()
        # raw input series lives in a caller-owned list (excluded from the compute peak budget).
        series = [100000.0 + (i % 997) * 0.001 for i in range(100_000)]
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        summary = stat.run_welford(series)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLess((peak - base) / (1024 * 1024), 2.0)
        self.assertEqual(summary.count, 100_000)
        self.assertGreater(summary.sample_variance, 0.0)


if __name__ == "__main__":
    unittest.main()
