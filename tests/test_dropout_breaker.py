"""Unit tests for M4 dropout_breaker: circuit-breaker FSM, rollback vouchers, and cooldown recovery."""

from __future__ import annotations

import unittest

from tutor_match_ab.dropout_breaker import BreakerPolicy, DropoutBreakerService
from tutor_match_ab.exp_state_registry.contracts import InvalidationEvent
from tutor_match_ab.srm_guardrail_stat import ArmTelemetryInput, SrmGuardrailStatService


class TestDropoutBreaker(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = SrmGuardrailStatService(srm_alpha=0.001, srm_critical_alpha=0.0001)
        self.policy = BreakerPolicy(
            max_dropout_rate=0.22,
            max_dropout_lift_abs=0.05,
            max_complaint_rate=0.08,
            min_arm_impressions=30,
            cooldown_seconds=1800,
            half_open_probe_ratio=0.10,
            half_open_success_required=2,
        )
        self.breaker = DropoutBreakerService(policy=self.policy)

    def _report(
        self,
        *,
        eval_time_utc: str,
        ctrl_imp: int = 500,
        ctrl_drop: int = 50,
        treat_imp: int = 500,
        treat_drop: int = 52,
        treat_comp: int = 5,
    ):
        return self.stat.evaluate_arms(
            experiment_id="exp_piano_rank_v2",
            layer_id="layer_tutor_rank",
            control_variant="control_legacy_cf",
            eval_time_utc=eval_time_utc,
            arms=[
                ArmTelemetryInput("control_legacy_cf", 0.5, ctrl_imp, ctrl_drop, 5, (0.10, 0.11)),
                ArmTelemetryInput(
                    "treat_conservatory_graph", 0.5, treat_imp, treat_drop, treat_comp, (0.11, 0.12)
                ),
            ],
        )

    def test_dropout_spike_trips_closed_to_open_and_issues_control_rollback_voucher(self) -> None:
        spike = self._report(eval_time_utc="2026-12-06T10:00:00Z", treat_drop=155, treat_comp=48)
        res = self.breaker.evaluate_guardrail(spike, config_hash="hash_v1", use_cache=False)
        self.assertTrue(res.tripped)
        self.assertEqual(res.previous_state, "CLOSED")
        self.assertEqual(res.current_state, "OPEN")
        self.assertEqual(res.action, "FORCE_ROLLBACK_TO_CONTROL")
        self.assertEqual(res.allowed_traffic_ratio, 0.0)
        self.assertIn("DROPOUT_RATE_BREACH", res.reason_codes)
        self.assertIn("DROPOUT_LIFT_BREACH", res.reason_codes)
        self.assertIn("COMPLAINT_RATE_BREACH", res.reason_codes)
        self.assertIsNotNone(res.voucher)
        self.assertEqual(res.voucher.control_variant, "control_legacy_cf")
        self.assertEqual(res.voucher.cooldown_until_utc, "2026-12-06T10:30:00Z")

    def test_critical_srm_breach_trips_breaker_even_when_dropout_is_low(self) -> None:
        srm_bad = self._report(
            eval_time_utc="2026-12-06T10:00:00Z",
            ctrl_imp=800,
            ctrl_drop=60,
            treat_imp=200,
            treat_drop=16,
        )
        res = self.breaker.evaluate_guardrail(srm_bad, config_hash="hash_v1", use_cache=False)
        self.assertTrue(res.tripped)
        self.assertEqual(res.current_state, "OPEN")
        self.assertIn("SRM_CRITICAL_BREACH", res.reason_codes)

    def test_insufficient_impressions_or_empty_experiment_does_not_false_trip(self) -> None:
        tiny = self._report(
            eval_time_utc="2026-12-06T10:00:00Z",
            ctrl_imp=10,
            ctrl_drop=1,
            treat_imp=10,
            treat_drop=6,
        )
        res = self.breaker.evaluate_guardrail(tiny, config_hash="hash_v1", use_cache=False)
        self.assertFalse(res.tripped)
        self.assertEqual(res.current_state, "CLOSED")
        self.assertIn("INSUFFICIENT_IMPRESSIONS_HOLD", res.reason_codes)

    def test_open_breaker_holds_during_cooldown_then_enters_half_open_and_recovers(self) -> None:
        # 1. Trip at 10:00 -> cooldown until 10:30
        spike = self._report(eval_time_utc="2026-12-06T10:00:00Z", treat_drop=150)
        res1 = self.breaker.evaluate_guardrail(spike, config_hash="hash_v1", use_cache=False)
        self.assertEqual(res1.current_state, "OPEN")

        # 2. Healthy report at 10:15 -> still in cooldown, must stay OPEN
        mid_ok = self._report(eval_time_utc="2026-12-06T10:15:00Z", treat_drop=50)
        res2 = self.breaker.evaluate_guardrail(mid_ok, config_hash="hash_v1", use_cache=False)
        self.assertEqual(res2.current_state, "OPEN")
        self.assertEqual(res2.action, "HOLD_CONTROL_COOLDOWN")
        self.assertEqual(res2.allowed_traffic_ratio, 0.0)

        # 3. Healthy report at 10:30 -> cooldown elapsed -> enter HALF_OPEN
        after_cd = self._report(eval_time_utc="2026-12-06T10:30:00Z", treat_drop=50)
        res3 = self.breaker.evaluate_guardrail(after_cd, config_hash="hash_v1", use_cache=False)
        self.assertEqual(res3.current_state, "HALF_OPEN")
        self.assertEqual(res3.allowed_traffic_ratio, 0.10)

        # 4. Two consecutive healthy probe checks -> recover to CLOSED
        probe1 = self.breaker.evaluate_guardrail(
            self._report(eval_time_utc="2026-12-06T10:35:00Z", treat_drop=49),
            config_hash="hash_v1",
            use_cache=False,
        )
        self.assertEqual(probe1.current_state, "HALF_OPEN")
        self.assertEqual(probe1.half_open_successes, 1)

        probe2 = self.breaker.evaluate_guardrail(
            self._report(eval_time_utc="2026-12-06T10:40:00Z", treat_drop=48),
            config_hash="hash_v1",
            use_cache=False,
        )
        self.assertTrue(probe2.recovered)
        self.assertEqual(probe2.current_state, "CLOSED")
        self.assertEqual(probe2.allowed_traffic_ratio, 1.0)
        self.assertIsNone(probe2.voucher)

    def test_half_open_probe_failure_immediately_reopens_breaker(self) -> None:
        self.breaker.evaluate_guardrail(
            self._report(eval_time_utc="2026-12-06T10:00:00Z", treat_drop=150),
            config_hash="hash_v1",
            use_cache=False,
        )
        self.breaker.evaluate_guardrail(
            self._report(eval_time_utc="2026-12-06T10:31:00Z", treat_drop=50),
            config_hash="hash_v1",
            use_cache=False,
        )
        reopen = self.breaker.evaluate_guardrail(
            self._report(eval_time_utc="2026-12-06T10:36:00Z", treat_drop=140),
            config_hash="hash_v1",
            use_cache=False,
        )
        self.assertTrue(reopen.tripped)
        self.assertEqual(reopen.previous_state, "HALF_OPEN")
        self.assertEqual(reopen.current_state, "OPEN")
        self.assertIn("HALF_OPEN_PROBE_FAILED_REOPEN", reopen.reason_codes)

    def test_config_hash_invalidation_clears_breaker_eval_cache(self) -> None:
        healthy = self._report(eval_time_utc="2026-12-06T10:00:00Z", treat_drop=50)
        first = self.breaker.evaluate_guardrail(healthy, config_hash="hash_a", use_cache=True)
        second = self.breaker.evaluate_guardrail(healthy, config_hash="hash_a", use_cache=True)
        self.assertFalse(first.served_from_cache)
        self.assertTrue(second.served_from_cache)
        self.assertEqual(self.breaker.cache_size, 1)

        self.breaker.invalidate_on_config_change(
            InvalidationEvent(
                config_key="tutor_match_ab_default",
                previous_hash="hash_a",
                new_hash="hash_b",
                new_version=2,
                reason="rollback",
                generation=1,
                notified_modules=("dropout_breaker",),
            )
        )
        self.assertEqual(self.breaker.cache_size, 0)
        self.assertEqual(self.breaker.invalidation_count, 1)

    def test_rollback_voucher_id_is_deterministic_for_identical_breach_inputs(self) -> None:
        b1 = DropoutBreakerService(policy=self.policy)
        b2 = DropoutBreakerService(policy=self.policy)
        spike = self._report(eval_time_utc="2026-12-06T10:00:00Z", treat_drop=150)
        r1 = b1.evaluate_guardrail(spike, config_hash="hash_v1", use_cache=False)
        r2 = b2.evaluate_guardrail(spike, config_hash="hash_v1", use_cache=False)
        self.assertEqual(r1.voucher.voucher_id, r2.voucher.voucher_id)


if __name__ == "__main__":
    unittest.main()
