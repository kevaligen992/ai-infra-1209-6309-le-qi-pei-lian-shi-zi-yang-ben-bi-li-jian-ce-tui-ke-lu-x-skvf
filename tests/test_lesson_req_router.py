"""Unit tests for M1 lesson_req_router: request normalization and deterministic SHA-256 bucketing."""

from __future__ import annotations

import unittest
from datetime import timezone

from tutor_match_ab.lesson_req_router import (
    DEFAULT_BUCKET_SPACE,
    LessonRequestRouterService,
    RequestValidationError,
)


class TestLessonReqRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.service = LessonRequestRouterService(default_bucket_space=DEFAULT_BUCKET_SPACE)

    def test_chinese_instrument_aliases_normalize_to_canonical_tags(self) -> None:
        cases = [
            ("钢琴", "piano"),
            ("小提琴", "violin"),
            ("古筝", "guzheng"),
            ("架子鼓", "drums"),
            ("爵士鼓", "drums"),
        ]
        for raw_inst, expected in cases:
            req = self.service.parse_request(
                {
                    "request_id": f"req_{expected}",
                    "family_id": "fam_alias_01",
                    "instrument": raw_inst,
                    "exam_grade": 4,
                    "lesson_slot": "weekend_morning",
                    "eval_time_utc": "2026-12-06T08:00:00Z",
                }
            )
            self.assertEqual(req.instrument, expected)
            self.assertTrue(req.is_supported_instrument)
            self.assertTrue(req.is_grade_in_range)

    def test_timezone_offset_timestamp_converts_to_utc(self) -> None:
        req = self.service.parse_request(
            {
                "request_id": "req_tz_01",
                "family_id": "fam_bj_01",
                "instrument": "piano",
                "exam_grade": 6,
                "lesson_slot": "weekday_evening",
                "eval_time_utc": "2026-12-06T16:30:00+08:00",
            }
        )
        self.assertEqual(req.eval_time_utc.tzinfo, timezone.utc)
        self.assertEqual(req.eval_time_utc.hour, 8)
        self.assertEqual(req.eval_time_utc.minute, 30)

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(RequestValidationError) as ctx:
            self.service.parse_request(
                {
                    "request_id": "req_naive_01",
                    "family_id": "fam_bj_02",
                    "instrument": "violin",
                    "exam_grade": 5,
                    "lesson_slot": "weekday_evening",
                    "eval_time_utc": "2026-12-06T08:00:00",
                }
            )
        self.assertEqual(ctx.exception.error_code, "NAIVE_TIMESTAMP_REJECTED")

    def test_ood_instrument_and_grade_flag_warnings_or_raise_when_strict(self) -> None:
        raw = {
            "request_id": "req_ood_01",
            "family_id": "fam_sz_01",
            "instrument": "harpsichord",
            "exam_grade": 11,
            "lesson_slot": "weekend_afternoon",
            "eval_time_utc": "2026-12-06T09:00:00Z",
        }
        parsed = self.service.parse_request(raw, strict_envelope=False)
        self.assertFalse(parsed.is_supported_instrument)
        self.assertFalse(parsed.is_grade_in_range)
        self.assertTrue(any("OOD_UNSUPPORTED_INSTRUMENT" in w for w in parsed.validation_warnings))
        self.assertTrue(any("OOD_GRADE_OUT_OF_RANGE" in w for w in parsed.validation_warnings))

        with self.assertRaises(RequestValidationError) as ctx:
            self.service.parse_request(raw, strict_envelope=True)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_INSTRUMENT")

    def test_salted_sha256_bucket_is_deterministic_across_replays(self) -> None:
        req = self.service.parse_request(
            {
                "request_id": "req_det_01",
                "family_id": "fam_hz_9981",
                "instrument": "guzheng",
                "exam_grade": 5,
                "lesson_slot": "weekend_morning",
                "eval_time_utc": "2026-12-06T10:00:00Z",
            }
        )
        first = self.service.assign_layer_bucket(req, "layer_tutor_rank", "salt_rank_v1")
        second = self.service.assign_layer_bucket(req, "layer_tutor_rank", "salt_rank_v1")
        self.assertEqual(first, second)
        self.assertTrue(0 <= first.bucket_id < DEFAULT_BUCKET_SPACE)

    def test_orthogonal_layer_salts_decorrelate_buckets(self) -> None:
        salts = {"layer_rank": "salt_rank_alpha", "layer_schedule": "salt_schedule_beta"}
        same_bucket_hits = 0
        total_families = 200
        for idx in range(total_families):
            req = self.service.parse_request(
                {
                    "request_id": f"req_{idx}",
                    "family_id": f"fam_ortho_{idx:04d}",
                    "instrument": "piano",
                    "exam_grade": 4,
                    "lesson_slot": "weekday_evening",
                    "eval_time_utc": "2026-12-06T10:00:00Z",
                }
            )
            buckets = self.service.assign_multi_layer_buckets(req, salts)
            if buckets["layer_rank"].bucket_id == buckets["layer_schedule"].bucket_id:
                same_bucket_hits += 1
        self.assertLess(same_bucket_hits, 5)

    def test_variant_coordinate_stays_in_unit_interval_and_varies_by_experiment(self) -> None:
        c1 = self.service.compute_variant_coordinate("fam_101", "exp_a", "salt_1")
        c2 = self.service.compute_variant_coordinate("fam_101", "exp_a", "salt_1")
        c3 = self.service.compute_variant_coordinate("fam_101", "exp_b", "salt_1")
        self.assertEqual(c1, c2)
        self.assertTrue(0.0 <= c1 < 1.0)
        self.assertNotEqual(c1, c3)


if __name__ == "__main__":
    unittest.main()
