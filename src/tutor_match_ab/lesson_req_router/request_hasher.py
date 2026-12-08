"""Deterministic SHA-256 salted bucketing and music-tutoring request parser."""

from __future__ import annotations

import hashlib
import struct
from datetime import datetime, timezone

from .contracts import (
    DEFAULT_BUCKET_SPACE,
    INSTRUMENT_ALIASES,
    MAX_EXAM_GRADE,
    MIN_EXAM_GRADE,
    SUPPORTED_INSTRUMENTS,
    SUPPORTED_LESSON_SLOTS,
    BucketAssignment,
    NormalizedLessonRequest,
    RawLessonMatchRequest,
    RequestValidationError,
)


def parse_strict_utc_timestamp(raw_timestamp: str) -> datetime:
    """Parse an ISO-8601 timestamp requiring explicit timezone offset and convert to UTC."""
    text = raw_timestamp.strip()
    if not text:
        raise RequestValidationError("MISSING_EVAL_TIME", "eval_time_utc must not be empty")
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise RequestValidationError("INVALID_EVAL_TIME", f"Invalid ISO-8601 timestamp: {raw_timestamp}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RequestValidationError(
            "NAIVE_TIMESTAMP_REJECTED",
            f"eval_time_utc must include explicit timezone offset or Z: {raw_timestamp}",
        )
    return parsed.astimezone(timezone.utc)


def normalize_instrument_name(raw_name: str) -> tuple[str, bool]:
    """Map Chinese/English aliases into canonical instrument tags and flag OOD categories."""
    cleaned = raw_name.strip().lower()
    if not cleaned:
        raise RequestValidationError("MISSING_INSTRUMENT", "instrument must not be empty")
    if cleaned in INSTRUMENT_ALIASES:
        canonical = INSTRUMENT_ALIASES[cleaned]
        return canonical, canonical in SUPPORTED_INSTRUMENTS
    if raw_name.strip() in INSTRUMENT_ALIASES:
        canonical = INSTRUMENT_ALIASES[raw_name.strip()]
        return canonical, canonical in SUPPORTED_INSTRUMENTS
    return cleaned, False


def normalize_lesson_slot(raw_slot: str) -> tuple[str, list[str]]:
    """Normalize lesson slot labels and emit warning when falling back to generic slot."""
    cleaned = raw_slot.strip().lower().replace("-", "_").replace(" ", "_")
    warnings: list[str] = []
    if not cleaned:
        warnings.append("EMPTY_SLOT_DEFAULTED_TO_WEEKDAY_EVENING")
        return "weekday_evening", warnings
    if cleaned not in SUPPORTED_LESSON_SLOTS:
        warnings.append(f"UNLISTED_LESSON_SLOT:{cleaned}")
    return cleaned, warnings


def normalize_request(
    raw: RawLessonMatchRequest,
    *,
    strict_envelope: bool = False,
) -> NormalizedLessonRequest:
    """Validate and canonicalize a parent recommendation request."""
    if not raw.request_id:
        raise RequestValidationError("MISSING_REQUEST_ID", "request_id must not be empty")
    if not raw.family_id:
        raise RequestValidationError("MISSING_FAMILY_ID", "family_id must not be empty")

    eval_time = parse_strict_utc_timestamp(raw.eval_time_utc)
    canonical_instrument, is_supported = normalize_instrument_name(raw.instrument)
    lesson_slot, warnings = normalize_lesson_slot(raw.lesson_slot)

    is_grade_in_range = MIN_EXAM_GRADE <= raw.exam_grade <= MAX_EXAM_GRADE
    if not is_supported:
        warnings.append(f"OOD_UNSUPPORTED_INSTRUMENT:{canonical_instrument}")
        if strict_envelope:
            raise RequestValidationError(
                "UNSUPPORTED_INSTRUMENT",
                f"Instrument '{raw.instrument}' is outside supported set {SUPPORTED_INSTRUMENTS}",
            )
    if not is_grade_in_range:
        warnings.append(f"OOD_GRADE_OUT_OF_RANGE:{raw.exam_grade}")
        if strict_envelope:
            raise RequestValidationError(
                "GRADE_OUT_OF_RANGE",
                f"exam_grade={raw.exam_grade} must be within [{MIN_EXAM_GRADE}, {MAX_EXAM_GRADE}]",
            )
    if raw.sample_count < 0:
        raise RequestValidationError("NEGATIVE_SAMPLE_COUNT", "sample_count cannot be negative")

    return NormalizedLessonRequest(
        request_id=raw.request_id,
        family_id=raw.family_id,
        instrument=canonical_instrument,
        raw_instrument=raw.instrument,
        is_supported_instrument=is_supported,
        exam_grade=raw.exam_grade,
        is_grade_in_range=is_grade_in_range,
        lesson_slot=lesson_slot,
        eval_time_utc=eval_time,
        candidate_logits=raw.candidate_logits,
        sample_count=raw.sample_count,
        region_code=raw.region_code,
        validation_warnings=tuple(warnings),
    )


def compute_salted_bucket(
    family_id: str,
    instrument: str,
    layer_id: str,
    layer_salt: str,
    bucket_space: int = DEFAULT_BUCKET_SPACE,
) -> BucketAssignment:
    """Compute a deterministic SHA-256 hash bucket in [0, bucket_space) using layer salt."""
    if bucket_space <= 0:
        raise RequestValidationError("INVALID_BUCKET_SPACE", "bucket_space must be positive")
    if not family_id or not layer_salt:
        raise RequestValidationError("INVALID_HASH_KEY", "family_id and layer_salt must be non-empty")

    key_material = f"{layer_salt}:{family_id}:{instrument}".encode("utf-8")
    digest = hashlib.sha256(key_material).digest()
    uint64_val = struct.unpack(">Q", digest[:8])[0]
    bucket_id = int(uint64_val % bucket_space)
    normalized_unit = (uint64_val % 1_000_000) / 1_000_000.0
    return BucketAssignment(
        family_id=family_id,
        instrument=instrument,
        layer_id=layer_id,
        layer_salt=layer_salt,
        bucket_space=bucket_space,
        bucket_id=bucket_id,
        digest_prefix=digest[:6].hex(),
        normalized_unit=round(normalized_unit, 6),
    )


def compute_arm_unit_hash(
    family_id: str,
    experiment_id: str,
    layer_salt: str,
) -> float:
    """Compute an independent [0.0, 1.0) hash coordinate for variant selection inside a matched experiment."""
    key_material = f"arm:{layer_salt}:{experiment_id}:{family_id}".encode("utf-8")
    digest = hashlib.sha256(key_material).digest()
    uint64_val = struct.unpack(">Q", digest[:8])[0]
    return float(uint64_val / float(2**64))
