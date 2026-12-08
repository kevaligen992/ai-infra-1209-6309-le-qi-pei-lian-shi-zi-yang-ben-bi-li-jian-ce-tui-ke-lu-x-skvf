"""Public contracts for music-tutoring parent recommendation requests and deterministic bucketing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

DEFAULT_BUCKET_SPACE = 10000
MIN_EXAM_GRADE = 1
MAX_EXAM_GRADE = 8

SUPPORTED_INSTRUMENTS: tuple[str, ...] = ("piano", "violin", "guzheng", "drums")

INSTRUMENT_ALIASES: dict[str, str] = {
    "piano": "piano",
    "钢琴": "piano",
    "upright_piano": "piano",
    "grand_piano": "piano",
    "violin": "violin",
    "小提琴": "violin",
    "guzheng": "guzheng",
    "古筝": "guzheng",
    "drums": "drums",
    "drum": "drums",
    "架子鼓": "drums",
    "爵士鼓": "drums",
}

SUPPORTED_LESSON_SLOTS: tuple[str, ...] = (
    "weekday_afternoon",
    "weekday_evening",
    "weekend_morning",
    "weekend_afternoon",
    "weekend_evening",
)


class RequestValidationError(ValueError):
    """Raised when a parent recommendation request fails structural validation."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        super().__init__(f"{error_code}: {message}")


@dataclass(frozen=True)
class RawLessonMatchRequest:
    """Raw incoming payload representing a parent requesting a music practice tutor."""

    request_id: str
    family_id: str
    instrument: str
    exam_grade: int
    lesson_slot: str
    eval_time_utc: str
    candidate_logits: tuple[float, ...] = ()
    sample_count: int = 0
    region_code: str = "CN-EAST"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RawLessonMatchRequest":
        """Construct a RawLessonMatchRequest from an untrusted dictionary."""
        raw_logits = data.get("candidate_logits", ())
        logits_tuple = tuple(float(v) for v in raw_logits) if raw_logits else ()
        return cls(
            request_id=str(data.get("request_id", "")).strip(),
            family_id=str(data.get("family_id", "")).strip(),
            instrument=str(data.get("instrument", "")).strip(),
            exam_grade=int(data.get("exam_grade", 0)),
            lesson_slot=str(data.get("lesson_slot", "weekday_evening")).strip(),
            eval_time_utc=str(data.get("eval_time_utc", "")).strip(),
            candidate_logits=logits_tuple,
            sample_count=int(data.get("sample_count", 0)),
            region_code=str(data.get("region_code", "CN-EAST")).strip() or "CN-EAST",
        )


@dataclass(frozen=True)
class NormalizedLessonRequest:
    """Validated and canonicalized music-tutoring request ready for A/B layer evaluation."""

    request_id: str
    family_id: str
    instrument: str
    raw_instrument: str
    is_supported_instrument: bool
    exam_grade: int
    is_grade_in_range: bool
    lesson_slot: str
    eval_time_utc: datetime
    candidate_logits: tuple[float, ...] = ()
    sample_count: int = 0
    region_code: str = "CN-EAST"
    validation_warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized request for receipts and audit logs."""
        return {
            "request_id": self.request_id,
            "family_id": self.family_id,
            "instrument": self.instrument,
            "raw_instrument": self.raw_instrument,
            "is_supported_instrument": self.is_supported_instrument,
            "exam_grade": self.exam_grade,
            "is_grade_in_range": self.is_grade_in_range,
            "lesson_slot": self.lesson_slot,
            "eval_time_utc": self.eval_time_utc.astimezone(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "candidate_logits": list(self.candidate_logits),
            "sample_count": self.sample_count,
            "region_code": self.region_code,
            "validation_warnings": list(self.validation_warnings),
        }


@dataclass(frozen=True)
class BucketAssignment:
    """Deterministic salted SHA-256 hash bucket output for a given orthogonal layer."""

    family_id: str
    instrument: str
    layer_id: str
    layer_salt: str
    bucket_space: int
    bucket_id: int
    digest_prefix: str
    normalized_unit: float

    def to_dict(self) -> dict[str, Any]:
        """Convert bucket assignment to JSON-serializable dictionary."""
        return {
            "family_id": self.family_id,
            "instrument": self.instrument,
            "layer_id": self.layer_id,
            "layer_salt": self.layer_salt,
            "bucket_space": self.bucket_space,
            "bucket_id": self.bucket_id,
            "digest_prefix": self.digest_prefix,
            "normalized_unit": self.normalized_unit,
        }
