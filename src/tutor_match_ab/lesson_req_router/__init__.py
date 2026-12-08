"""M1: Music-tutoring parent request normalization, validation, and salted SHA-256 bucketing."""

from .contracts import (
    DEFAULT_BUCKET_SPACE,
    INSTRUMENT_ALIASES,
    SUPPORTED_INSTRUMENTS,
    SUPPORTED_LESSON_SLOTS,
    BucketAssignment,
    NormalizedLessonRequest,
    RawLessonMatchRequest,
    RequestValidationError,
)
from .service import LessonRequestRouterService

__all__ = [
    "DEFAULT_BUCKET_SPACE",
    "INSTRUMENT_ALIASES",
    "SUPPORTED_INSTRUMENTS",
    "SUPPORTED_LESSON_SLOTS",
    "BucketAssignment",
    "NormalizedLessonRequest",
    "RawLessonMatchRequest",
    "RequestValidationError",
    "LessonRequestRouterService",
]
