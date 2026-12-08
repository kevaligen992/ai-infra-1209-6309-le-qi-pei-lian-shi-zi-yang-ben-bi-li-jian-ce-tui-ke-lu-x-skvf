"""Public service facade for M1 music-tutoring request parsing and salted bucketing."""

from __future__ import annotations

from typing import Any

from .contracts import (
    DEFAULT_BUCKET_SPACE,
    BucketAssignment,
    NormalizedLessonRequest,
    RawLessonMatchRequest,
)
from .request_hasher import (
    compute_arm_unit_hash,
    compute_salted_bucket,
    normalize_request,
    parse_strict_utc_timestamp,
)


class LessonRequestRouterService:
    """Service that normalizes parent requests and assigns salted orthogonal buckets."""

    def __init__(self, default_bucket_space: int = DEFAULT_BUCKET_SPACE) -> None:
        self.default_bucket_space = default_bucket_space

    def parse_request(
        self,
        payload: dict[str, Any] | RawLessonMatchRequest,
        *,
        strict_envelope: bool = False,
    ) -> NormalizedLessonRequest:
        """Parse and normalize a raw request dict or dataclass."""
        raw = payload if isinstance(payload, RawLessonMatchRequest) else RawLessonMatchRequest.from_dict(payload)
        return normalize_request(raw, strict_envelope=strict_envelope)

    def assign_layer_bucket(
        self,
        request: NormalizedLessonRequest,
        layer_id: str,
        layer_salt: str,
        bucket_space: int | None = None,
    ) -> BucketAssignment:
        """Assign a deterministic bucket for the given request in a specific orthogonal layer."""
        effective_space = self.default_bucket_space if bucket_space is None else bucket_space
        return compute_salted_bucket(
            family_id=request.family_id,
            instrument=request.instrument,
            layer_id=layer_id,
            layer_salt=layer_salt,
            bucket_space=effective_space,
        )

    def assign_multi_layer_buckets(
        self,
        request: NormalizedLessonRequest,
        layer_salts: dict[str, str],
        bucket_space: int | None = None,
    ) -> dict[str, BucketAssignment]:
        """Compute independent salted buckets across all orthogonal layers in deterministic layer order."""
        assignments: dict[str, BucketAssignment] = {}
        for layer_id in sorted(layer_salts):
            assignments[layer_id] = self.assign_layer_bucket(
                request=request,
                layer_id=layer_id,
                layer_salt=layer_salts[layer_id],
                bucket_space=bucket_space,
            )
        return assignments

    def compute_variant_coordinate(
        self,
        family_id: str,
        experiment_id: str,
        layer_salt: str,
    ) -> float:
        """Compute a deterministic [0, 1) coordinate for arm traffic allocation."""
        return compute_arm_unit_hash(
            family_id=family_id,
            experiment_id=experiment_id,
            layer_salt=layer_salt,
        )

    @staticmethod
    def parse_utc(raw_timestamp: str):
        """Parse a strict timezone-aware UTC timestamp."""
        return parse_strict_utc_timestamp(raw_timestamp)
