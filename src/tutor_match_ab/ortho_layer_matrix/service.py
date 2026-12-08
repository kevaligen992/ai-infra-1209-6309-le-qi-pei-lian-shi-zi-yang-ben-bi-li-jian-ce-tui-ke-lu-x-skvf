"""Public service facade for M2 orthogonal experiment layer routing and cache invalidation."""

from __future__ import annotations

from datetime import timezone
from typing import Any

from tutor_match_ab.exp_state_registry.contracts import (
    InvalidationEvent,
    PublishedConfigSnapshot,
    RollbackOverride,
)
from tutor_match_ab.lesson_req_router.contracts import NormalizedLessonRequest
from tutor_match_ab.lesson_req_router.service import LessonRequestRouterService

from .contracts import (
    ConflictAuditEntry,
    LayerRoutingDecision,
    MatrixRoutingReceipt,
    OrthogonalLayer,
    WindowOverlapConflict,
)
from .slot_arbiter import (
    arbitrate_layer_for_request,
    compile_orthogonal_layers,
    detect_window_overlaps,
)


class OrthoLayerMatrixService:
    """Routes music-tutoring requests across orthogonal layers with config_hash-bound caching."""

    def __init__(self, router_service: LessonRequestRouterService | None = None) -> None:
        self.router_service = router_service or LessonRequestRouterService()
        self._active_config_hash: str | None = None
        self._compiled_layers: tuple[OrthogonalLayer, ...] = ()
        self._window_overlaps: tuple[WindowOverlapConflict, ...] = ()
        self._decision_cache: dict[tuple[str, str, str, int, str], MatrixRoutingReceipt] = {}
        self.invalidation_count: int = 0
        self.last_invalidated_hash: str | None = None

    @property
    def cache_size(self) -> int:
        """Current count of cached routing decisions for the active config_hash."""
        return len(self._decision_cache)

    def invalidate_on_config_change(self, event: InvalidationEvent) -> None:
        """Clear compiled layers and cached decisions when M6 broadcasts a new config_hash."""
        self._decision_cache.clear()
        self._compiled_layers = ()
        self._window_overlaps = ()
        self._active_config_hash = event.new_hash
        self.last_invalidated_hash = event.new_hash
        self.invalidation_count += 1

    def audit_window_overlaps(self, config_payload: dict[str, Any]) -> tuple[WindowOverlapConflict, ...]:
        """Inspect a raw configuration payload and report all overlapping slot+UTC-window rule pairs."""
        layers = compile_orthogonal_layers(config_payload)
        return detect_window_overlaps(layers)

    def _ensure_compiled(self, config_hash: str, config_payload: dict[str, Any]) -> None:
        if self._active_config_hash != config_hash or not self._compiled_layers:
            self._decision_cache.clear()
            self._compiled_layers = compile_orthogonal_layers(config_payload)
            self._window_overlaps = detect_window_overlaps(self._compiled_layers)
            self._active_config_hash = config_hash

    def route_request(
        self,
        request: NormalizedLessonRequest,
        snapshot: PublishedConfigSnapshot,
        *,
        use_cache: bool = True,
    ) -> MatrixRoutingReceipt:
        """Evaluate all orthogonal layers for a normalized request under a versioned config snapshot."""
        self._ensure_compiled(snapshot.config_hash, snapshot.payload)
        eval_iso = request.eval_time_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        cache_key = (
            snapshot.config_hash,
            request.family_id,
            request.instrument,
            request.exam_grade,
            eval_iso,
        )
        if use_cache and cache_key in self._decision_cache:
            cached = self._decision_cache[cache_key]
            return MatrixRoutingReceipt(
                request_id=request.request_id,
                family_id=cached.family_id,
                instrument=cached.instrument,
                exam_grade=cached.exam_grade,
                eval_time_utc=cached.eval_time_utc,
                config_version=cached.config_version,
                config_hash=cached.config_hash,
                layer_decisions=cached.layer_decisions,
                conflict_audit=cached.conflict_audit,
                window_overlaps=cached.window_overlaps,
                served_from_cache=True,
            )

        bucket_space = int(snapshot.payload.get("bucket_space", 10000))
        active_rollbacks: dict[str, RollbackOverride] = snapshot.active_rollbacks
        decisions: list[LayerRoutingDecision] = []
        conflicts: list[ConflictAuditEntry] = []

        for layer in self._compiled_layers:
            bucket = self.router_service.assign_layer_bucket(
                request=request,
                layer_id=layer.layer_id,
                layer_salt=layer.layer_salt,
                bucket_space=bucket_space,
            )
            decision, conflict = arbitrate_layer_for_request(
                layer=layer,
                request=request,
                bucket_id=bucket.bucket_id,
                arm_unit_resolver=self.router_service.compute_variant_coordinate,
                active_rollbacks=active_rollbacks,
            )
            decisions.append(decision)
            if conflict is not None:
                conflicts.append(conflict)

        receipt = MatrixRoutingReceipt(
            request_id=request.request_id,
            family_id=request.family_id,
            instrument=request.instrument,
            exam_grade=request.exam_grade,
            eval_time_utc=eval_iso,
            config_version=snapshot.version,
            config_hash=snapshot.config_hash,
            layer_decisions=tuple(decisions),
            conflict_audit=tuple(conflicts),
            window_overlaps=self._window_overlaps,
            served_from_cache=False,
        )
        if use_cache:
            self._decision_cache[cache_key] = receipt
        return receipt
