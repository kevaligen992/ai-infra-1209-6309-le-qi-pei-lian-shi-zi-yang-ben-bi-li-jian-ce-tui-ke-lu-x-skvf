"""M2: Orthogonal experiment layer matrix, priority conflict arbitration, and strict UTC windows."""

from .contracts import (
    ConflictAuditEntry,
    ExperimentArm,
    ExperimentRule,
    LayerRoutingDecision,
    MatrixRoutingReceipt,
    OrthogonalLayer,
    WindowOverlapConflict,
)
from .service import OrthoLayerMatrixService

__all__ = [
    "ConflictAuditEntry",
    "ExperimentArm",
    "ExperimentRule",
    "LayerRoutingDecision",
    "MatrixRoutingReceipt",
    "OrthogonalLayer",
    "WindowOverlapConflict",
    "OrthoLayerMatrixService",
]
