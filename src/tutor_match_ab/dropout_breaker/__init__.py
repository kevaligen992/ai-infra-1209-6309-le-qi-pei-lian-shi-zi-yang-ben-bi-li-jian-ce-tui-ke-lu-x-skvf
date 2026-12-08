"""M4: Trial-lesson dropout & SRM circuit breaker FSM with control-group rollback vouchers."""

from .contracts import (
    SCOPE_EXPERIMENT,
    SCOPE_INSTRUMENTS,
    BreakerEvaluationResult,
    BreakerPolicy,
    BreakerStateRecord,
    RollbackVoucher,
)
from .service import DropoutBreakerService

__all__ = [
    "BreakerEvaluationResult",
    "BreakerPolicy",
    "BreakerStateRecord",
    "RollbackVoucher",
    "DropoutBreakerService",
    "SCOPE_EXPERIMENT",
    "SCOPE_INSTRUMENTS",
]
