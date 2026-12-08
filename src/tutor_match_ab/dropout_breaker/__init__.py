"""M4: Trial-lesson dropout & SRM circuit breaker FSM with control-group rollback vouchers."""

from .contracts import (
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
]
