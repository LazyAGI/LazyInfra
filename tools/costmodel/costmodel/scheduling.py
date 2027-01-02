"""C. Select scheduling strategies after compiling a parallel candidate."""

from collections.abc import Sequence

from .hardware import HardwareModel
from .native import (
    DistributedIR,
    ExecutablePlan,
    MockStrategy,
    ScheduleStrategy,
    StrategyRejected,
    _schedule,
)
from .native import Scheduler as NativeScheduler

__all__ = [
    "ExecutablePlan",
    "MockStrategy",
    "ScheduleStrategy",
    "Scheduler",
    "StrategyRejected",
]


class Scheduler(NativeScheduler):
    def strategies(
        self, graph: DistributedIR, hardware: HardwareModel
    ) -> Sequence[ScheduleStrategy]:
        """Compatibility hook for callers that select strategies from the graph."""
        return ()

    def plans(
        self, graph: DistributedIR, hardware: HardwareModel
    ) -> tuple[ExecutablePlan, ...]:
        return tuple(_schedule(graph, self.strategies(graph, hardware)))
