"""C. Select scheduling strategies after compiling a parallel candidate."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from .hardware import HardwareModel
from .native import DistributedIR, ExecutablePlan, ScheduleStrategy, _schedule


class Scheduler(ABC):
    @abstractmethod
    def strategies(
        self, graph: DistributedIR, hardware: HardwareModel
    ) -> Sequence[ScheduleStrategy]:
        """Select the single-stream baseline, compute/communication streams or extensions."""

    def plans(self, graph: DistributedIR, hardware: HardwareModel) -> tuple[ExecutablePlan, ...]:
        return tuple(_schedule(graph, self.strategies(graph, hardware)))
