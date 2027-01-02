"""B. Produce ordered parallel candidates under memory and topology constraints."""

from collections.abc import Iterable
from typing import Protocol

from .common.workload import Workload
from .hardware import HardwareModel
from .ir import ModelIR
from .native import ParallelCandidate, ParallelPlanner, SearchConstraints

__all__ = ["ParallelCandidate", "ParallelPlanner", "SearchConstraints", "Searcher"]


class Searcher(Protocol):
    def screen(
        self,
        model: ModelIR,
        workload: Workload,
        hardware: HardwareModel,
        constraints: SearchConstraints,
    ) -> Iterable[ParallelCandidate]:
        """Place one replica, add DDP replicas, then filter per rank and order by estimate."""
        ...
