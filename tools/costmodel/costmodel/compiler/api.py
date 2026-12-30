"""C. Expand the static Flow IR into native phase instances for every rank."""

from collections.abc import Mapping
from typing import Protocol

from costmodel.common.workload import Workload
from costmodel.hardware import HardwareModel
from costmodel.ir import ModelIR
from costmodel.native import DistributedIR
from costmodel.search import ParallelCandidate


class Compiler(Protocol):
    def compile(
        self,
        model: ModelIR,
        workload: Workload,
        hardware: HardwareModel,
        candidate: ParallelCandidate,
        options: Mapping[str, object],
    ) -> DistributedIR:
        """Bind layout, recomputation, work, physical costs, exchanges and data dependencies."""
        ...
