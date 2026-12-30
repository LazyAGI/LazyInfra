"""B. Produce ordered parallel candidates under memory and topology constraints."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

from .common.workload import Workload
from .hardware import HardwareModel
from .ir import Mesh, ModelIR


@dataclass(frozen=True)
class SearchConstraints:
    allowed_degrees: Mapping[str, tuple[int, ...]]
    domain_local_axes: tuple[str, ...]
    state_bytes_per_parameter: Fraction
    reserve_bytes_per_rank: int


@dataclass(frozen=True)
class ParallelCandidate:
    candidate_id: str
    mesh: Mesh
    device_by_rank: tuple[str, ...]
    stage_by_layer: Mapping[str, int]
    replica_by_microbatch: tuple[int, ...]
    estimated_bytes_by_rank: tuple[int, ...]
    estimated_step_ns: Fraction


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
