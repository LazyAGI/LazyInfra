"""Compare complete steps for one workload, retaining diagnostics for failed plans."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

from .common.workload import Workload
from .native import SimulationResult


@dataclass(frozen=True)
class Evaluation:
    result: SimulationResult
    tokens_per_second: Fraction


@dataclass(frozen=True)
class Ranking:
    feasible: tuple[Evaluation, ...]
    best_by_candidate: Mapping[str, Evaluation]
    rejected: tuple[SimulationResult, ...]


class Evaluator(Protocol):
    def rank(self, workload: Workload, results: Sequence[SimulationResult]) -> Ranking:
        """Order feasible plans by full step time, keeping the best schedule per candidate."""
        ...
