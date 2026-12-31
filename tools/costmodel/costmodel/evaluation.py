"""Compare complete steps for one workload, retaining diagnostics for failed plans."""

from collections.abc import Sequence
from typing import Protocol

from .common.workload import Workload
from .native import Evaluation, PlanEvaluator, Ranking, SimulationResult

__all__ = ["Evaluation", "Evaluator", "PlanEvaluator", "Ranking"]


class Evaluator(Protocol):
    def rank(self, workload: Workload, results: Sequence[SimulationResult]) -> Ranking:
        """Order feasible plans by full step time, keeping the best schedule per candidate."""
        ...
