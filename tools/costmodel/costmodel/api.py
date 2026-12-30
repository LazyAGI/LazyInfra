"""Public prediction boundary. Implementations own one supervised run per request."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .compiler.api import Compiler
from .evaluation import Evaluator, Ranking
from .hardware import Calibrator
from .native import Simulator
from .scheduling import Scheduler
from .search import Searcher


@dataclass(frozen=True)
class Prediction:
    ranking: Ranking
    elapsed_ns: int
    stage_ns: Mapping[str, int]
    cache_hits: Mapping[str, int]
    cache_misses: Mapping[str, int]


class CostModel(Protocol):
    calibrator: Calibrator
    searcher: Searcher
    compiler: Compiler
    scheduler: Scheduler
    simulator: Simulator
    evaluator: Evaluator

    def predict(self, config: Path) -> Prediction:
        """Time from before reading config through final output, with an external watchdog."""
        ...
