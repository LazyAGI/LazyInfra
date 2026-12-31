"""Public prediction boundary. Implementations own one supervised run per request."""

from pathlib import Path
from typing import Protocol

from .compiler.api import Compiler
from .evaluation import Evaluator
from .hardware import Calibrator
from .native import Prediction, Simulator
from .scheduling import Scheduler
from .search import Searcher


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
