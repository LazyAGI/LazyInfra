"""Optional metadata-only frontend. Handwritten Flow bypasses extraction."""

from collections.abc import Mapping
from pathlib import Path


class ModelExtractor:
    """Mock extraction from a caller-supplied Flow sample."""

    def __init__(self, flow=None):
        self.flow = flow

    def extract(self, source: Path, structure: Mapping[str, object]) -> str:
        if not self.flow:
            raise ValueError("mock extraction requires a Flow sample")
        return self.flow
