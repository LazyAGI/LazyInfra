"""Optional metadata-only frontends. Handwritten Flow text goes directly to trace()."""

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol


class ModelExtractor(Protocol):
    def extract(self, source: Path, structure: Mapping[str, object]) -> str:
        """Return inspectable Flow DSL from source analysis or a virtual-tensor model."""
        ...
