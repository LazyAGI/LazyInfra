"""Synthetic CPU-only regression tests and shared fixtures."""
from collections.abc import Mapping
import json
import os
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
INPUTS = FIXTURES / "inputs"
# Keep CLI subprocesses on the same deterministic fixture library.
os.environ["COSTMODEL_MODEL_PATH"] = str(FIXTURES / "models")


def config(name="absolute"):
    return json.loads((INPUTS / f"{name}.json").read_text())


class FieldChecks(unittest.TestCase):
    def assertFields(self, row, **expected):
        for field, value in expected.items():
            actual = row[field] if isinstance(row, Mapping) else getattr(row, field)
            self.assertEqual(actual, value, field)
