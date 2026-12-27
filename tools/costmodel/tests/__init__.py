"""Synthetic CPU-only regression tests and shared fixtures."""
from collections.abc import Mapping
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def config(name="absolute"):
    return json.loads((ROOT / "examples" / f"{name}.json").read_text())


class FieldChecks(unittest.TestCase):
    def assertFields(self, row, **expected):
        for field, value in expected.items():
            actual = row[field] if isinstance(row, Mapping) else getattr(row, field)
            self.assertEqual(actual, value, field)
