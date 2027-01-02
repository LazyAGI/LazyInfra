"""Observe completed pricing blocks through the native progress stream."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class PriceProgress(unittest.TestCase):
    def test_progress_after_each_merged_block(self):
        script = """
from tests.test_rank import GradientTargets, Mesh, compile_graph
source = '''flow Net [x] -> [a,b] {
    [x] -> Linear<out:4,share:t> -> [a]
    [x] -> Linear<out:4,share:t> -> [b]
}'''
for cache in (False, True):
    g = compile_graph(source, {"x": {"shape": [1, 2, 4]}}, Mesh(), [0] * 625,
                      goals=GradientTargets(targets=[]), cache=cache)
    assert g.phase_count == 1251
"""
        with TemporaryDirectory() as root:
            path = Path(root) / "progress"
            path.touch()
            env = dict(os.environ, COSTMODEL_PROGRESS=str(path), COSTMODEL_WORKERS="2")
            subprocess.run([sys.executable, "-B", "-c", script], env=env, timeout=30, check=True)
            records = [row.split("\t") for row in path.read_text().splitlines()]
        for cache in (0, 1):
            prices = [(row[4], int(row[5]), int(row[7]), int(row[8])) for row in records
                      if row[3] == "price" and int(row[6]) == cache]
            self.assertEqual(prices[0], ("start", 0, 0, 0))
            self.assertIn(("block", 1024, 1022 if cache else 0, 2 if cache else 1024), prices)
            self.assertEqual(prices[-2:], [(state, 1251, 1249 if cache else 0, 2 if cache else 1251)
                                           for state in ("block", "done")])
            self.assertEqual([x[1] for x in prices], sorted(x[1] for x in prices))
