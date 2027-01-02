import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from costmodel import native
from costmodel.common.io import read, write, write_pair
from costmodel.compiler import partition
from costmodel.ir import GradientTargets, Mesh, trace

FLOW = "flow Net [x] -> [y] { [x] -> g -> Linear<out:16,tp:column> -> [y] }"
INPUTS = {"x": {"shape": [1, 4, 8], "sequence_parallel": True}}


class ArtifactBehavior(unittest.TestCase):
    def test_forward_only_files_regenerate_only_the_missing_derivatives(self):
        goals = GradientTargets(inputs=["x"])
        model = trace(FLOW, INPUTS, goals=goals)
        expected = partition(model, Mesh(tp=2, sp=True))
        for complete in (True, False):
            saved = model.portable()
            del saved[
                "logic"
            ]  # Older Flow IR 2 writers did not record a topology table.
            if not complete:
                del saved["autograd"]
            with self.subTest(complete=complete):
                restored = native.load(
                    json.loads(json.dumps(saved, sort_keys=True)), goals
                )
                self.assertEqual(restored.stats["infer"]["calls"], 0)
                self.assertEqual(restored.stats["backward"]["calls"] > 0, not complete)
                self.assertEqual(
                    partition(restored, Mesh(tp=2, sp=True)).portable(),
                    expected.portable(),
                )

    def test_failed_second_publication_rolls_back_and_allows_retry(self):
        for exists in (True, False):
            with self.subTest(exists=exists), TemporaryDirectory() as directory:
                root = Path(directory)
                model, ir = root / "model.json.gz", root / "distributed.json.gz"
                if exists:
                    write(model, {"revision": 1})
                ir.mkdir()  # Replacing a directory with a regular file fails on the second rename.
                with self.assertRaises(OSError):
                    write_pair(model, {"revision": 2}, ir, {"revision": 2})
                self.assertEqual(model.exists(), exists)
                if exists:
                    self.assertEqual(read(model), {"revision": 1})
                ir.rmdir()
                write_pair(model, {"revision": 3}, ir, {"revision": 3})
                self.assertCountEqual(root.iterdir(), [model, ir])
                self.assertEqual(read(model), {"revision": 3})
                self.assertEqual(read(ir), {"revision": 3})


class StaticCliIntegration(unittest.TestCase):
    @staticmethod
    def cli(*args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "costmodel", *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_repartition_saved_graph_and_reject_mismatched_symbols(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, config = root / "net.flow", root / "input.json"
            source.write_text(FLOW, encoding="utf-8")
            request = {
                "inputs": {"x": {"shape": [1, "S", 8], "sequence_parallel": True}},
                "symbols": {"S": 4},
                "training": {"inputs": ["x"]},
            }
            write(config, request)
            built = self.cli("build", source, config, "-o", root)
            self.assertEqual(built.returncode, 0, built.stderr)
            self.assertEqual(json.loads(built.stdout)["send_bytes"], 0)
            model, ir = root / "model.json.gz", root / "distributed.json.gz"
            original = model.read_bytes()
            args = ("lower", model, config, "--tp", "2", "--sp", "-o", root)
            lowered = self.cli(*args)
            self.assertEqual(lowered.returncode, 0, lowered.stderr)
            self.assertEqual(json.loads(lowered.stdout)["send_bytes"], 64)
            shown = self.cli(
                "show", ir, "phases", "n0/Backward", "communication", "kind"
            )
            self.assertEqual(shown.returncode, 0, shown.stderr)
            self.assertEqual(json.loads(shown.stdout), "ReduceScatter")
            previous = ir.read_bytes()
            write(config, {**request, "symbols": {"S": 8}})
            rejected = self.cli(*args)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("symbols differ", rejected.stderr)
            self.assertEqual(model.read_bytes(), original)
            self.assertEqual(ir.read_bytes(), previous)
