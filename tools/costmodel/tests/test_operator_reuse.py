"""Operator definitions are shared, call sites and their values are graph-local."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

from costmodel.model.architectures import FlashModel, ProjectionModel
from costmodel.model.architectures.flash import H
from costmodel.model.builder import GraphBuilder
from costmodel.model.graph import TensorSpec
from costmodel.model.operators import OpRegistry, default_registry
from costmodel.model.operators.ops import LinearOp


class OperatorReuseTests(unittest.TestCase):
    def test_projection_and_flash_share_linear_definition(self):
        calls = []

        class TracedLinear(LinearOp):
            def infer(self, specs, attrs):
                calls.append(self)
                return super().infer(specs, attrs)

        linear = TracedLinear()
        definitions = dict(default_registry().definitions)
        definitions["Linear", 1] = linear
        builder = GraphBuilder(OpRegistry(definitions))
        builder.metadata.update(dtype="BF16", version=0)
        projection = ProjectionModel({"width": 4 * H, "layers": [{"width": 24}]})
        mix = FlashModel({}, workload=None).blocks[0].mix
        state = builder.source("state", TensorSpec((2, 4, H)))

        projection.build(builder, {"update": SimpleNamespace(tokens=2)})
        mix.build(builder, {"state": state})
        self.assertEqual(calls, [linear, linear])
        first, second = [call for call in builder.freeze().calls if call.op == "Linear"]
        self.assertEqual((first.module, second.module), ("projection.0", mix.path))
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(first.inputs["w"].spec.shape, second.inputs["w"].spec.shape)
        self.assertNotEqual(first.inputs["w"].value_id, second.inputs["w"].value_id)
        self.assertNotEqual(first.outputs["y"].value_id, second.outputs["y"].value_id)
        self.assertEqual(first.work, second.work)
        self.assertEqual(first.work.flops, 2 * 2 * (4 * H) * 24)

    def test_registry_does_not_import_architectures(self):
        # Use a fresh interpreter so earlier tests cannot mask reverse imports.
        code = """
import sys
from costmodel.model.operators import default_registry

default_registry().resolve("Linear")
if "costmodel.model.architectures" in sys.modules:
    raise RuntimeError("operator registry loaded model architectures")
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1], check=True,
        )
