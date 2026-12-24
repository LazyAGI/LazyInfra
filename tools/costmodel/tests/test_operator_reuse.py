"""Operator definitions are shared, call sites and their values are graph-local."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

from costmodel.common.contracts import snapshot_module
from costmodel.model.architectures import FlashModel, ProjectionModel
from costmodel.model.architectures.flash import H
from costmodel.model.builder import GradBuilder, GraphBuilder
from costmodel.model.graph import TensorSpec
from costmodel.model.operators import OpRegistry, default_registry
from costmodel.model.operators.embedding import engram_lookup
from costmodel.model.operators.linear import LinearOp
from costmodel.model.operators.vision import merge_patches, scatter_patches


class OperatorReuseTests(unittest.TestCase):
    def test_existing_operator_keys_and_snapshot_ids(self):
        registry = default_registry()
        names = (
            "Add", "Combine", "Copy", "Dispatch", "Embedding", "GroupedMatmul", "Index",
            "Linear", "Loss", "Mix", "RMSNorm", "Reduce", "Router", "Segment",
            "SparseAttention", "SwiGLU", "View",
        )
        for name in names:
            with self.subTest(name=name):
                op = registry.resolve((name, 1))
                self.assertIs(registry.resolve(name), op)
                self.assertEqual(snapshot_module(type(op)), "costmodel.ops")
                self.assertEqual(type(op).__name__, name + "Op")

    def test_segment_counts_only_occupied_output_rows(self):
        builder = GraphBuilder()
        table = builder.source("table", TensorSpec((8, 4)))
        tokens = engram_lookup(builder, table, (1, 1, 2, 4), tokens=5, nonempty=2)
        patches = builder.source("patches", TensorSpec((6, 4)))
        image = SimpleNamespace(grid=(2, 3), merge=((0, 1), (2, 3), (4, 5)))
        features = merge_patches(builder, patches, image)
        output = scatter_patches(builder, tokens, features, (0, 2, 4))
        self.assertEqual(output.spec.shape, (5, 4))

        # The first reference to each occupied row needs no addition.
        counts = [(n.attrs["kind"], n.domain["nonempty"], n.work.counts["add"])
                  for n in builder.calls if n.op == "Segment"]
        self.assertEqual(counts, [
            ("ngram", 2, (4 - 2) * 4),
            ("patch_merge", 3, (6 - 3) * 4),
            ("patch_positions", 3, 0),
        ])

    def test_compressed_attention_with_frozen_query(self):
        builder = GraphBuilder()
        inputs = {
            "q": builder.source("q", TensorSpec((2, 4), differentiable=False)),
            "kv": builder.source("kv", TensorSpec((2, 2))),
            "compressed": builder.source("compressed", TensorSpec((1, 2))),
            "index": builder.source("index", TensorSpec((2, 1), "int32", False)),
            "mask": builder.source("mask", TensorSpec((2,), "bool", False)),
        }
        attrs = dict(d=2, heads=2, pairs=5, compressed_pairs=2, scan=8)
        output = builder.apply("SparseAttention", inputs, attrs)["y"]
        self.assertEqual(output.spec.shape, (2, 4))
        self.assertEqual(builder.calls[-1].work.flops, 4 * 2 * 5)
        GradBuilder().build(builder, output)
        # Both KV gradients share a single dP calculation, even with Q frozen.
        grads = [(n.attrs["target"], n.work.flops) for n in builder.calls if n.op == "SparseGrad"]
        self.assertEqual(grads, [("kv", 2 * 2 * 5 + 4 * 2 * 3), ("compressed", 4 * 2 * 2)])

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

    def test_operators_do_not_import_architectures(self):
        # Use a fresh interpreter so earlier tests cannot mask reverse imports.
        code = """
from importlib import import_module
from pkgutil import iter_modules
import sys
from costmodel.model import operators

for module in iter_modules(operators.__path__, operators.__name__ + "."):
    import_module(module.name)
operators.default_registry().resolve("Linear")
if "costmodel.model.architectures" in sys.modules:
    raise RuntimeError("an operator module loaded model architectures")
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1], check=True,
        )
