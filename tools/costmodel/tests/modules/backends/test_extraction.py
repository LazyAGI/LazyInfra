"""Metadata-only extraction of small configurable nn.Module definitions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

from costmodel import native as n
from costmodel.compiler import partition
from costmodel.dsl import expand
from costmodel.ir import Mesh, trace
from tests.modules.backends import backend

PROJECTION = """from torch import nn

class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.proj(self.proj(x))
"""

RESIDUAL = """from torch import nn

class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.left = nn.Linear(width, width, bias=False)
        self.right = self.left

    def forward(self, x):
        return self.left(x) + self.right(x)
"""

# Handwritten equivalent of RESIDUAL, independent of source extraction.
SHARED_FLOW = """flow Net [x] -> [y] {
    [x] -> Linear<out:4,share:w> -> [a]
    [x] -> Linear<out:4,share:w> -> [b]
    [a,b] -> Add -> [y]
}"""


class ExtractionInputInterface(unittest.TestCase):
    def test_logical_ports_and_shared_weight_survive_serialization(self):
        model = trace(SHARED_FLOW, {"x": {"shape": ["T", 4]}}, symbols={"T": 3})
        graph = n.load(model.portable())
        self.assertEqual(graph.inputs, ["@x"])
        self.assertEqual(tuple(graph.spec(graph.outputs["y"]).shape), (3, 4))
        left, right, add = graph.nodes
        self.assertEqual(left.params["W"], right.params["W"])
        self.assertCountEqual(
            add.inputs.values(), [left.outputs["Y"], right.outputs["Y"]]
        )


class ExtractionReferenceBehavior(unittest.TestCase):
    def test_shared_branches_contribute_to_one_parameter_gradient(self):
        graph = trace(SHARED_FLOW, {"x": {"shape": ["T", 4]}}, symbols={"T": 3})
        self.assertEqual(len(graph.parameters), 1)
        ir = partition(graph, Mesh())
        self.assertCountEqual(
            ir.phases["p0/GradSum"].dependencies,
            [ir.phases[f"n{i}/Wgrad"].writes[0].ref for i in (0, 1)],
        )


class ExtractionReferenceBoundary(unittest.TestCase):
    def test_incompatible_shape_cannot_reuse_the_weight_identity(self):
        broken = SHARED_FLOW.replace("out:4", "out:8", 1)
        with self.assertRaisesRegex(ValueError, "shared parameter conflict"):
            trace(broken, {"x": {"shape": [2, 4]}})


class ExtractionCase(unittest.TestCase):
    def setUp(self):
        self.backend = backend("EXTRACTION")
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "net.py"
        self.path.write_text(PROJECTION, encoding="utf-8")

    def check_chain(self, flow, width, depth):
        graph = trace(flow, {"x": {"shape": [2, width]}})
        self.assertEqual([node.op for node in graph.nodes], ["Linear"] * depth)
        self.assertEqual(len({node.path for node in graph.nodes}), depth)
        self.assertEqual(len(graph.parameters), 1)
        self.assertEqual(tuple(graph.parameters[0].spec.shape), (width, width))
        previous = "@x"
        for node in graph.nodes:
            self.assertEqual(node.inputs["X"], previous)
            self.assertEqual(node.params["W"], graph.nodes[0].params["W"])
            self.assertFalse(node.args["bias"])
            previous = node.outputs["Y"]
        self.assertEqual(list(graph.outputs.values()), [previous])


class ExtractionInterface(ExtractionCase):
    def test_source_and_read_only_structure_produce_parseable_flow(self):
        flow = self.backend.extract(self.path, MappingProxyType({"width": 4}))
        self.assertIsInstance(flow, str)
        program = expand(flow, {})
        self.assertEqual(program["inputs"], ["@x"])
        self.assertEqual(len(program["outputs"]), 1)
        self.check_chain(flow, width=4, depth=2)
        self.assertEqual(self.path.read_text(encoding="utf-8"), PROJECTION)

    def test_one_flow_accepts_multiple_symbolic_sequence_lengths(self):
        flow = self.backend.extract(self.path, {"width": 4})
        for length in (1, 17):
            graph = trace(flow, {"x": {"shape": ["T", 4]}}, symbols={"T": length})
            (output,) = graph.outputs.values()
            self.assertEqual(tuple(graph.spec(output).shape), (length, 4))
            self.assertEqual(graph.stats["partition"]["calls"], 0)


class ExtractionBehavior(ExtractionCase):
    def test_projection_uses_structure_and_preserves_shared_ownership(self):
        for width in (4, 16, 4):
            flow = self.backend.extract(self.path, {"width": width})
            self.check_chain(flow, width, depth=2)

    def test_residual_fanout_distinguishes_tied_and_equal_shaped_weights(self):
        for tied in (True, False):
            with self.subTest(tied=tied):
                source = (
                    RESIDUAL
                    if tied
                    else RESIDUAL.replace(
                        "self.right = self.left",
                        "self.right = nn.Linear(width, width, bias=False)",
                    )
                )
                self.path.write_text(source, encoding="utf-8")
                flow = self.backend.extract(self.path, {"width": 4})
                graph = trace(flow, {"x": {"shape": [2, 4]}})
                left, right, add = graph.nodes
                self.assertEqual(
                    (left.op, right.op, add.op), ("Linear", "Linear", "Add")
                )
                self.assertEqual([left.inputs["X"], right.inputs["X"]], ["@x", "@x"])
                self.assertEqual(left.params["W"] == right.params["W"], tied)
                self.assertEqual(len(graph.parameters), 1 if tied else 2)
                self.assertCountEqual(
                    add.inputs.values(), [left.outputs["Y"], right.outputs["Y"]]
                )
                self.assertEqual(list(graph.outputs.values()), [add.outputs["Y"]])

    def test_changing_depth_changes_call_count_but_keeps_one_owner(self):
        source = """from torch import nn

class Net(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.depth = depth
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        for _ in range(self.depth):
            x = self.proj(x)
        return x
"""
        self.path.write_text(source, encoding="utf-8")
        for depth in (1, 3):
            flow = self.backend.extract(self.path, {"width": 4, "depth": depth})
            self.check_chain(flow, width=4, depth=depth)


class ExtractionBoundary(ExtractionCase):
    def test_missing_file_is_reported(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.backend.extract(self.path.with_name("missing.py"), {"width": 4})

    def test_missing_and_nonpositive_width_fail_before_publishing_flow(self):
        for structure in ({}, {"width": 0}, {"width": -1}):
            with (
                self.subTest(structure=structure),
                self.assertRaises((TypeError, ValueError)),
            ):
                self.backend.extract(self.path, structure)

    def test_corrected_source_at_same_path_can_be_retried(self):
        self.path.write_text("class Net(", encoding="utf-8")
        with self.assertRaises((SyntaxError, ValueError)):
            self.backend.extract(self.path, {"width": 4})
        self.path.write_text(PROJECTION, encoding="utf-8")
        flow = self.backend.extract(self.path, {"width": 4})
        self.check_chain(flow, width=4, depth=2)

    def test_data_dependent_control_flow_cannot_choose_a_sample_branch(self):
        source = PROJECTION.replace(
            "return self.proj(self.proj(x))",
            "return self.proj(x) if x.sum().item() > 0 else x",
        )
        self.path.write_text(source, encoding="utf-8")
        with self.assertRaises((ValueError, NotImplementedError)):
            self.backend.extract(self.path, {"width": 4})
