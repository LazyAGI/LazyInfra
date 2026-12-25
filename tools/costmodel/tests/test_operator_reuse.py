"""Operator definitions are shared, call sites and their values are graph-local."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from costmodel.common.contracts import InputError, dumps, loads, snapshot_module
from costmodel.evaluation.exposure import composition
from costmodel.model.architectures import FlashModel, ProjectionModel
from costmodel.model.architectures.flash import H
from costmodel.model.builder import GradBuilder, GraphBuilder
from costmodel.model.graph import Extent, Module, ParameterRef, TensorSpec
from costmodel.model.operators import OpRegistry, default_registry
from costmodel.model.operators.embedding import engram_lookup
from costmodel.model.operators.linear import LinearOp
from costmodel.model.operators.vision import merge_patches, scatter_patches
from costmodel.prediction import CostModel, predict
from tests.test_traffic import f5


class OperatorReuseTests(unittest.TestCase):
    def setUp(self):
        self.env = f5()
        self.model = CostModel()

    def prepare(self, bundle):
        task = dict(self.env["task"], model=bundle)
        return self.model.prepare(task, self.env["hardware"], self.env["catalogs"])

    def register(self, *operators):
        catalog = self.env["catalogs"]
        for name in operators:
            catalog["layouts"].append(dict(id="layout-" + name, version=1, op=name))
            catalog["kernels"].append(dict(id=name, version=1, op=name, discrete=dict(slots=1)))

    def test_router_shape_drives_load_dispatch_and_search(self):
        class Sparse(Module):
            def build(self, b, inputs):
                tokens = inputs["update"].tokens
                scores = b.source("scores", TensorSpec((tokens, 4)))
                mask = b.source("mask", TensorSpec((tokens,), "bool", False))
                route = b.apply("Router", dict(scores=scores, mask=mask), dict(layer=0, choices=2))
                dispatch = dict(x=scores, ids=route["ids"], counts=route["counts"])
                packed = b.apply("Dispatch", dispatch, dict(rows=Extent("route.0"), layer=0))
                return b.apply("Combine", dict(x=packed["y"], gates=route["gates"], inverse=packed["inverse"]))

        bundle = loads(dumps(self.model.extract(Sparse(), loss="sum")))
        load = self.env["task"]["load"]
        del load["layers"]
        table = self.prepare(bundle).workload.sequences[0].updates[0].routes[0]
        self.assertEqual(table.histogram, (1, 1, 1, 1))
        self.assertEqual(table.rows[0].gates, (0.5, 0.5))
        load["layers"] = [0]
        row = dict(experts=[3, 0], gates=[0.25, 0.75], valid=True)
        load["routing"] = dict(mode="actual", rows=[row, row])
        self.register("Router", "RouterGrad", "Dispatch", "DispatchGrad",
                      "Combine", "ExpertGrad", "GateGrad", "GradSum")
        task = self.prepare(bundle)
        dispatch, = [node for node in task.graph.calls if node.op == "Dispatch"]
        self.assertEqual(dispatch.domain["rows"], (2, 0, 0, 2))
        plan, = self.model.optimize(task, {}, dict(candidates=1)).plans.values()
        self.assertEqual(plan.base.training["expert_map"][0], ((0, 1, 2, 3),))
        dynamic = dict(waves=[[dict(members=[0], quota=1)]], peaks=[[dict(F=1)]], work_terms=[dict(F=dict(routes=1))])
        base = self.model.compile(task, dynamic)
        self.assertEqual(base.training["visible"][0]["work"][0]["F"], 2*2)
        self.assertEqual(self.model.compile(task, dict(experts=8)).reason, "expert_count")
        for bad, reason in ((dict(gates=[1]), "gate"), (dict(experts=[1, 4]), "expert_selection")):
            load["routing"]["rows"] = [row, dict(row, **bad)]
            self.assertEqual(self.prepare(bundle).reason, reason)

    def test_composition_equivalence_and_attribution(self):
        a = predict(self.env, allow_static=True)
        group = dict(path="unit", nodes=[2], inputs={"x": [0, "value"]}, outputs={"y": [2, "y"]})
        self.env["task"]["model"] = dict(kind="F5", compositions=[group])
        b = predict(self.env, allow_static=True)
        self.assertEqual(replace(a.plan.base, task=b.plan.base.task, config=b.plan.base.config), b.plan.base)
        self.assertEqual(a.evaluation.records[0].endpoints, b.evaluation.records[0].endpoints)
        self.assertEqual(a.evaluation.capacity[0, "device"].peak, b.evaluation.capacity[0, "device"].peak)
        row = composition(b, "unit")
        self.assertEqual((row["work"].flops, row["work_ns"], row["union_ns"], row["elapsed_ns"]),
                         (180, 3, 3, 5))

    def test_nested_shared_branches_and_fusion_exports(self):
        class Project(Module):
            def build(self, b, inputs):
                weight = b.store.declare(ParameterRef(b.path, (5, 3), b.metadata["dtype"], shared="W"))
                return b.apply("Linear", dict(inputs, w=b.store.read(weight)), {"transpose_w": True})

        class Pair(Module):
            def build(self, b, inputs):
                op = Project()
                left, right = (b.compose(side, op, inputs)["y"] for side in ("left", "right"))
                return dict(y=b.apply("Add", dict(left=left, right=right))["y"], skip=left)

        class Net(Module):
            def build(self, b, inputs):
                x = b.source("X", TensorSpec((inputs["update"].tokens, 3), b.metadata["dtype"]))
                pair = b.compose("pair", Pair(), dict(x=x))
                return b.apply("Add", dict(left=pair["y"], right=pair["skip"]))

        bundle = loads(dumps(self.model.extract(Net(), loss="sum")))
        self.register("Add", "GradSum")

        base = self.model.compile(self.prepare(bundle), {})
        left, right = [t for t in base.ranks[0].instructions if t.id.operation == "Linear"]
        self.assertEqual(set(left.predecessors), set(right.predecessors))
        self.assertEqual(sum(k.operation == "Publish" for k in base.instructions), 1)
        groups = bundle.graph.metadata["compositions"]
        self.assertEqual(len(bundle.graph.contributions(groups["pair"]["parameters"]["W"])), 2)
        self.assertEqual(groups["pair"]["outputs"]["skip"], groups["pair.left"]["outputs"]["y"])
        fused = dict(id="combined", version=1, op="Add", covers=[3, 4, 5], equivalence="sum",
                     key=dict(precision="BF16", fusion=True))
        self.env["catalogs"]["kernels"].append(fused)
        choice = dict(implementations={5: ("combined", 1), 6: ("Add", 1)})
        for force, hide in (([], []), ([[4, "y"]], []), ([[3, "y"]], [[3, "y"]])):
            fused.update(force=force, hide=hide)
            self.assertEqual(self.model.compile(self.prepare(bundle), choice).reason, "hidden_output")
        fused.update(force=[[3, "y"]], hide=[])
        base = self.model.compile(self.prepare(bundle), choice)
        launch, = [t for t in base.instructions.values() if len(t.attrs.get("covered", ())) == 3]
        self.assertEqual(launch.cost.executedWork.flops, 120)
        self.assertEqual(launch.stages[0]["essential"][0]["BF16"], 120)
        self.assertEqual({k[0] for k, _ in launch.cost.outputs}, {3, 5})
        self.assertTrue(all(m in base.storage.bindings for m in launch.writes.values()))

    def test_unbound_shared_weight_and_gradient_contract(self):
        model = self.model
        layer = dict(width=3, weight="W")
        declaration = dict(kind="projection", layers=[layer, layer])
        bundle = loads(dumps(model.extract(declaration, loss="sum")))
        graph = bundle.graph
        self.assertEqual(graph.calls[0].outputs["value"].spec.shape[0].name, "tokens")
        weight, = [n.outputs["value"] for n in graph.calls if n.op == "Parameter"]
        self.assertEqual(len(graph.contributions(weight.value_id)), 2)
        self.assertFalse(any(n.phase == "update" for n in graph.calls))
        bound = self.prepare(bundle)
        self.assertEqual(sum(n.op == "Publish" for n in bound.graph.calls), 1)
        self.assertEqual(sum(n.op == "Aggregate" for n in bound.graph.calls), 1)
        with patch.object(LinearOp, "vjp", None):
            for gap in (model.extract(declaration), self.prepare(bundle)):
                self.assertEqual((gap.status, gap.reason), ("PENDING", "missing_semantics"))
                self.assertIn(".Linear.", gap.location)
        with self.assertRaises(InputError):
            replace(bundle, graph=replace(graph, gradients={}))
        self.assertEqual(model.extract(dict(declaration, hardware={})).status, "INVALID_INPUT")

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
        mix = FlashModel({}).blocks[0].mix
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
