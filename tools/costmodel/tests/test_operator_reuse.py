"""Operator definitions are shared, call sites and their values are graph-local."""
from dataclasses import replace
from pathlib import Path
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from costmodel.common.contracts import Incompatible, InputError, dumps, loads, snapshot_module
from costmodel.evaluation.exposure import composition
from costmodel.hardware.hardware import HardwareModel
from costmodel.model.graph import Extent, TensorSpec
from costmodel.model.model import ModelAnalyzer, ModelBundle, publish
from costmodel.model.operators import OpRegistry, default_registry
from costmodel.prediction import CostModel, predict
from tests import config
from tests.test_traffic import f5, two_devices


class ModelCase(unittest.TestCase):
    def setUp(self):
        self.env = f5()
        self.model = CostModel()

    def prepare(self, bundle, **bindings):
        task = dict(self.env["task"], model=bundle, **bindings)
        return self.model.prepare(task, self.env["hardware"], self.env["catalogs"])

    def register(self, *operators, **layout):
        catalog = self.env["catalogs"]
        for name in operators:
            catalog["layouts"].append(dict(id="layout-" + name, version=1, op=name, **layout))
            catalog["kernels"].append(dict(id=name, version=1, op=name, discrete=dict(slots=1)))

    def captured(self, bundle, *, pair=False):
        task, catalog = self.env["task"], self.env["catalogs"]
        del task["model"]
        if pair:
            two_devices(self.env)
            task["global_batch"] = 2
            capacities = HardwareModel.build(self.env["hardware"]).capacities
            service = dict(key=dict(device="g0", transport="dma"), discrete=dict(engines="D2H"),
                           resources=["wire"], peaks=capacities)
            catalog["exchanges"] = [dict(id="ring", version=1, service=service, count_bytes=0)]
        self.register(*sorted({n.op for n in bundle.graph.calls if n.op.startswith("aten.")}), expert=pair)
        catalog["performance"] = dict(version="v1", mode="theory")
        for rule in catalog["kernels"]:
            rule["stages"] = [dict(totals={"g0.BF16": 60}, peaks={"g0.BF16": 1000}, effective={"g0.BF16": 60})]
        return task

    def checked_prediction(self, bundle, **config):
        result = self.model.predict(bundle, config, self.env, dict(window="drain", budget=dict(candidates=1)))
        self.assertEqual(result.status, "ESTIMATED")
        replay = self.model.replay(result.prepared, result.plan.base, result.plan.schedule)
        self.assertEqual(replay, result.evaluation)
        return result


class OperatorReuseTests(ModelCase):
    def test_format_sizes_and_task_limits(self):
        from costmodel.common.encoding import align, byte_size

        for unit in (True, 1.5):
            with self.assertRaises(ValueError):
                align(5, unit)
        for fmt in (dict(index=-1), dict(bits=1.5), dict(pad="false"), dict(group=True)):
            with self.assertRaises(ValueError):
                byte_size((2, 3), "BF16", fmt)
        self.assertEqual(byte_size((2, 0), "BF16"), 0)
        for limits in (dict(events=2**64), dict(event=1)):
            self.assertEqual(self.prepare("F5", conditions=dict(limits=limits)).status, "INVALID_INPUT")
        self.assertEqual(self.prepare("F5", conditions=dict(step=dict(time_ns=1))).reason, "training_time")
        self.env["catalogs"]["kernels"][0]["op"] = ["Linear", True]
        self.assertEqual(self.prepare("F5").reason, "op_key")

    def test_library_signatures_keep_d01_types(self):
        original = self.model.load("F5")
        projection = dict(kind="projection", layers=[dict(width=5, transpose=True)])
        self.assertIn("model", self.model.load(projection).structure)
        for invalid in (1, 1.0):
            projection["layers"][0]["transpose"] = invalid
            self.assertEqual(self.model.load(projection).reason, "missing_bundle")

        def variant(mode, loss="sum", inputs=()):
            spec = dict(original.structure, model=dict(kind="typed", mode=[mode]), loss=loss, inputs=inputs)
            return ModelBundle.seal("typed", "v1", original.graph, spec, original.coverage, self.model.registry)

        with TemporaryDirectory() as directory, patch("costmodel.model.model.LIBRARY", Path(directory)):
            bundles = [variant(value) for value in (True, 1, 1.0)]
            publish(bundles, Path(directory))
            self.assertEqual(self.model.load(dict(name="typed")).reason, "ambiguous_version")
            for mode, bundle in zip((True, 1, 1.0), bundles):
                match = self.model.load(dict(mode=(mode,), kind="typed", version="v1"))
                self.assertEqual(match.fingerprint, bundle.fingerprint)
            typed = variant(True, dict(sum=True), (True,))
            publish([typed], Path(directory), defaults=dict(kind="typed", mode=[True]))
            self.assertEqual(self.model.load("typed").fingerprint, typed.fingerprint)
            self.assertEqual(self.model.load("typed", loss=dict(sum=1)).reason, "missing_bundle")
            self.assertEqual(self.model.load("typed", tensors=[1]).reason, "missing_bundle")
            self.assertEqual(self.model.load(typed, tensors=[1]).reason, "signature")
            path = Path(directory, "typed", "v1", "manifest.json")
            manifest = json.loads(path.read_text())
            entry, = manifest["variants"]
            entry["root"] = float(entry["root"])
            path.write_text(json.dumps(manifest))
            self.assertEqual(self.model.load("typed").reason, "reference")
            publish([typed, typed], Path(directory))
            self.assertEqual(self.model.load(dict(name="typed")).reason, "ambiguous_version")

    def test_reduction_tracks_declared_axis_and_consumer(self):
        from costmodel.model.builder import GraphBuilder
        from costmodel.model.model import row_reductions

        for role in ("tokens", "supervised"):
            for axis in (-2, -1, 0, 1):
                graph = GraphBuilder()
                x = graph.source("x", TensorSpec((4, 4)))
                graph.metadata["row_axes"] = {x.value_id: (0, role)}
                y = graph.append("Reduce", {"x": x}, {"axis": axis}, {"y": TensorSpec((4,))},
                                 traits=dict(reduce_axis=True))["y"]
                if axis % 2:
                    graph.metadata["row_axes"][y.value_id] = (0, role)
                self.assertEqual(row_reductions(graph.freeze()), ({}, {}, set()))
                graph.append("Copy", {"x": y}, {}, {"y": y.spec})
                expected = {} if axis % 2 else {y.value_id: role}
                self.assertEqual(row_reductions(graph.freeze()), (expected, {}, set()))

        # The native joint gradient sum is already consumed by Aggregate.
        nested = self.prepare(self.model.load("nested"))
        self.assertEqual(row_reductions(nested.graph), ({}, {}, set()))

    def test_legacy_prepared_task_requires_rebinding(self):
        from costmodel.planning.executable import PlanCompiler
        from costmodel.planning.layout import LayoutPlanner
        from costmodel.search.search import SearchSession

        prediction = predict(self.env, allow_static=True)
        fresh = loads(dumps(prediction.prepared))
        self.assertEqual(fresh.schema, "D03.v2")
        base, schedule = prediction.plan.base, prediction.plan.schedule
        self.assertEqual(self.model.replay(fresh, base, schedule), prediction.evaluation)
        wire = json.loads(dumps(fresh))
        wire[1][2] = [pair for pair in wire[1][2] if pair[0] != "schema"]
        for old in (loads(dumps(replace(fresh, schema="D03.v1"))), loads(json.dumps(wire))):
            evaluation = self.model.replay(old, base, schedule)
            self.assertIsNone(evaluation.step_ns)
            issue, = evaluation.reasons
            compiler = PlanCompiler(old)
            with self.assertRaises(Incompatible) as rejected:
                SearchSession(old)
            for failure in (self.model.compile(old, {}), self.model.optimize(old), issue,
                            compiler.preview(old.graph, {}), compiler.lower(old.graph, {}),
                            compiler.bind(base, schedule), rejected.exception.failure):
                self.assertEqual((failure.status, failure.reason, failure.actual, failure.required),
                                 ("REJECTED", "version", "D03.v1", "prepare"))

        metadata = dict(fresh.graph.metadata)
        del metadata["row_axes"]
        missing = replace(fresh.graph, metadata=metadata)
        for graph in (missing, replace(fresh.graph, attempts={(0, 1): missing})):
            with self.assertRaises(Incompatible) as rejected:
                LayoutPlanner(fresh.catalog, fresh.workload).partition(graph, {})
            issue = rejected.exception.failure
            self.assertEqual((issue.reason, issue.location, issue.required),
                             ("version", "graph.row_axes", "prepare"))

    def test_routed_rows(self):
        bundle = self.model.load("routed-rows")
        task = self.captured(bundle, pair=True)
        load = task["load"]
        task["length"] = load["length"] = 4
        load["layers"] = [0]
        left = dict(capacity=4, documents=[[0, 4]], labels=[[0, 1, 1]])
        packs = load["sequences"][0]["updates"][0]["packs"]
        for ids, expected in (([0, 0, 1, 1]*2, (4, 4)), ([0]*8, (8, 0)), ([0]*4, (2, 0)), ([0, 0, 1, 1], (2, 2))):
            limited = len(ids) == 4
            packs[:] = [left, dict(capacity=4) if limited else left]
            route = load["routing"] = dict(mode="actual", rows=[dict(experts=[i], gates=[1], valid=True) for i in ids])
            if limited:
                route.update(capacity=2, overflow="drop")
            owners = ((), (0, 1)) if limited else ((0,), (1,))
            base = self.checked_prediction(bundle, D=2, E=2, expert_map={0: owners}).plan.base
            pattern, = base.training["patterns"]
            self.assertEqual(max(pattern.statistics["rows"].values()), sum(expected) if limited else max(expected))
            self.assertEqual(tuple(i for rows in base.training["expert_rows"].values() for i in rows), expected)
            self.assertEqual(pattern.inverse, {
                (i, 0): (i // 4, 1 if limited else e, e, ids[:i].count(e))
                for i, e in enumerate(ids) if ids[:i].count(e) < expected[e]})
            for key, launch in base.instructions.items():
                if key.operation in ("aten.relu.default", "aten.threshold_backward.default"):
                    rows = sum(base.training["expert_rows"][0, 0, key.rank])
                    self.assertEqual([v.shape for v in launch.cost.outputs.values()], [(rows, 8)])
                    self.assertEqual(sum(launch.cost.effectiveWork.counts.values()), rows*8)
            sizes = {c.request.purpose: sum(m.payload for m in c.messages) for c in base.exchanges.calls}
            for purpose in ("dispatch", "y", "dy", "dx"):
                self.assertEqual(sizes[purpose], sum(expected)*16 if limited else 64)

    def test_router_shape_drives_load_dispatch_and_search(self):
        bundle = loads(dumps(self.model.load("sparse")))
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
        load["routing"].update(rows=[row,row], capacity=1, overflow="drop")
        self.assertEqual(self.prepare(bundle).reason, "route_overflow")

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
        bundle = loads(dumps(self.model.load("nested")))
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
        registry = default_registry()
        missing = CostModel(OpRegistry({k: v for k, v in registry.definitions.items() if k[0] != "Linear"}))
        for gap in (missing.load(declaration), missing.prepare(dict(self.env["task"], model=bundle),
                                                              self.env["hardware"], self.env["catalogs"])):
            self.assertEqual((gap.status, gap.reason), ("PENDING", "missing_semantics"))
            self.assertIn("Linear", gap.location)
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
        bundle = self.model.load("feature-merge")
        graph = bundle.graph
        output, = [node.outputs["y"] for node in graph.calls if node.op == "Add"]
        self.assertEqual(output.spec.shape, (5, 4))

        # The first reference to each occupied row needs no addition.
        counts = [(n.attrs["kind"], n.domain["nonempty"], n.work.counts["add"])
                  for n in graph.calls if n.op == "Segment"]
        self.assertEqual(counts, [
            ("ngram", 2, (4 - 2) * 4),
            ("patch_merge", 3, (6 - 3) * 4),
            ("patch_positions", 3, 0),
        ])

    def test_compressed_attention_with_frozen_query(self):
        graph = self.prepare(self.model.load("frozen-query")).graph
        attention, = [n for n in graph.calls if n.op == "SparseAttention"]
        self.assertEqual(attention.outputs["y"].spec.shape, (2, 4))
        self.assertFalse(attention.inputs["q"].spec.differentiable)
        self.assertEqual(attention.work.flops, 4 * 2 * 5)
        # Both KV gradients share a single dP calculation, even with Q frozen.
        grads = [(n.attrs["target"], n.work.flops) for n in graph.calls if n.op == "SparseGrad"]
        self.assertEqual(grads, [("kv", 2 * 2 * 5 + 4 * 2 * 3), ("compressed", 4 * 2 * 2)])

    def test_projection_and_flash_share_linear_definition(self):
        with patch.dict(os.environ):
            os.environ.pop("COSTMODEL_MODEL_PATH", None)
            flash = self.model.load("flash").graph
            self.assertEqual(self.model.load("DeepSeek-V4.1-Flash").graph.fingerprint, flash.fingerprint)
            self.assertEqual(self.model.load("F5").reason, "missing_bundle")
        width = 4 * flash.metadata["structure"]["hidden_size"]
        package = self.model.load(dict(kind="projection", width=width, layers=[dict(width=24)]))
        first, = [c for c in package.graph.calls if c.op == "Linear"]
        second, = [c for c in flash.calls if c.module == "layer.0.mix" and c.op == "Linear"]
        self.assertIs(self.model.registry.resolve(first.key), self.model.registry.resolve(second.key))
        self.assertEqual(first.module, "projection.0")
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(first.inputs["w"].spec.shape, second.inputs["w"].spec.shape)
        self.assertNotEqual(first.inputs["w"].value_id, second.inputs["w"].value_id)
        self.assertNotEqual(first.outputs["y"].value_id, second.outputs["y"].value_id)
        self.assertEqual(first.work, second.work)
        self.assertEqual(self.prepare(package).graph.effective_flops, 6 * 2 * width * 24)

    def test_operators_do_not_import_architectures(self):
        # Use a fresh interpreter so earlier tests cannot mask reverse imports.
        code = """
import importlib, pkgutil, sys
from costmodel.model import operators
for module in pkgutil.iter_modules(operators.__path__, operators.__name__ + "."):
    importlib.import_module(module.name)
operators.default_registry().resolve("Linear")
assert not {"costmodel.model.architectures", "torch"} & sys.modules.keys()
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)


def synthetic():
    import torch
    from torch import nn

    class Stack(nn.Module):
        model_name = "synthetic-projection-64"

        def __init__(self):
            super().__init__()
            self.projection = nn.ModuleList()
            self.partitions = []
            for layer in range(64):
                experts = 16 if layer in (0, 32) else 1
                paths = [nn.Linear(128, 128, bias=False) for _ in range(experts)]
                self.projection.append(nn.ModuleList(paths) if experts > 1 else paths[0])
                route = None
                if experts > 1:
                    route = dict(index=1, inverse=2, topk=1, experts=experts, capacity=16384,
                                 order="source", padding=0, overflow="none", merge="permutation")
                projections = [dict(owner=f"projection.{layer}.{i}.weight" if route else f"projection.{layer}.weight",
                                    expert=i if route else None, role="projection") for i in range(experts)]
                self.partitions.append(dict(layer=layer, rows=262144, projections=projections, route=route))

        def forward(self, x, index, inverse):
            for group in self.projection:
                if isinstance(group, nn.ModuleList):
                    blocks = x.index_select(0, index).chunk(len(group))
                    result = torch.cat([layer(block) for layer, block in zip(group, blocks)])
                    x = result.index_select(0, inverse)
                else:
                    x = group(x)
            return (x.sum(),)

    return Stack()


def scale_bundle():
    ids = TensorSpec((262144,), "int64", False)
    return ModelAnalyzer().extract(synthetic, "sum", (TensorSpec((262144, 128), "FP32"), ids, ids))


def routed_bundle():
    import torch

    class Routed(torch.nn.Module):
        model_name = "routed-rows"
        shape_ranges = {"tokens": (2, 8), "accepted.0": (2, 8)}
        routing = dict(layers={0: (2, 1)}, overflow="drop", order="position/slot", padding=0,
                       merge="sum", inverse="slot", ports={
                           "index_select": (0, "expert_input", ("x", "ids")),
                           "relu": (0, "expert", ("x",)),
                           "index_add": (0, "weighted_output", ("base", "ids", "x")),
                           "index_select_1": (0, "expert_gradient", ("dy", "ids")),
                           "threshold_backward": (0, "expert", ("dy", "x")),
                           "index_add_1": (0, "token_gradient", ("base", "ids", "dy"))})

        def forward(self, x, slots):
            y = x.index_select(0, slots).relu()
            return (x.new_zeros(x.shape).index_add(0, slots, y).sum(),)

    inputs = TensorSpec((Extent("tokens"), 8)), TensorSpec((Extent("accepted.0"),), "int64", False)
    return ModelAnalyzer().extract(Routed, "sum", inputs)


@unittest.skipUnless(find_spec("torch"), "optional offline intake")
class CaptureTests(ModelCase):
    def test_shared_partition_role_and_dtype(self):
        import torch
        from costmodel.planning.layout import row_layouts

        class Shared(torch.nn.Linear):
            def __init__(self):
                super().__init__(2, 2, bias=False, dtype=torch.float64)
                self.weight.requires_grad_(False)
                self.partitions = [dict(layer=0, route=None, projections=[dict(owner="weight", role="shared")])]

            def forward(self, x):
                return (super().forward(super().forward(x)).sum(),)

        bundle = self.model.extract(Shared, tensors=[TensorSpec((3, 2), "FP64")], loss="sum")
        self.assertEqual(bundle.graph.parameters["weight"].dtype, "FP64")
        layout = row_layouts(bundle.graph, 1)
        self.assertEqual([layout[n.id.index]["service"] for n in bundle.graph.calls
                          if n.traits.get("partition")], ["shared"] * 4)

    def _projection_loss(self, loss, *, d=1, c=1, waves=1, dx=True):
        import torch

        class Projection(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                y = super().forward(x)
                return (loss(y, y.sum(), self.weight),)

        self.env = f5()
        inputs = [TensorSpec((4, 3), differentiable=dx)]
        bundle = self.model.extract(Projection, loss="sum", tensors=inputs)
        task = self.captured(bundle, pair=d*c > 1)
        task["global_batch"] = d*waves
        rows = 4 // (d*waves)
        task["length"] = task["load"]["length"] = rows
        packs = task["load"]["sequences"][0]["updates"][0]["packs"]
        packs[:] = [dict(packs[0], sample=str(i), capacity=rows, documents=[[0, rows]],
                         labels=[[j, 1, 1] for j in range(rows)]) for i in range(d*waves)]
        return loads(dumps(bundle)), dict(D=d, C=c, M=waves, gradients=dict(dtype="FP32"))

    def test_partial_sum_consumers(self):
        cases = (
            (lambda y, s, w: s*s, ["forward"]),
            (lambda y, s, w: (y*s).sum(), ["forward", "backward"]),
            (lambda y, s, w: (y*y).sum(), []),
            (lambda y, s, w: s + y.relu().sum(), []),
            (lambda y, s, w: sum(t.sum().relu() for t in y.split(2, 1)), ["forward"]*3),
            (lambda y, s, w: ((s + y.relu().sum()).relu()*y).sum(), ["forward"]*2 + ["backward"]),
        )
        for loss, phases in cases:
            for dims in (dict(c=2), dict(d=2)):
                with self.subTest(line=loss.__code__.co_firstlineno, dims=dims):
                    bundle, config = self._projection_loss(loss, **dims)
                    prediction = self.checked_prediction(bundle, **config)
                    graph, base = prediction.prepared.graph, prediction.plan.base
                    sums = [call for call in base.exchanges.calls if call.request.attributes.get("row_sum")]
                    self.assertEqual(len(sums), len(phases))
                    readers = {m for launch in base.instructions.values() if launch.attrs.get("local")
                               for m in launch.reads.values()}
                    observed = []
                    for call in sums:
                        self.assertEqual(call.request.kind, "AllReduce")
                        self.assertEqual([m.payload for m in call.messages], [2, 2])
                        self.assertTrue(set(call.request.outputs) <= readers)
                        self.assertEqual({m.shard.rank for m in call.request.inputs}, {0, 1})
                        source, = {m.shard.version.value for m in call.request.inputs}
                        observed.append(graph.producer(source).phase)
                    self.assertCountEqual(observed, phases)

    def test_partial_sum_wave_accumulation(self):
        bundle, config = self._projection_loss(lambda y, s, w: (y*s).sum(), c=2, waves=2)
        missing = self.model.compile(self.prepare(bundle), config)
        self.assertEqual((missing.status, missing.reason), ("PENDING", "missing_implementation"))
        self.assertIn("Accumulate", str(missing.location))
        for rank in (0, 1):
            resource = f"g{rank}.BF16"
            service = dict(key=dict(device=f"g{rank}"), discrete=dict(slots=1), resources=[resource],
                           peaks={resource: 1000}, effective={resource: 60})
            self.env["catalogs"]["exchanges"].append(dict(
                id=f"local{rank}", version=1, kinds=["Accumulate"], match=dict(members=[rank]), service=service))
        base = self.checked_prediction(bundle, **config).plan.base
        requests = [call.request for call in base.exchanges.calls if call.request.attributes.get("row_sum")]
        self.assertCountEqual([r.kind for r in requests], ["AllReduce"]*2 + ["Accumulate"]*4)
        for req in requests:
            if req.kind == "Accumulate":
                self.assertEqual({m.shard.version.positions[0] for m in req.inputs}, {0, 1})
            else:
                self.assertEqual([m.purpose for m in req.inputs], ["accumulate", "accumulate"])

    def test_static_terms_are_counted_once(self):
        for loss, dx, terms in ((lambda y, s, w: s + w.sum(), True, 2),
                                (lambda y, s, w: s*w.sum(), True, 1),
                                (lambda y, s, w: s.detach() + w.sum(), False, 1)):
            with self.subTest(dx=dx, terms=terms):
                bundle, config = self._projection_loss(loss, d=2, dx=dx)
                base = self.checked_prediction(bundle, **config).plan.base
                masked = [k.rank for k, launch in base.instructions.items() if k.operation == "aten.add.Tensor"
                          and launch.stages[0]["key"].get("alpha") == 0]
                self.assertEqual(masked, [1]*terms)
                requests = [x.request for x in base.exchanges.calls if x.request.kind == "ReduceScatter"]
                self.assertEqual(len(requests), 2 if dx else 0)

    def test_partial_sum_unknown_axis_rules(self):
        for loss, reason in ((lambda y, s, w: sum(t.sum() for t in y.split(2, 0)), "row_layout"),
                             (lambda y, s, w: y.sum(dim=0).relu().sum(), "missing_work")):
            bundle, config = self._projection_loss(loss, d=2)
            issue = self.model.compile(self.prepare(bundle), config)
            self.assertEqual((issue.status, issue.reason), ("PENDING", reason))

    def test_scaled_add_and_indexed_source_work(self):
        import torch

        class Scaled(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x, index):
                y = super().forward(x)
                z = torch.add(y.relu(), y.detach(), alpha=alpha)
                return (torch.index_add(z, 0, index, y.detach()[:1], alpha=alpha).sum(),)

        inputs = [TensorSpec((2, 3)), TensorSpec((1,), "int64", False)]
        for alpha in (1, -1, 3.5):
            with self.subTest(alpha=alpha):
                self.env = f5()
                bundle = self.model.extract(Scaled, loss="sum", tensors=inputs)
                self.captured(bundle)
                for rule in self.env["catalogs"]["kernels"]:
                    if rule["op"] in ("aten.add.Tensor", "aten.index_add.default"):
                        rule["key"] = dict(alpha=9)
                        rule["stages"][0]["key"] = dict(alpha=7)
                result = self.checked_prediction(loads(dumps(bundle)))
                launches = {k.operation: v for k, v in result.plan.base.instructions.items()}
                for op, size in (("aten.add.Tensor", 10), ("aten.index_add.default", 5)):
                    node, = [n for n in bundle.graph.calls if n.op == op]
                    counts = {"add": size}
                    if op == "aten.index_add.default":
                        counts["scatter"] = size
                    if alpha != 1:
                        counts["mul"] = size
                    launch = launches[op]
                    self.assertEqual(node.attrs.get("alpha", 1), alpha)
                    self.assertEqual(launch.stages[0]["key"].get("alpha", 1), alpha)
                    for work in (node.work, launch.cost.effectiveWork, launch.cost.executedWork):
                        self.assertEqual(work.counts, counts)
                        self.assertEqual(work.flops, 2 * counts.get("mul", 0))
        # A rule that ignores the scalar must fail the independent FX check.
        operation = type(self.model.registry.resolve("aten.add.Tensor"))
        work = operation.work
        with patch.object(operation, "work", lambda op, d, a: work(op, d, dict(a, alpha=1))):
            self.assertEqual(self.model.extract(Scaled, loss="sum", tensors=inputs).reason, "work")

    def test_fixed_input_axes_and_reshape_boundary(self):
        import torch

        class Reshape(torch.nn.Module):
            def forward(self, x):
                return (x.t().view(shape).sum(),)

        inputs = [TensorSpec((6, 4), axes=("feature", "tokens"))]
        shape = (4, 2, 3)
        bundle = self.model.extract(Reshape, loss="sum", tensors=inputs)
        self.assertEqual(bundle.structure["symbols"]["tokens"], (4, 4))
        task = self.captured(bundle, pair=True)
        packs = task["load"]["sequences"][0]["updates"][0]["packs"]
        packs.append(dict(packs[0], sample="right"))
        graph = self.prepare(bundle).graph
        rows = graph.metadata["row_axes"]
        for node in graph.calls:
            if node.op in ("Input", "aten.t.default", "aten.view.default", "aten.expand.default"):
                output = node.outputs.entries[0][1]
                axis = 1 if output.spec.shape == (6, 4) else 0
                self.assertEqual(rows[output.value_id], (axis, "tokens"))
        self.assertNotIn("row_gaps", graph.metadata)

        class Flatten(torch.nn.Module):
            def forward(self, x):
                return (x.view(8, 3).sum(),)

        bundle = self.model.extract(Flatten, loss="sum", tensors=[TensorSpec((4, 6))])
        failure = self.model.compile(self.prepare(bundle), dict(D=2))
        self.assertEqual((failure.status, failure.reason), ("PENDING", "row_layout"))

    def test_joint_projection_origins_and_transposed_contributions(self):
        import torch

        class Branches(torch.nn.Module):
            shape_ranges = {"tokens": (2, 100)}
            shape = (3, 5)

            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty(self.shape, dtype=torch.bfloat16))

            def forward(self, x):
                return ((x @ self.w).sum() + (x @ self.w).relu().sum(),)

        class Scaled(Branches):
            def forward(self, x):
                return ((x @ self.w).sum() + ((x @ self.w) * 2).sum(),)

        class SharedView(Branches):
            shape = (5, 3)

            def forward(self, x):
                w = self.w.T
                return ((x @ w).sum() + (x @ w).relu().sum() + w.sum(),)

        class Mixed(Branches):
            def forward(self, x):
                return ((x @ self.w).sum() + self.w.t().sum() + self.w.sum(),)

        class Tied(Branches):
            def forward(self, x):
                return ((x @ self.w @ self.w.transpose(-2, -1) @ self.w).sum(),)

        class Strided(Branches):
            shape = (2, 5)

            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty((5, 2), dtype=torch.bfloat16).t())

            def forward(self, x):
                return ((x.t() @ self.w).sum(),)

        def leaves(graph, value):
            node = graph.producer(value.value_id)
            if node.op == "aten.add.Tensor":
                for _, operand in node.inputs.items():
                    yield from leaves(graph, operand)
            else:
                yield value

        def check_graph(graph, factory, count):
            weight, = [key for key in graph.gradients if graph.values[key].spec.parameter]
            parts = graph.contributions(weight)
            self.assertEqual([c.gradient for c in parts], list(leaves(graph, graph.gradients[weight])))
            self.assertTrue(all(c.gradient.spec.shape == factory.shape for c in parts))
            projections = [n for n in graph.calls if n.op == "Linear"]
            self.assertEqual(len(projections), count)
            self.assertCountEqual([c.node for c in parts if c.port.name == "w"], [n.id for n in projections])
            for node in graph.calls:
                if node.op == "aten.t.default":
                    self.assertEqual(node.outputs["out0"].spec.shape, node.inputs["arg0"].spec.shape[::-1])
            for index, projection in enumerate(projections):
                dx, = [n for n in graph.calls if n.op == "LinearDX" and n.forward == projection.id]
                dw, = [n for n in graph.calls if n.op == "LinearDW" and n.forward == projection.id]
                self.assertEqual(dx.inputs["dy"], dw.inputs["dy"])
                self.assertEqual(dx.inputs["w"].value_id, weight)
                self.assertEqual(dw.inputs["x"], projection.inputs["x"])
                self.assertEqual(dw.outputs["grad"].spec.shape, factory.shape)
                self.assertEqual(dx.outputs["grad"].spec.shape, projection.inputs["x"].spec.shape)
                self.assertIn((projection.id, dw.outputs["grad"]), [(c.node, c.gradient) for c in parts])
                upstream = graph.producer(dx.inputs["dy"].value_id)
                if factory is Tied and index < 2:
                    self.assertEqual(upstream.forward, projections[index + 1].id)
                elif index == 1:
                    forward, backward = ("aten.mul.Tensor", "aten.mul.Tensor") if factory is Scaled else (
                        "aten.relu.default", "aten.threshold_backward.default")
                    branch, = [n for n in graph.calls if n.op == forward and n.phase == "forward"]
                    self.assertEqual(branch.inputs["arg0"], projection.outputs["y"])
                    self.assertEqual(upstream.op, backward)
                else:
                    self.assertEqual(upstream.op, "aten.expand.default")
            if factory in (Mixed, SharedView):
                extra = [graph.producer(c.gradient.value_id).op for c in parts if c.port.name == "grad"]
                self.assertIn("aten.t.default", extra)

        cases = ((Branches, 2), (Scaled, 2), (SharedView, 2), (Mixed, 1), (Tied, 3), (Strided, 1))
        for factory, count in cases:
            with self.subTest(factory=factory):
                self.env = f5()
                rows = 2 if factory is Strided else Extent("tokens")
                bundle = self.model.extract(factory, loss="sum", tensors=[TensorSpec((rows, 3))])
                self.captured(bundle)
                result = self.checked_prediction(bundle)
                for graph in (bundle.graph, result.prepared.graph):
                    check_graph(graph, factory, count)
                instructions = [key.operation for key in result.plan.base.instructions]
                for op in ("Linear", "LinearDX", "LinearDW"):
                    self.assertEqual(instructions.count(op), count)
                self.assertEqual(instructions.count("Elementwise"), 1)

    def test_projection_requires_proven_joint_source(self):
        import torch
        from costmodel.model import torch_capture

        class Pair(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                return (super().forward(x).sum() + super().forward(x).relu().sum(),)

        export = torch_capture._export

        def corrupt(*args):
            joint, signature = export(*args)
            matrices = joint.graph.find_nodes(op="call_function", target=torch.ops.aten.mm.default)
            first, second, derivative, *_ = matrices
            if missing:
                derivative.meta["custom"].pop("joint_seq")
            else:
                first.meta["custom"] = second.meta["custom"]
            return joint, signature

        with patch.object(torch_capture, "_export", corrupt):
            for missing, reason in ((True, "missing_semantics"), (False, "ambiguous_gradient")):
                failure = self.model.extract(Pair, loss="sum", tensors=[TensorSpec((2, 3))])
                self.assertEqual(failure.reason, reason)
                self.assertRegex(failure.location, r"^capture\.mm_\d+\.joint_seq$")

    def _waves(self, bundle, lengths, *, pair=False, updates=1):
        self.setUp()
        task = self.captured(bundle, pair=pair)
        task["global_batch"] = len(lengths)
        load = task["load"]
        task["length"] = load["length"] = max(lengths)
        load["sequences"][0]["updates"] = [
            dict(packs=[dict(sample=f"{step}/{i}", capacity=n, documents=[[0, n]],
                             labels=[[j, 1, 1] for j in range(n)]) for i, n in enumerate(lengths)])
            for step in range(updates)]
        return task

    def _scope_inputs(self, bundle, lengths, ranks):
        self._waves(bundle, lengths, pair=ranks > 1)
        for rank in range(ranks):
            resource = f"g{rank}.BF16"
            service = dict(key=dict(device=f"g{rank}"), discrete=dict(slots=1), resources=[resource],
                           peaks={resource: 1000}, effective={resource: 60})
            self.env["catalogs"].setdefault("exchanges", []).append(dict(
                id=f"local{rank}", version=1, kinds=["Accumulate"], match=dict(members=[rank]), service=service))

    def _state_term(self, mode):
        import torch

        class Objective(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                if mode == "random":
                    return ((self.weight * torch.rand_like(self.weight)).sum(),)
                if mode == "prior":
                    before = self.count * 2
                if mode == "noise":
                    self.count.add_(torch.rand_like(self.count))
                elif mode != "static":
                    self.count.add_(x.sum())
                if mode in ("coupled", "shared", "square"):
                    term = super().forward(x).sum()
                    if mode == "coupled":
                        return (term * self.count,)
                    if mode == "square":
                        term = term * term
                    return (term + term * self.count,)
                if mode == "prior":
                    return (self.weight.sum() * before,)
                state = self.weight.sum() * self.count
                if mode == "mixed":
                    return (super().forward(x).sum() + state,)
                if mode == "constant":
                    return (self.weight.sum() + state,)
                return (state,)

        bundle = self.model.extract(Objective, tensors=[TensorSpec((6, 3), differentiable=False)], loss="sum")
        return loads(dumps(bundle))

    def test_invocation_gradients_keep_each_slot(self):
        for mode in ("static", "read", "prior", "random", "noise", "constant"):
            bundle = self._state_term(mode)
            for dims in (dict(D=2), dict(M=2), dict(C=2, M=2)):
                with self.subTest(mode=mode, dims=dims):
                    ranks = dims.get("C", 1) * dims.get("D", 1)
                    self._scope_inputs(bundle, [2, 4], ranks)
                    base = self.checked_prediction(bundle, **dims).plan.base
                    inputs = [v for x in base.exchanges.calls
                              if x.request.purpose == "gradient" or x.request.kind == "Accumulate"
                              for v in x.request.inputs]
                    actual = [(m.shard.rank, m.shard.version.positions[0]) for m in inputs]
                    expected = [(r, w) for r in range(ranks) for w in range(dims.get("M", 1))]
                    self.assertCountEqual(actual, [] if mode == "static" else expected)
                    masked = [(k.rank, t.wave) for k, t in base.instructions.items()
                              if k.operation == "aten.add.Tensor" and t.stages[0]["key"].get("alpha") == 0]
                    # All CP lanes of the first slot need the same static term.
                    owners = [(r, w) for r, w in expected if w or (r and "D" in dims)]
                    self.assertCountEqual(masked, owners * 2 if mode == "constant" else [])

    def test_invocation_row_merge_and_replay(self):
        for mode in ("mixed", "coupled"):
            bundle = self._state_term(mode)
            for dims in (dict(D=2), dict(M=2), dict(C=2, M=2)):
                ranks = dims.get("C", 1) * dims.get("D", 1)
                self._scope_inputs(bundle, [2, 4], ranks)
                prepared = self.prepare(bundle)
                graph = prepared.graph
                writer = graph.metadata["mutations"]["count"]["write"].node.index
                result = self.checked_prediction(bundle, policy=dict(values=[dict(node=writer, mode="replay")]),
                                                 **dims)
                base = result.plan.base
                sums = [x.request for x in base.exchanges.calls if x.request.attributes.get("row_sum")]
                self.assertEqual(len(sums), (4 if mode == "coupled" else 2) if "C" in dims else 0)
                for req in sums:
                    self.assertEqual({v.shard.rank for v in req.inputs}, {0, 1})
                    self.assertEqual(len({v.shard.version.positions[0] for v in req.inputs}), 1)
                masks = [(k.rank, t.wave) for k, t in base.instructions.items()
                         if k.operation == "aten.add.Tensor" and t.stages[0]["key"].get("alpha") == 0]
                self.assertCountEqual(masks, [(1, 0), (1, 1)] * 2 if "C" in dims and mode == "mixed" else [])
                commits = result.evaluation.records[0].select("state_commit")
                self.assertEqual(len(commits), ranks * dims.get("M", 1))
                for ports in ({}, {next(iter(graph.metadata["invocation_ports"])): "invalid"}):
                    stale = replace(graph, metadata=dict(graph.metadata, invocation_ports=ports))
                    failure = self.model.compile(replace(prepared, graph=stale), dims)
                    self.assertEqual((failure.reason, failure.location), ("version", "graph.invocation_ports"))

    def test_invocation_sum_reuse_requires_one_adjoint_scope(self):
        for mode in ("shared", "square"):
            bundle = self._state_term(mode)
            self._scope_inputs(bundle, [2, 4], 2)
            if mode == "shared":
                result = self.checked_prediction(bundle, D=2)
                self.assertFalse(any(x.request.attributes.get("row_sum") for x in result.plan.base.exchanges.calls))
            else:
                failure = self.model.compile(self.prepare(bundle), dict(D=2))
                self.assertEqual((failure.status, failure.reason), ("PENDING", "row_layout"))
                self.assertIn("adjoint", failure.actual)

    def _coupled_loss(self, expression):
        import torch

        class CoupledLoss(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                y = super().forward(x)
                self.count.add_(x.sum())
                return (expression(y.sum(), self.count, self.weight, y),)

        bundle = self.model.extract(CoupledLoss, tensors=[TensorSpec((6, 3), differentiable=False)], loss="sum")
        return loads(dumps(bundle))

    def _scalar_loss(self, expression):
        return self._coupled_loss(lambda s, c, v, y: expression(s, c, v.sum()))

    def test_state_coupling_precedes_scalar_nonlinearity(self):
        for expression in (lambda s, c, w: (s + c) * (s + c), lambda s, c, w: (s + c) * w,
                           lambda s, c, w: (s + w*c) * (s + w*c), lambda s, c, w: s * (s + c),
                           lambda s, c, w: (s + c).relu()):
            bundle = self._scalar_loss(expression)
            for dims in (dict(D=2), dict(M=2), dict(C=2, M=2)):
                with self.subTest(line=expression.__code__.co_firstlineno, dims=dims):
                    self._scope_inputs(bundle, [2, 4], dims.get("C", 1) * dims.get("D", 1))
                    result = self.checked_prediction(bundle, **dims)
                    reqs = [x.request for x in result.plan.base.exchanges.calls
                            if x.request.attributes.get("row_sum")]
                    # The activation and the update each have one sum per CP slot.
                    self.assertEqual(len(reqs), 4 if "C" in dims else 0)
                    for req in reqs:
                        self.assertEqual(req.kind, "AllReduce")
                        self.assertEqual(len({m.shard.version.positions[0] for m in req.inputs}), 1)

    def test_saved_scalar_adjoint_uses_its_actual_primal(self):
        ambiguous = self._scalar_loss(lambda s, c, w: s*s + s*(s + c))
        unique = self._scalar_loss(lambda s, c, w: s*s + s*c)
        for bundle in (ambiguous, unique):
            self._scope_inputs(bundle, [2, 4], 2)
            result = self.checked_prediction(bundle, D=2)
            graph = result.prepared.graph
            sources = graph.metadata["adjoint_sources"]
            scopes = graph.metadata["invocation_ports"]
            observed = []
            for (adjoint, port), origin in sources.items():
                source = graph.producer(adjoint).inputs[port].value_id
                reader = graph.producer(origin)
                args = [key.name for key, v in reader.inputs.items() if v.value_id == source]
                self.assertTrue(args)
                expected = {scopes.get((reader.id, arg)) for arg in args}
                actual = scopes.get((adjoint.node, port))
                self.assertEqual(expected, {actual})
                observed.append(actual)
            self.assertCountEqual(observed, [None, None, "sum"] if bundle is ambiguous else [None, None])
            metadata = dict(bundle.graph.metadata)
            metadata.pop("adjoint_sources")
            old = ModelBundle.seal("legacy", "v1", replace(bundle.graph, metadata=metadata),
                                   bundle.structure, bundle.coverage, default_registry())
            if bundle is unique:
                self.checked_prediction(old, D=2)
            else:
                issue = self.model.compile(self.prepare(old), dict(D=2))
                self.assertEqual((issue.status, issue.reason), ("PENDING", "row_layout"))
                self.assertIn("recapture", issue.actual)

    def test_constant_cotangent_of_invocation_product(self):
        bundle = self._scalar_loss(lambda s, c, w: w * (w*c + w))
        self._scope_inputs(bundle, [2, 4], 2)
        result = self.checked_prediction(bundle, D=2)
        for key, launch in result.plan.base.instructions.items():
            if key.operation == "aten.add.Tensor":
                self.assertNotEqual(launch.stages[0]["key"].get("alpha"), 0)

    def test_scope_follows_tensor_broadcast_and_its_adjoint(self):
        for formula in (lambda s, c, v, y: (v*s*c).sum(),
                        lambda s, c, v, y: (v*c*s).sum(),
                        lambda s, c, v, y: (v*(s*c)).sum(),
                        lambda s, c, v, y: (y*s*c).sum(),
                        lambda s, c, v, y: (v*s + c).relu().sum()):
            bundle = self._coupled_loss(formula)
            for dims in (dict(D=2), dict(M=2), dict(C=2, M=2)):
                with self.subTest(line=formula.__code__.co_firstlineno, dims=dims):
                    self._scope_inputs(bundle, [2, 4], dims.get("D", 1) * dims.get("C", 1))
                    result = self.checked_prediction(bundle, **dims)
                    sums = [x.request for x in result.plan.base.exchanges.calls if x.request.attributes.get("row_sum")]
                    self.assertEqual(bool(sums), "C" in dims)
                    for req in sums:
                        self.assertEqual(req.kind, "AllReduce")
                        self.assertEqual(len({m.shard.version.positions[0] for m in req.inputs}), 1)

    def test_tensor_features_reduce_static_contributions_once(self):
        for formula, masks in ((lambda s, c, v, y: (v*s + v*c).sum(), 2),
                               (lambda s, c, v, y: ((v*v + c)*v).sum(), 0)):
            bundle = self._coupled_loss(formula)
            self._scope_inputs(bundle, [2, 4], 2)
            result = self.checked_prediction(bundle, D=2)
            actual = [key.rank for key, launch in result.plan.base.instructions.items()
                      if key.operation == "aten.add.Tensor" and launch.stages[0]["key"].get("alpha") == 0]
            self.assertEqual(actual, [1]*masks)

    def test_shared_tensor_demands_an_unambiguous_scope(self):
        def objective(s, c, v, y):
            shared = v*s
            return (shared*c).sum() + shared.sum()

        bundle = self._coupled_loss(objective)
        self._scope_inputs(bundle, [2, 4], 2)
        issue = self.model.compile(self.prepare(bundle), dict(D=2))
        self.assertEqual((issue.status, issue.reason), ("PENDING", "row_layout"))
        self.assertIn("adjoint", issue.actual)

    def test_state_coefficient_per_consumer_and_adjoint(self):
        import torch

        class Fork(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                s = x.sum()
                z = s*s
                self.count.add_(z if share else s*s)
                w = self.weight.sum()
                loss = w*z*self.count
                return (w*z + loss if both else loss,)

        for share in (True, False):
            for both in (True, False):
                bundle = self.model.extract(Fork, tensors=[TensorSpec((6, 3), differentiable=False)], loss="sum")
                for dims in (dict(D=2), dict(M=2), dict(C=2, M=2)):
                    with self.subTest(shared=share, global_reader=both, dims=dims):
                        ranks = dims.get("D", 1) * dims.get("C", 1)
                        self._scope_inputs(bundle, [2, 4], ranks)
                        result = self.checked_prediction(loads(dumps(bundle)), **dims)
                        graph = result.prepared.graph
                        scopes = graph.metadata["invocation_ports"]
                        local = [(graph.calls[n.index], key) for (n, key), role in scopes.items() if role == "copy"]
                        self.assertCountEqual([node.phase for node, _ in local], ["forward", "backward"])
                        self.assertEqual(len({node.inputs[p].value_id for node, p in local}), 1)
                        base = result.plan.base
                        requests = [x.request.kind for x in base.exchanges.calls if x.request.attributes.get("row_sum")]
                        self.assertEqual(requests.count("AllReduce"), (2 if "C" in dims else 0) + int(both and ranks > 1))
                        self.assertEqual(requests.count("Accumulate"), ranks if both and "M" in dims else 0)
                        copies = [x for x in base.instructions.values() if x.attrs.get("traits", {}).get("state_copy")]
                        self.assertEqual(len(copies), ranks*dims.get("M", 1) if both else 0)
                        commits = result.evaluation.records[0].select("state_commit")
                        self.assertEqual(len(commits), ranks*dims.get("M", 1))

    def test_detached_transition_is_not_an_extra_loss_reader(self):
        import torch

        class Fork(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                s = x.sum()
                z = s*s
                self.count.add_((z if shared else s*s).detach())
                w = self.weight.sum()
                loss = w*z*self.count
                return (loss + w*z if conflict else loss,)

        for shared, conflict in ((True, False), (False, False), (True, True)):
            spec = TensorSpec((6, 3), differentiable=True)
            bundle = self.model.extract(Fork, tensors=[spec], loss="sum")
            for dims in (dict(D=2), dict(M=2), dict(C=2, M=2)):
                with self.subTest(shared=shared, conflict=conflict, dims=dims):
                    self._scope_inputs(bundle, [2, 4], dims.get("D", 1)*dims.get("C", 1))
                    if conflict:
                        issue = self.model.compile(self.prepare(bundle), dims)
                        self.assertEqual((issue.status, issue.reason), ("PENDING", "row_layout"))
                        self.assertIn("adjoint", issue.actual)
                        continue
                    result = self.checked_prediction(loads(dumps(bundle)), **dims)
                    roles = result.prepared.graph.metadata["invocation_ports"]
                    self.assertEqual(list(roles.values()).count("sum"), 4)
                    self.assertIn("slot", roles.values())
                    base = result.plan.base
                    self.assertFalse(any(t.attrs.get("traits", {}).get("state_copy")
                                         for t in base.instructions.values()))
                    sums = [e for e in base.exchanges.calls if e.request.attributes.get("row_sum")]
                    self.assertEqual(len(sums), 2 if "C" in dims else 0)

    def test_detach_transition_and_separate_loss_paths(self):
        import torch

        class Branch(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                s = x.sum()
                local = (s + (-20)).relu() if mask else s*s
                snapshot = local.detach()
                self.count.add_(snapshot*s.detach() + snapshot*snapshot)
                w = self.weight.sum()
                total = snapshot if detached else s*s
                return (w*local*self.count + w*total,)

        for detached, mask in ((False, False), (True, False), (True, True)):
            spec = TensorSpec((6, 3), differentiable=True)
            bundle = loads(dumps(self.model.extract(Branch, tensors=[spec], loss="sum")))
            for dims in (dict(D=2), dict(M=2), dict(C=2, M=2)):
                with self.subTest(detached=detached, mask=mask, dims=dims):
                    self._scope_inputs(bundle, [2, 4], dims.get("D", 1)*dims.get("C", 1))
                    result = self.checked_prediction(bundle, **dims)
                    graph = result.prepared.graph
                    roles = graph.metadata["invocation_ports"]
                    terms = []
                    for (output, port), primal in graph.metadata.get("adjoint_sources", {}).items():
                        value = graph.producer(output).inputs[port].value_id
                        if not all(v and v.value_id == value for _, v in graph.producer(primal).inputs.items()):
                            continue
                        terms.append(roles.get((output.node, port)))
                    if not detached:
                        self.assertCountEqual(terms, ["sum", "sum", None, None])
                    else:
                        copied = [graph.calls[n.index] for (n, _), role in roles.items() if role == "copy"]
                        self.assertEqual(len(copied), 3 if mask else 2)
                        if mask:
                            view, = [n for n in copied if n.op == "aten.detach.default"]
                            self.assertEqual(view.phase, "backward")
                            self.assertEqual(graph.producer(view.inputs["arg0"].value_id).op, "aten.relu.default")
                    expected = dims.get("D", 1)*dims.get("C", 1)*dims.get("M", 1)
                    self.assertEqual(len(result.evaluation.records[0].select("state_commit")), expected)

    def test_entry_and_nested_versions_keep_their_scope(self):
        import torch

        class Chain(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=self.weight.dtype))
                self.register_buffer("extra", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                s = x.sum()
                if mode == "read":
                    z = s + self.count
                    self.count.add_(s.detach())
                elif mode in ("shared", "separate"):
                    z = (s + self.count)*2
                    self.count.add_(z if mode == "shared" else (x.sum() + self.count)*2)
                else:
                    if mode == "sample":
                        scale = torch.rand_like(self.count)
                    else:
                        scale = self.extra if mode == "pair" else self.count
                        scale.add_(s)
                    z = ((s*scale + s)*2 + s*s)*scale
                    self.count.add_(z)
                return (self.weight.sum()*z,)

        for mode in ("read", "shared", "separate", "pair", "twice", "sample"):
            for differentiable in ((True, False) if mode == "read" else (False,)):
                spec = TensorSpec((6, 3), differentiable=differentiable)
                bundle = self.model.extract(Chain, tensors=[spec], loss="sum")
                for dims in (dict(D=2), dict(M=2)):
                    with self.subTest(mode=mode, differentiable=differentiable, dims=dims):
                        self._scope_inputs(bundle, [2, 4], dims.get("D", 1))
                        result = self.checked_prediction(loads(dumps(bundle)), **dims)
                        base = result.plan.base
                        sums = [x.request for x in base.exchanges.calls if x.request.attributes.get("row_sum")]
                        self.assertEqual(len(sums), int(mode in ("shared", "separate")))
                        commits = result.evaluation.records[0].select("state_commit")
                        self.assertEqual(len(commits), 2*len(result.prepared.graph.metadata["mutations"]))

    def test_tiled_source_requires_axis_evidence(self):
        import torch

        class Projection(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 6, bias=False)

            def forward(self, x):
                return (super().forward(x).sum(),)

        task = config("row-block")
        bundle = self.model.extract(Projection, loss="sum", tensors=[TensorSpec((8, 4), "FP32")])
        result = predict(task, bundle=bundle, allow_static=True)
        prepared = result.prepared
        graph = prepared.graph
        source, = graph.metadata["row_inputs"]
        for axes in ({}, {source: (1, "tokens")}, {source: (0, "supervised")}, {source: (False, "tokens")}):
            stale = replace(graph, metadata=dict(graph.metadata, row_inputs=axes))
            failure = self.model.compile(replace(prepared, graph=stale), task["training"])
            self.assertEqual((failure.reason, failure.location), ("version", "graph.row_inputs"))

    def test_shared_state_and_loss_scopes(self):
        import torch

        class Fork(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=torch.float32))
                self.register_buffer("scale", torch.empty((), dtype=torch.float32))

            def forward(self, x):
                s = x.sum()
                shared = (s*s + s*2) * self.scale
                self.count.add_(shared)
                return ((super().forward(x)*shared).sum(),)

        bundle = self.model.extract(Fork, tensors=[TensorSpec((6, 3), differentiable=False)], loss="sum")
        for dims, lengths in ((dict(D=2), [2, 4]), (dict(M=2), [2, 4]), (dict(C=2, M=2), [2, 4]),
                              (dict(C=2), [6]), ({}, [6])):
            ranks = dims.get("C", 1)*dims.get("D", 1)
            waves = dims.get("M", 1)
            self._scope_inputs(bundle, lengths, ranks)
            graph = self.prepare(bundle).graph
            writer = graph.producer(graph.metadata["mutations"]["count"]["write"])
            branch = writer.inputs["arg1"].value_id
            policy = dict(values=[dict(node=branch.node.index, mode="replay")])
            result = self.checked_prediction(bundle, policy=policy, **dims)
            base = result.plan.base
            sums = [x.request.kind for x in base.exchanges.calls if x.request.attributes.get("row_sum")]
            self.assertEqual(sums.count("Accumulate"), ranks if waves > 1 else 0)
            self.assertEqual(sums.count("AllReduce"), int(ranks > 1) + (waves if ranks == waves == 2 else 0))
            separate = len(lengths) > 1
            copies = [t for t in base.instructions.values() if t.attrs.get("traits", {}).get("state_copy")]
            self.assertEqual(len(copies), 4*ranks*waves if separate else 0)
            for call in copies:
                self.assertFalse(call.cost.effectiveWork.counts)
                self.assertEqual(sum(call.cost.executedWork.counts.values()), 1)
            commits = result.evaluation.records[0].select("state_commit")
            self.assertEqual(len(commits), ranks*waves)
            for call in base.instructions.values():
                for material in call.reads.values():
                    version = material.shard.version
                    if version.value == branch:
                        local = call.attrs["local"][0] == writer.id.index
                        self.assertEqual("invocation" in version.positions, local and separate)

    def test_visible_intermediate_buffer_versions(self):
        import torch
        from costmodel.model.model import ModelBundle

        class Twice(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                a = self.count.add_(x.sum()) if mutate else self.count + x.sum()
                factor = a * 2
                self.count.add_(factor)
                return ((super().forward(x)*factor).sum(),)

        for mutate in (False, True):
            bundle = self.model.extract(Twice, tensors=[TensorSpec((6, 3), differentiable=False)], loss="sum")
            meta = dict(bundle.graph.metadata)
            mutation = dict(meta["mutations"]["count"])
            history = mutation.pop("history")
            self.assertEqual(len(history), 2 if mutate else 1)
            self.assertEqual(history[-1], mutation["write"])
            for dims in (dict(D=2), dict(C=2, M=2)):
                self._scope_inputs(bundle, [2, 4], 2)
                result = self.checked_prediction(loads(dumps(bundle)), **dims)
                base = result.plan.base
                waves = dims.get("M", 1)
                copies = [x for x in base.instructions.values() if x.attrs.get("traits", {}).get("state_copy")]
                self.assertEqual(len(copies), 0 if mutate else 4*waves)
                self.assertEqual(len(result.evaluation.records[0].select("state_commit")), 2*waves)
                sums = [x.request.kind for x in base.exchanges.calls if x.request.attributes.get("row_sum")]
                self.assertEqual(sums.count("AllReduce"), (2 if waves == 2 else 0) + int(not mutate))
                self.assertEqual(sums.count("Accumulate"), 2 if waves == 2 and not mutate else 0)
            meta["mutations"] = {"count": mutation}
            old = ModelBundle.seal("Twice", "v1", replace(bundle.graph, metadata=meta),
                                   bundle.structure, bundle.coverage, default_registry())
            issue = self.model.predict(old, {}, self.env, dict(window="drain", budget=dict(candidates=1)))
            self.assertEqual((issue.reason, issue.location, issue.required),
                             ("version", "buffers.count.history", "recapture"))

    def test_buffer_prefix_requires_storage_evidence(self):
        import torch
        from costmodel.model.model import ModelBundle

        class Table(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("table", torch.empty(8192, dtype=self.weight.dtype)[:8])

            def forward(self, x):
                return ((super().forward(x)*self.table.sum()).sum(),)

        bundle = self.model.extract(Table, tensors=[TensorSpec((2, 3))], loss="sum")
        self._waves(bundle, [2])
        self.env["hardware"]["devices"][0]["memory"] = 8192
        options = dict(window="drain", budget=dict(candidates=1))
        self.assertEqual(self.model.predict(bundle, {}, self.env, options).status, "OOM")
        meta = dict(bundle.graph.metadata)
        read = meta["buffers"]["table"]
        table = dict(meta["tensors"][read])
        self.assertEqual((table["offset"], table["stride"], table.pop("storage_bytes")), (0, (1,), 16384))
        meta["tensors"] = {**meta["tensors"], read: table}
        old = ModelBundle.seal("Table", "v1", replace(bundle.graph, metadata=meta),
                               bundle.structure, bundle.coverage, default_registry())
        issue = self.model.predict(loads(dumps(old)), {}, self.env, options)
        self.assertEqual((issue.reason, issue.location, issue.required),
                         ("version", "buffers.table.storage_bytes", "recapture"))

    def test_buffer_and_random_versions_per_invocation(self):
        import torch

        class Stateful(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("scale", torch.empty((), dtype=self.weight.dtype))
                self.register_buffer("second", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                self.scale.add_(x.sum())
                self.second.add_(self.scale)
                x = x * torch.rand_like(x) * torch.rand_like(x)
                return ((super().forward(x) * self.scale * self.second).sum(),)

        bundle = self.model.extract(Stateful, tensors=[TensorSpec((12, 3), differentiable=False)], loss="sum")
        for dims, lengths in ((dict(D=2), [2, 3, 3, 4]), (dict(C=2), [5, 7])):
            self._waves(bundle, lengths, pair=True, updates=2)
            graph = self.prepare(bundle).graph
            mutations = graph.metadata["mutations"]
            self.assertEqual(set(mutations), {"scale", "second", "rng"})
            controls = dict(values=[dict(node=m["write"].node.index, mode="replay") for m in mutations.values()])
            p = self.checked_prediction(bundle, M=2, policy=controls, **dims)
            base = p.plan.base
            record, = p.evaluation.records
            self.assertEqual(len(record.boundaries), 2)
            commits = record.select("state_commit")
            for rank in (0, 1):
                for name, effect in mutations.items():
                    width = 2 if name == "rng" else 1
                    versions = [event.detail["versions"] for event in commits
                                if event.instance.instruction.rank == rank and event.detail["name"] == name]
                    self.assertEqual(versions, [(i*width, (i+1)*width) for i in range(4)])
                    state = base.storage.states[rank, name, "buffer"]
                    self.assertTrue(base.storage.objects[state].persistent)
                    read, = [t for k, t in base.instructions.items() if k.rank == rank
                             and k.operation == "StateRead" and t.attrs["semantic"]["name"] == name]
                    first, = [t for k, t in base.instructions.items() if k.rank == rank and t.wave == 0
                              and k.operation == "Commit" and t.attrs["state"] == name]
                    self.assertIn(first.id, read.predecessors)
                    writer, = first.reads.values()
                    self.assertIn(writer, read.reads.values())
                    alias, = read.writes.values()
                    self.assertEqual(base.storage.bindings[alias], base.storage.bindings[writer])
                    self.assertEqual(writer.shard.version.value, effect["write"])
                    self.assertEqual(alias.shard.version.value, effect["read"])
            sums = [c.request for c in base.exchanges.calls if c.request.attributes.get("row_sum")]
            self.assertEqual({req.kind for req in sums}, {"AllReduce"} if "C" in dims else set())
            for req in sums:
                self.assertEqual(len({m.shard.version.positions[0] for m in req.inputs}), 1)
            for k, t in base.instructions.items():
                if k.operation == "aten.rand_like.default":
                    self.assertEqual(t.stages[0]["key"]["inputs"], ("BF16",))
                if k.purpose == "replay":
                    self.assertNotEqual(k.operation, "Commit")
            self.assertTrue(any(t.attrs.get("suppress") for t in base.instructions.values()))

    def test_empty_state_backings_and_offsets(self):
        import torch

        class Empty(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                backing = torch.empty(elements, dtype=self.weight.dtype)
                view = backing.as_strided(shape, torch.empty(shape).stride(), offset)
                if kind == "buffer":
                    self.register_buffer("table", view)
                else:
                    self.table = torch.nn.Parameter(view, requires_grad=kind == "trainable")

            def forward(self, x):
                if kind == "buffer" and live:
                    self.table.add_(1)
                loss = super().forward(x).sum()
                return (loss + self.table.sum() if live else loss,)

        for shape, elements, offset in [((0,), 0, 0), ((0, 3), 8, 1), ((2, 0), 0, 7),
                                        ((2, 0, 4), 8, 17), ((2, 3, 0), 8, 8)]:
            for kind, live in (("buffer", False), ("buffer", True), ("frozen", True), ("trainable", True)):
                with self.subTest(shape=shape, kind=kind, live=live):
                    bundle = self.model.extract(Empty, tensors=[TensorSpec((2, 3))], loss="sum")
                    self._waves(bundle, [2])
                    result = self.checked_prediction(loads(dumps(bundle)))
                    graph = result.prepared.graph
                    storage = result.plan.base.storage
                    role = "buffer" if kind == "buffer" else "weight"
                    sid = storage.states[0, "table", role]
                    self.assertEqual(storage.objects[sid].size, 2 * elements)
                    if kind == "buffer":
                        read = graph.metadata["buffers"]["table"]
                        self.assertEqual(graph.metadata["state_slots"][read]["offset"], offset)
                    uses = [a for key, accesses in storage.accesses.items() if key.operation != "Initialize"
                            for a in accesses if a.storage == sid]
                    self.assertEqual(bool(uses), live)
                    for access in uses:
                        self.assertEqual((access.logical, access.requested), (0, 0))
                        self.assertEqual(access.interval[0], access.interval[1])
                        self.assertLessEqual(access.interval[1], 2 * elements)

    def test_state_bounds_validate_empty_and_scalar_layouts(self):
        import torch

        class Table(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("view", torch.empty(shape, dtype=self.weight.dtype))

            def forward(self, x):
                return (super().forward(x).sum() + self.view.sum(),)

        for shape, changes in [((2, 0), {"offset": -1}), ((0, 2), {"stride": (1,)}),
                               ((), {"storage_bytes": 0}), ((2, 3), {"offset": 1})]:
            bundle = self.model.extract(Table, tensors=[TensorSpec((2, 3))], loss="sum")
            metadata = dict(bundle.graph.metadata)
            value = metadata["buffers"]["view"]
            tensors = dict(metadata["tensors"])
            tensors[value] = dict(tensors[value], **changes)
            graph = replace(bundle.graph, metadata=dict(metadata, tensors=tensors))
            invalid = ModelBundle.seal("Table", "v1", graph, bundle.structure, bundle.coverage, self.model.registry)
            issue = self.model.load(loads(dumps(invalid)))
            self.assertEqual((issue.status, issue.reason, issue.location), ("INVALID_INPUT", "storage", "buffers.view"))

    def test_row_axis_follows_sealed_arguments(self):
        import torch
        from costmodel.model.model import row_axis
        from costmodel.prediction import counted_environment

        class Features(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 6, bias=False)

            def forward(self, x, ids):
                value = x.index_select(-1, ids)
                return (super().forward(torch.cat((value, value), 1)).sum(),)

        inputs = [TensorSpec((8, 2), "FP32"), TensorSpec((2,), "int64", False)]
        bundle = self.model.extract(Features, tensors=inputs, loss="sum")
        nodes = {n.op: n for n in loads(dumps(bundle)).graph.calls}
        for op in ("aten.index_select.default", "aten.index_add.default", "aten.cat.default", "aten.slice.Tensor"):
            self.assertEqual(row_axis(nodes[op]), 1)
        index = nodes["aten.index_select.default"]
        for invalid in ("((x, dim, index), {})", "((x, -3, index), {})", "((x, True, index), {})", ""):
            self.assertIsNone(row_axis(replace(index, attrs=dict(arguments=invalid))))

        raw = config("row-block")
        raw.pop("budget")
        env = counted_environment(raw, bundle)
        prepared = self.model.prepare(env["task"], env["hardware"], env["catalogs"])
        prepared.require_current()
        graph = prepared.graph
        axes = graph.metadata["tile_axes"]
        self.assertEqual(axes[index.id], 1)
        for invalid in ({}, {**axes, index.id: True}):
            changed = replace(graph, metadata=dict(graph.metadata, tile_axes=invalid))
            with self.assertRaises(Incompatible) as issue:
                replace(prepared, graph=changed).require_current()
            failure = issue.exception.failure
            self.assertEqual((failure.reason, failure.location, failure.required), ("version", "graph.tile_axes", "prepare"))

    def test_dynamic_row_template_uses_sequence_length(self):
        import torch

        class Rect(torch.nn.Linear):
            shape_ranges = {"tokens": (2, 12)}

            def __init__(self):
                super().__init__(4, 6, bias=False)
                self.register_buffer("unused", torch.empty(16).as_strided((2, 0), (1, 1), 19))

            def forward(self, x):
                return (super().forward(x).sum(),)

        def capture(length):
            return self.model.extract(Rect, tensors=[TensorSpec((length, 4), "FP32")], loss="sum")

        dynamic = loads(dumps(capture(Extent("tokens"))))
        for length, batch in ((4, 2), (8, 1), (12, 2)):
            raw = config("row-block")
            raw["training"].update(sequence_length=length, global_batch_size=batch)
            result = predict(raw, bundle=dynamic, allow_static=True)
            reference = predict(raw, bundle=capture(length), allow_static=True)
            self.assertEqual(result.status, "ESTIMATED")
            graph = result.prepared.graph
            self.assertEqual((graph.effective_flops, graph.metadata["tokens"]), (144 * length * batch, length * batch))
            self.assertEqual(graph.values, reference.prepared.graph.values)
            self.assertNotIn("costmodel.graph.Extent", dumps(graph))
            self.assertEqual(result.plan.base.packed, reference.plan.base.packed)
            self.assertEqual(result.evaluation.step_ns, reference.evaluation.step_ns)
            for plan in (result.plan, result.plan.materialize()):
                replay = self.model.replay(result.prepared, plan.base, plan.schedule)
                self.assertEqual(replay.step_ns, result.evaluation.step_ns)
                for rank in (0, 1):
                    sid = plan.storage.states[rank, "unused", "buffer"]
                    self.assertEqual(plan.storage.objects[sid].size, 64)
                    self.assertEqual(replay.capacity[rank, "device"].peak, reference.evaluation.capacity[rank, "device"].peak)
        stale = replace(graph, calls=dynamic.graph.calls, values=dynamic.graph.values)
        with self.assertRaises(Incompatible) as issue:
            replace(result.prepared, graph=stale).require_current()
        failure = issue.exception.failure
        self.assertEqual((failure.reason, failure.location, failure.required), ("version", "graph.shape", "prepare"))
        raw["training"]["sequence_length"] = 16
        self.assertEqual(predict(raw, bundle=dynamic, allow_static=True).reason, "shape_guard")

    def test_buffer_backings_and_view_traffic(self):
        import torch

        class Table(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                storage = torch.empty(4096, dtype=self.weight.dtype)
                self.register_buffer("z", storage[1:11:2])
                self.register_buffer("a", storage[128:256])

            def forward(self, x):
                return ((super().forward(x) * self.z.sum() * self.a.sum()).sum(),)

        class Mutable(Table):
            def __init__(self):
                super().__init__()
                del self.a

            def forward(self, x):
                self.z.add_(1)
                return ((torch.nn.Linear.forward(self, x) * self.z.sum()).sum(),)

        for factory in (Table, Mutable):
            bundle = self.model.extract(factory, tensors=[TensorSpec((4, 3))], loss="sum")
            self._waves(bundle, [2, 2])
            base = self.checked_prediction(loads(dumps(bundle)), M=2).plan.base
            storage = base.storage
            sid = storage.states[0, "z", "buffer"]
            self.assertEqual(storage.objects[sid].size, 8192)
            accesses = [a for seq in storage.accesses.values() for a in seq if a.storage == sid]
            if factory is Table:
                self.assertEqual(storage.states[0, "a", "buffer"], sid)
                self.assertIn((256, 512), [a.interval for a in accesses if a.mode == "read"])
            else:
                self.assertEqual([a.requested for a in accesses if a.mode == "write"], [10, 10])
            self.assertIn(((2, 20), 10), [(a.interval, a.requested) for a in accesses if a.mode == "read"])
            self.env["hardware"]["devices"][0]["memory"] = 8200
            result = self.model.predict(bundle, dict(M=2), self.env, dict(window="drain", budget=dict(candidates=1)))
            self.assertEqual(result.status, "OOM")

    def test_mutation_preserves_math_operands(self):
        import torch

        class Meter(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("count", torch.empty((), dtype=torch.float32))

            def forward(self, x):
                self.count.add_(x.sum(), alpha=2)
                if twice:
                    self.count.add_(3)
                return (super().forward(x).sum(),)

        for twice in (False, True):
            bundle = self.model.extract(Meter, tensors=[TensorSpec((4, 3), differentiable=False)], loss="sum")
            self._waves(bundle, [2, 2])
            base = self.checked_prediction(bundle, M=2).plan.base
            calls = [t for k, t in base.instructions.items() if k.operation == "aten.add.Tensor"]
            self.assertEqual(len(calls), 4 if twice else 2)
            for call in calls:
                key = call.stages[0]["key"]
                expected = ("FP32", "BF16") if "alpha" in key else ("FP32",)
                self.assertEqual(key["inputs"], expected)
                self.assertEqual(len(call.reads), len(expected))


    def test_mixed_tensor_coordinates(self):
        import torch

        class Join(torch.nn.Linear):
            def __init__(self):
                super().__init__(6, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x, z):
                return (super().forward(torch.cat([x, z], 1)).sum(),)

        class Broadcast(Join):
            def forward(self, x, z):
                return super().forward(x + z, x * z)

        class CrossRows(Join):
            def forward(self, x, z):
                return (torch.cat([x, z], 0).sum() + self.weight.sum(),)

        x = TensorSpec((5, 3), differentiable=False)
        bundle = self.model.extract(Join, tensors=[x, x], loss="sum")
        for dim, axis, split in (("C", None, 3), ("D", None, 2), ("T", 0, 3), ("T", 1, 5)):
            self._waves(bundle, [2, 3] if dim == "D" else [5], pair=True)
            if axis is not None:
                rule = next(rule for rule in self.env["catalogs"]["layouts"] if rule["op"] == "aten.cat.default")
                rule.update(axes=dict(out0=axis), tail="uneven")
            result = self.checked_prediction(bundle, **{dim: 2}, domains=[(0, 1)])
            for rank in range(2):
                cat, = [t for k, t in result.plan.base.instructions.items()
                        if k.operation == "aten.cat.default" and k.rank == rank]
                expected = (0, 30)
                if axis == 1:
                    inputs = [(5, 0), (5, 0)]
                    inputs[rank] = (5, 3)
                    if not rank:
                        expected = (0, 0)
                else:
                    rows = 5 - split if rank else split
                    expected = (6*split, 30) if rank else (0, 6*split)
                    inputs = [(rows, 3)] * 2
                self.assertEqual([v.shape for v in cat.cost.inputs.values()], inputs)
                source, = [a for a in cat.cost.accesses if a.port[-1] == "arg1"]
                self.assertEqual(source.interval, expected)
                self.assertEqual(source.logical, expected[1] - expected[0])
                self.assertEqual(cat.cost.effectiveWork.counts["copy"], sum(a*b for a, b in inputs))
            graph = result.prepared.graph
            metadata = dict(graph.metadata)
            del metadata["port_layouts"]
            stale = replace(result.prepared, graph=replace(graph, metadata=metadata))
            self.assertEqual(self.model.compile(stale, {}).location, "graph.port_layouts")

        broadcast = self.model.extract(Broadcast, tensors=[x, TensorSpec((1, 3), differentiable=False)], loss="sum")
        self._waves(broadcast, [5], pair=True)
        plan = self.checked_prediction(broadcast, C=2).plan.base
        for key, ins in plan.instructions.items():
            if key.operation in ("aten.add.Tensor", "aten.mul.Tensor"):
                self.assertEqual(ins.stages[0]["key"]["shape"][1], (1, 3))
        invalid = self.model.extract(CrossRows, tensors=[x, x], loss="sum")
        self._waves(invalid, [5], pair=True)
        issue = self.model.compile(self.prepare(invalid), dict(C=2))
        self.assertEqual((issue.status, issue.reason), ("PENDING", "row_layout"))

    def test_state_version_and_replay_boundaries(self):
        import torch

        class Counter(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)
                self.register_buffer("counter", torch.empty((), dtype=self.weight.dtype))

            def forward(self, x):
                self.counter.add_(1)
                return ((super().forward(x)*self.counter).sum(),)

        class Tied(Counter):
            def __init__(self):
                super().__init__()
                self.register_buffer("shared", self.weight.detach())

        inputs = [TensorSpec((4, 3))]
        self.assertEqual(self.model.extract(Tied, tensors=inputs, loss="sum").reason, "storage_alias")
        bundle = self.model.extract(Counter, tensors=inputs, loss="sum")
        task = self._waves(bundle, [2, 2], updates=2)
        result = self.checked_prediction(bundle, M=2)
        graph = result.prepared.graph
        metadata = dict(graph.metadata)
        del metadata["state_slots"]
        stale = replace(result.prepared, graph=replace(graph, metadata=metadata))
        self.assertEqual(self.model.compile(stale, {}).location, "graph.state_slots")
        task["load"]["sequences"][0]["updates"][1]["packs"][0]["labels"][0][2] = 2
        changed = self.model.predict(bundle, dict(M=2), self.env, dict(window="drain", budget=dict(candidates=1)))
        self.assertEqual(changed.evaluation.reasons[0].reason, "topology_change")
        self.assertEqual(changed.evaluation.records, ())


    def test_mixed_contributions_and_state_replay(self):
        import torch

        class Noise(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty(3, 3, dtype=torch.bfloat16))
                self.register_buffer("counter", torch.empty((), dtype=torch.bfloat16))

            def forward(self, x):
                self.counter.add_(1)
                y = (x @ self.w) * torch.rand_like(x) * self.counter
                return (y.sum() + (self.w * self.w).sum(),)

        class Alternative(Noise):
            pass

        def capture(child):
            return self.model.extract(lambda: torch.nn.Sequential(child()), loss="sum", tensors=[TensorSpec((2, 3))])

        bundle = capture(Noise)
        changed = capture(Alternative)
        self.assertEqual(bundle.graph, changed.graph)
        self.assertNotEqual(bundle.manifest["source_version"], changed.manifest["source_version"])
        self.captured(bundle)
        graph = self.prepare(bundle).graph
        w, = [k for k in graph.gradients if graph.values[k].spec.parameter]
        self.assertCountEqual([graph.producer(c.gradient.value_id).op for c in graph.contributions(w)],
                              ["aten.mul.Tensor", "aten.mul.Tensor", "LinearDW"])
        self.assertEqual(sum(n.op == "Elementwise" for n in graph.calls), 1)
        states = graph.metadata["mutations"]
        values = [dict(node=v["write"].node.index, mode="replay") for v in states.values()]
        result = self.checked_prediction(bundle, policy=dict(values=values))
        plan = result.plan.base
        rows = [plan.instructions[e.instance.instruction] for e in result.evaluation.records[0].select("finish")]
        for name, state in states.items():
            self.assertEqual(tuple(graph.values[state[k]].spec.version for k in ("read", "write")), (0, 1))
            first, second = [i for i in rows if i.attrs.get("local", (None,))[0] == state["write"].node.index]
            self.assertEqual((first.id.purpose, second.id.purpose), ("original", "replay"))
            self.assertEqual(first.attrs["random_key"], second.attrs["random_key"])
            self.assertEqual(second.attrs["suppress"], (name,))
            self.assertIn((second.attrs["local"], name), second.attrs["restore"])
            key = first.attrs["local"], name
            self.assertEqual(first.reads[key], second.reads[key])
            self.assertEqual(first.reads[key].shard.version.value, state["read"])
            commit, = [i for i in rows if i.id.operation == "Commit" and i.attrs["state"] == name]
            self.assertIn(first.id, commit.predecessors)
            self.assertNotIn(second.id, commit.predecessors)

    def test_joint_to_daily_prediction(self):
        import torch
        import torch.distributed as dist
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
        from torch.distributed.tensor.debug import CommDebugMode
        from torch.testing._internal.distributed.fake_pg import FakeStore
        from costmodel.planning.mesh import split_axis

        class Projection(torch.nn.Linear):
            shape_ranges = {"tokens": (2, 1000)}

            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                return (super().forward(x).sum(),)

        inputs = [TensorSpec((Extent("tokens"), 3))]
        bundle = self.model.extract(Projection, loss="sum", tensors=inputs)
        self.assertEqual(bundle.structure["symbols"]["tokens"], (2, 1000))
        for name in ("Linear", "aten.sum.default"):
            zero = replace(bundle.graph.calls[0].work, counts={"add": 0})
            with patch.object(type(self.model.registry.resolve(name)), "work", return_value=zero):
                self.assertEqual(self.model.extract(Projection, loss="sum", tensors=inputs).reason, "work")
        with TemporaryDirectory() as directory, patch("costmodel.model.model.LIBRARY", Path(directory)):
            publish([bundle], Path(directory))
            bundle = self.model.load("Projection")
            with patch.object(self.model.registry.resolve("aten.sum.default").__class__, "traits", {}):
                self.assertEqual(self.model.load("Projection").reason, "version")
            path = Path(directory, "Projection", "v1", "graph.jsonl")
            path.write_bytes(path.read_bytes() + b" ")
            self.assertEqual(self.model.load("Projection").reason, "digest_mismatch")
            path.unlink()
            self.assertEqual(self.model.load("Projection").reason, "missing_bundle")
        task = self.captured(bundle)
        with patch.object(CostModel, "extract", side_effect=AssertionError("daily capture")):
            prediction = self.checked_prediction(bundle)
            self.assertGreater(prediction.evaluation.step_ns, 0)
            for rows in (1, 4):
                task["length"] = task["load"]["length"] = rows
                pack = task["load"]["sequences"][0]["updates"][0]["packs"][0]
                pack.update(capacity=rows, documents=[[0, rows]], labels=[[i, 1, 1] for i in range(rows)])
                prepared = self.prepare(bundle)
                if rows == 1:
                    self.assertEqual(prepared.reason, "shape_guard")
                else:
                    self.assertEqual(prepared.graph.effective_flops, 3 * 2 * rows * 3 * 5)
        for rank in range(2):
            count, start = Shard(0).local_shard_size_and_offset(4, 2, rank)
            self.assertEqual(split_axis(4, 2, rank).runs, ((start, start + count, 1),))
            dist.init_process_group("fake", rank=rank, world_size=2, store=FakeStore())
            try:
                mesh = dist.DeviceMesh("cpu", [0, 1])
                with FakeTensorMode(allow_fallback_kernels=False), CommDebugMode() as comm:
                    x = DTensor.from_local(torch.empty(4, 3), mesh, [Replicate()])
                    self.assertEqual(x.redistribute(placements=[Shard(0)]).to_local().shape, (count, 3))
                    dw = DTensor.from_local(torch.empty(3, 2), mesh, [Partial()])
                    result = dw.redistribute(placements=[Replicate()])
                    self.assertEqual(result.to_local().nbytes, 24)
                    self.assertTrue(result.placements[0].is_replicate())
                    self.assertEqual(dw.placements[0].reduce_op, "sum")
                    self.assertEqual(comm.get_comm_counts(), {torch.ops.c10d_functional.all_reduce: 1})
            finally:
                dist.destroy_process_group()

    def test_parameter_backing_and_storage_upgrade(self):
        import torch

        class Tail(torch.nn.Module):
            def __init__(self):
                super().__init__()
                backing = torch.empty(8192, 3, dtype=torch.bfloat16)
                self.a = torch.nn.Parameter(backing[start:start+5], requires_grad=trainable)

            def forward(self, x):
                return ((x @ self.a.t()).sum(),)

        for start, trainable in ((0, True), (8187, True), (0, False)):
            with self.subTest(start=start, trainable=trainable):
                case = ModelCase()
                case.setUp()
                b = case.model.extract(Tail, tensors=[TensorSpec((2, 3))], loss="sum")
                value, = [n.outputs["value"].value_id for n in b.graph.calls if n.traits.get("parameter")]
                tensors = dict(b.graph.metadata["tensors"])
                tensors[value] = dict(tensors[value])
                self.assertEqual(tensors[value].pop("storage_bytes"), 49152)
                previous = replace(b.graph, metadata=dict(b.graph.metadata, tensors=tensors))
                old = ModelBundle.seal("Tail", "v1", previous, b.structure, b.coverage, case.model.registry)
                failure = case.model.load(old)
                self.assertEqual((failure.reason, failure.location, failure.required),
                                 ("version", "parameters.a.storage_bytes", "recapture"))
                self.assertEqual(old.with_parameter_storage(loads(dumps(b))).fingerprint, b.fingerprint)
                case.captured(b)
                result = case.checked_prediction(b)
                base = result.plan.base
                storage = base.storage
                sid = storage.states[0, "a", "weight"]
                self.assertEqual(storage.objects[sid].size, 49152)
                interval = start*6, start*6 + 30
                observed = [(key.operation, a.mode, a.interval, a.requested)
                            for key, items in storage.accesses.items() for a in items if a.storage == sid]
                self.assertIn(("Linear", "read", interval, 30), observed)
                self.assertEqual(("Elementwise", "write", interval, 30) in observed, trainable)
                case.env["hardware"]["devices"][0]["memory"] = 8192
                limited = case.model.predict(b, {}, case.env, dict(window="drain", budget=dict(candidates=1)))
                self.assertEqual(limited.status, "OOM")
                self.assertEqual(case.model.replay(limited.prepared, limited.plan.base, limited.plan.schedule),
                                 limited.evaluation)

    def test_writable_views_require_distinct_addresses(self):
        import torch

        class View(torch.nn.Module):
            def __init__(self):
                super().__init__()
                backing = torch.empty(32, dtype=torch.bfloat16)
                view = backing.as_strided((5, 3), stride, storage_offset=2)
                if buffer:
                    self.register_buffer("table", view)
                else:
                    self.table = torch.nn.Parameter(view, requires_grad=write)

            def forward(self, x):
                if buffer and write:
                    self.table.add_(2)
                return ((x @ self.table.t()).sum(),)

        for buffer in (True, False):
            for stride in ((0, 1), (1, 1), (1, 5), (6, 2), (3, 4)):
                for write in (True, False):
                    with self.subTest(buffer=buffer, stride=stride, write=write):
                        b = self.model.extract(View, loss="sum", tensors=[TensorSpec((2, 3))])
                        addresses = {i*stride[0]+j*stride[1] for i in range(5) for j in range(3)}
                        if write and len(addresses) != 15:
                            self.assertEqual(b.reason, "storage_overlap")
                        else:
                            self.assertIsInstance(b, ModelBundle)

    def test_repacked_parameter_residents(self):
        import torch

        class Tail(torch.nn.Module):
            def __init__(self):
                super().__init__()
                source = torch.empty(8192, dtype=torch.bfloat16)
                self.a = torch.nn.Parameter(source[-12:].view(3, 4).t())

            def forward(self, x):
                return ((x @ self.a.t()).sum(),)

        for config, size in (({}, 16384), (dict(T=2, domains=[[0, 1]]), 12), (dict(D=2, F=2), 12),
                             (dict(formats={"a": dict(store=dict(bits=8, group=1, scale=1))}), 24)):
            with self.subTest(config=config):
                case = ModelCase()
                case.setUp()
                rows = 2*config.get("D", 1)
                b = case.model.extract(Tail, tensors=[TensorSpec((rows, 3))], loss="sum")
                task = case.captured(b, pair=size == 12)
                if "D" in config:
                    packs = task["load"]["sequences"][0]["updates"][0]["packs"]
                    packs.append(dict(packs[0], sample="two"))
                if "T" in config:
                    task["global_batch"] = 1
                    for rule in case.env["catalogs"]["layouts"]:
                        if rule["op"].startswith("Linear"):
                            rule.update(kind="column")
                base = case.checked_prediction(b, **config).plan.base
                layers = [(k.rank, v) for k, v in base.instructions.items() if k.operation == "Linear"]
                self.assertEqual(len(layers), config.get("T", config.get("D", 1)))
                for rank, ins in layers:
                    sid = base.storage.states[rank, "a", "weight"]
                    self.assertEqual(base.storage.objects[sid].size, size)
                    self.assertEqual(ins.stages[0]["key"]["strides"][1], (3, 1) if config else (1, 4))

    def test_frozen_views_share_backing(self):
        import torch

        class Pair(torch.nn.Module):
            def __init__(self):
                super().__init__()
                storage = torch.empty(8192, dtype=torch.bfloat16)
                self.a = torch.nn.Parameter(storage[1:16].view(5, 3), requires_grad=False)
                self.b = torch.nn.Parameter(storage[5:20].view(5, 3), requires_grad=False)

            def forward(self, x):
                return ((x @ self.a.t() + x @ self.b.t()).sum(),)

        bundle = self.model.extract(Pair, loss="sum", tensors=[TensorSpec((2, 3))])
        self.captured(bundle)
        base = self.checked_prediction(bundle).plan.base
        sid = base.storage.states[0, "a", "weight"]
        self.assertEqual(base.storage.states[0, "b", "weight"], sid)
        self.assertEqual(base.storage.objects[sid].size, 16384)
        reads = {a.interval for k, accesses in base.storage.accesses.items() if k.operation == "Linear"
                 for a in accesses if a.storage == sid}
        self.assertEqual(reads, {(2, 32), (10, 40)})

    def test_storage_owners_and_guards(self):
        import torch

        class Shared(torch.nn.Module):
            def __init__(self):
                super().__init__()
                base = torch.empty((4, 3))
                self.a = torch.nn.Parameter(base[:3])
                self.b = torch.nn.Parameter(base[1:])
                self.c = torch.nn.Parameter(torch.empty((3,)), requires_grad=False)
                self.register_buffer("counter", torch.empty(()))

            def forward(self, x):
                self.counter.add_(1)
                return ((x @ self.a @ self.a @ self.b + self.c + torch.rand_like(x)).sum(),)

        class Branch(Shared):
            def forward(self, x):
                return (x.sum() if x[0, 0].item() else x.mean(),)

        class Unused(Shared):
            def forward(self, x):
                return (x.sum(),)

        inputs = [TensorSpec((2, 3), "FP32")]
        package = self.model.extract(Shared, tensors=inputs, loss="sum")
        graph = package.graph
        source, = [c for c in graph.calls if c.op == "Parameter" and c.attrs["name"] == "a"]
        self.assertEqual(len(graph.contributions(source.outputs["value"].value_id)), 2)
        self.assertEqual(graph.metadata["shared_storage"], (("a", "b"),))
        self.assertEqual(graph.metadata["mutations"]["counter"]["versions"], (0, 1))
        self.assertTrue(any("rng" in n.replay.restore for n in graph.calls))
        self.assertTrue(any("counter" in n.replay.suppress for n in graph.calls))
        bound = self.prepare(package).graph
        self.assertEqual(bound.gaps[0].reason, "ambiguous_write_order")
        self.assertEqual([n.inputs["weight"].spec.parameter.name for n in bound.calls if n.op == "Elementwise"],
                         ["a", "b"])
        for source in (Branch, Unused):
            self.assertEqual(self.model.extract(source, tensors=inputs, loss="sum").reason, "missing_semantics")

    def test_dynamic_atomic_scatter(self):
        import torch
        from torch import Tensor

        @torch.library.custom_op("costmodel_test::route", mutates_args=())
        def route(x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
            raise AssertionError("real dispatch")

        @route.register_fake
        def fake(x, ids):
            rows = torch.library.get_ctx().new_dynamic_size(min=0, max=2)
            return x.new_empty((rows, 3)), ids.new_empty((rows,))

        @torch.library.custom_op("costmodel_test::scatter", mutates_args=())
        def scatter(grad: Tensor, inverse: Tensor) -> Tensor:
            raise AssertionError("real scatter")

        scatter.register_fake(lambda grad, inverse: grad.new_empty((2, 3)))

        def save(ctx, inputs, output):
            ctx.save_for_backward(output[1])

        class Route(torch.nn.Module):
            def forward(self, x, ids):
                return (route(x, ids)[0].sum(),)

        inputs = [TensorSpec((2, 3)), TensorSpec((2,), "int64", False)]
        self.assertEqual(self.model.extract(Route, tensors=inputs).reason, "missing_semantics")
        route.register_autograd(lambda ctx, dy, _: (scatter(dy, *ctx.saved_tensors), None), setup_context=save)
        package = self.model.extract(Route, tensors=inputs, loss="sum")
        forward, backward = [c for c in package.graph.calls if c.op.startswith("costmodel_test.")]
        self.assertTrue(forward.traits["atomic"])
        self.assertEqual(backward.inputs["arg1"], forward.outputs["out1"])
        symbol = forward.outputs["out0"].spec.shape[0].name
        self.assertEqual(package.structure["symbols"][symbol], (0, 2))
        self.assertEqual(self.prepare(package, symbols={symbol: 1}).graph.gaps[0].reason, "missing_work")
        self.assertEqual(self.prepare(package, symbols={symbol: 3}).reason, "shape_guard")

    def test_scale_owners(self):
        self.assertEqual(routed_bundle(), self.model.load("routed-rows"))
        package = scale_bundle()
        self.assertEqual(package.fingerprint, self.model.load("synthetic-projection-64").fingerprint)
        graph = package.graph
        self.assertEqual(len(graph.parameters), 94)
        self.assertEqual(len(graph.metadata["partitions"]), 64)
        for group in graph.metadata["partitions"]:
            for p in group["projections"]:
                self.assertEqual([graph.calls[p[role]].op for role in ("forward", "dx", "dw")],
                                 ["Linear", "LinearDX", "LinearDW"])
