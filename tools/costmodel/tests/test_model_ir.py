"""Model IR migration, expansion, cache and offline capture checks."""
from collections import OrderedDict
from csv import DictReader
from fractions import Fraction
from functools import partial
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from costmodel.common.contracts import InputError, digest, loads
from costmodel.model import cache, model
from costmodel.model.builder import GraphBuilder
from costmodel.model.compiler import compile_ir
from costmodel.model.graph import ParameterRef, PortKey, TensorSpec, TrainingGraph
from costmodel.model.ir import manifest, parse, public_blocks
from costmodel.model.operators import OpRegistry
from costmodel.model.operators.common import OpSchema
from costmodel.model.operators.expand import apply, backward
from costmodel.model.operators.linear import LinearOp
from costmodel.model.routing import build_routes
from costmodel.planning.layout import LayoutPlanner
from costmodel.planning.patterns import dispatch
from costmodel.prediction import CostModel
from tests import FIXTURES, ROOT, config

# Frozen from the original ModelBundle.v2 manifests at b81f183, independently of the IR.
with (FIXTURES / "model-fingerprints.tsv").open() as stream:
    FINGERPRINTS = {(r["model"], r["version"], r["signature_sha256"]): r["bundle_sha256"]
                    for r in DictReader(stream, delimiter="\t")}


def source(name):
    return FIXTURES / "models" / name / "v1" / "model.yaml"


def prototype(name, **options):
    import transformers
    from costmodel.model.capture.transformers import Decoder

    params = dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                  num_attention_heads=2, num_key_value_heads=1 if name == "Mistral" else 2,
                  use_cache=False, attn_implementation="eager", sliding_window=None)
    if name == "Mixtral":
        params.update(num_local_experts=4, num_experts_per_tok=2)
    params.update(options)
    return partial(Decoder, getattr(transformers, name + "Config")(**params))


class ModelIRTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.cache = Path(temp)
        self.enterContext(patch.dict(os.environ, COSTMODEL_CACHE_DIR=temp))
        self.enterContext(patch.object(cache, "_memory", OrderedDict()))
        self.cm = CostModel()

    def assert_migrated(self, bundle):
        key = bundle.manifest["name"], bundle.manifest["version"], digest(bundle.structure)
        self.assertEqual(bundle.fingerprint, FINGERPRINTS[key], key)

    def test_migrated_signatures(self):
        structure = model.ModelAnalyzer().structure("flash")
        self.assertFalse(list(self.cache.iterdir()))
        self.assert_migrated(self.cm.load("F5"))
        with patch.dict(os.environ, COSTMODEL_MODEL_PATH=""):
            self.assertEqual(self.cm.load("F5").reason, "missing_bundle")
            flash = self.cm.load("DeepSeek-V4.1-Flash")
            self.assert_migrated(flash)
            self.assertEqual(self.cm.load("flash"), flash)
        graph = flash.graph
        self.assertEqual(structure, graph.metadata["structure"])
        self.assertEqual((len(graph.calls), len(graph.parameters), len(graph.values.aliases)), (3899, 586, 161))
        merge = graph.calls[3148]
        self.assertEqual(merge.op, "GradSum")
        self.assertEqual([v.value_id.node.index for _, v in merge.inputs.items()],
                         [2892, 2943, 2994, 3045, 3096, 3147])
        self.assertEqual(self.cm.load(dict(kind="flash", engram_trainable=1)).reason, "missing_bundle")

    def test_disk_and_corrupt_cache(self):
        b = self.cm.load("F5")
        with patch.object(cache, "compile_ir", side_effect=AssertionError):
            self.assertIs(self.cm.load("F5"), b)
            cache._memory.clear()
            self.assertEqual(self.cm.load("F5"), b)
        cache._memory.clear()
        path, = self.cache.glob("*/graph.jsonl")
        path.write_text("incomplete")
        self.assertEqual(self.cm.load("F5"), b)
        self.assertNotEqual(path.read_text(), "incomplete")

    def test_cache_validates_once_and_does_not_retry_compilation_errors(self):
        with patch.object(model.ModelBundle, "validate", autospec=True, side_effect=model.ModelBundle.validate) as check:
            first = self.cm.load("F5")
            self.assertIs(self.cm.load("F5"), first)
            cache._memory.clear()
            self.assertEqual(self.cm.load("F5"), first)
            self.assertEqual(check.call_count, 2)
        with patch.object(cache, "compile_ir", side_effect=ImportError("operator")) as compile_model:
            with self.assertRaisesRegex(ImportError, "operator"):
                self.cm.load("Llama")
            compile_model.assert_called_once()

    def test_inherited_vjp_invalidates_both_caches(self):
        class Unsupported(LinearOp):
            def vjp(self, *args):
                raise InputError("missing_vjp", "Linear")

        def custom(base):
            class Variant(base):
                pass

            ops = dict(self.cm.registry.definitions)
            ops["Linear", 1] = Variant()
            return CostModel(OpRegistry(ops))

        self.assertEqual(custom(LinearOp).load("F5").graph, self.cm.load("F5").graph)
        changed = custom(Unsupported)
        self.assertEqual(changed.load("F5").reason, "missing_vjp")
        cache._memory.clear()
        self.assertEqual(changed.load("F5").reason, "missing_vjp")

    def test_editable_ir_is_isolated(self):
        entry = manifest(source("F5"))
        entry["ir"]["parameters"]["W"]["shape"][0] = 9
        entry["blocks"]["MLP"]["body"].clear()
        public_blocks()["MLP"]["body"].clear()
        self.assertTrue(public_blocks()["MLP"]["body"])
        self.assert_migrated(self.cm.load("F5"))

    def test_bound_signature_and_alias_lookup(self):
        library = self.cache / "models"
        self.enterContext(patch.dict(os.environ, COSTMODEL_MODEL_PATH=str(library)))
        for name in ("bad", "sparse"):
            path = library / name / "v1" / "model.yaml"
            path.parent.mkdir(parents=True)
            text = source("sparse").read_text().replace("model: sparse", f"model: {name}")
            extra = "bundle_name: other\nwrong: 1" if name == "bad" else "bundle_name: routed\nbind: {choices: 1}"
            path.write_text(text + "\n" + extra)
        bundle = self.cm.load("routed")
        self.assertEqual(self.cm.load("sparse"), bundle)
        self.assertEqual(bundle.structure["routing"]["layers"], bundle.graph.routers)
        self.assertEqual(model.ModelAnalyzer().structure("routed")["choices"], 1)
        self.assertEqual(self.cm.load("bad").reason, "structure")

    def test_conditions_and_public_block_scope(self):
        ir = manifest(source("Llama"))["ir"]
        ir["config"].update(enabled=False, mode={"enabled": False}, levels=[0, 1])
        for condition in ({"enabled": 0}, {"mode": {"enabled": 0}}):
            ir["network"].append(dict(use="Missing", out="x", when=condition))
        ir["blocks"] = {"MLP": {"in": ["x"], "out": "x", "body": "MLP"}}
        step = {"call": "MLP", "in": {"x": "x"}, "out": "x", "when": {"layer": "$levels"}}
        ir["network"][2]["body"][1]["residual"] = ["RMSNorm", step]
        graph = compile_ir(ir, self.cm.registry).graph
        self.assertEqual(len(graph.calls), len(self.cm.load("Llama").graph.calls))
        for layers in ([0, 2], [0, 0], True, -1):
            step["when"]["layer"] = layers
            with self.subTest(layers=layers), self.assertRaisesRegex(InputError, "layer"):
                compile_ir(ir, self.cm.registry)

    def test_signature_catalog(self):
        # Verify every D01 signature without expanding the training graphs.
        actual = []
        for name, version in sorted({key[:2] for key in FINGERPRINTS}):
            (path, entry), = model._manifests(name, version)
            self.assertEqual(path.name, "model.yaml")
            actual.extend((name, version, digest(loads(v["signature"]))) for v in entry["variants"])
        self.assertEqual(len(FINGERPRINTS), 39)
        self.assertCountEqual(actual, FINGERPRINTS.keys())
        self.assertEqual(self.cm.load(dict(name="projection")).reason, "ambiguous_version")
        self.assertFalse(list(self.cache.iterdir()))

    def test_alias_respects_library_precedence(self):
        root = ROOT / "models"
        (self.cache / "flash").mkdir()
        with patch.object(model, "LIBRARY", self.cache), patch.dict(os.environ, COSTMODEL_MODEL_PATH=str(root)):
            path, _, _ = model.ModelAnalyzer._select(dict(kind="flash"))
            self.assertEqual(path, root / "DeepSeek-V4.1-Flash" / "v1" / "model.yaml")

    def test_registry_compatibility(self):
        from costmodel.model.operators import IR_OPERATORS

        ops = self.cm.registry.definitions
        prior = OpRegistry({key: op for key, op in ops.items() if key not in IR_OPERATORS})
        for name in ("F5", "Llama"):
            env = self.environment(self.cm.load(name))
            prepared = self.cm.prepare(env["task"], env["hardware"], env["catalogs"])
            self.assertIs(prepared.require_registry(self.cm.registry), self.cm.registry)
            if name == "F5":
                self.assertEqual(prepared.operations.keys(), prior.definitions.keys())
                self.assertIs(prepared.require_registry(prior), prior)
                custom = OpRegistry({**ops, "Extra": ops["Linear", 1]})
                self.assertEqual(prepared.require_registry(custom).reason, "version")
            else:
                self.assertIn(("DenseAttention", 1), prepared.operations)
                self.assertEqual(prepared.require_registry(prior).reason, "version")

    def test_variant_isolation_and_visual_backward(self):
        spec = dict(kind="flash", vision_enabled=True, vision_frozen=False, index_projection="latent",
                    engram_projection="concat", engram_trainable=False)
        self.assert_migrated(self.cm.load(spec))
        normal = self.cm.load("flash")
        synthetic = self.cm.load(dict(kind="flash", source_version="synthetic-v1"))
        self.assert_migrated(synthetic)
        self.assertEqual(normal.graph, synthetic.graph)
        self.assertNotEqual(normal.fingerprint, synthetic.fingerprint)
        self.assertEqual(len(list(self.cache.glob("*/manifest.json"))), 3)
        self.assertEqual(self.cm.load(dict(spec, source_version="synthetic-v1")).reason, "missing_bundle")

    def test_fingerprinted_capture_fragments(self):
        for name in ("routed-rows", "synthetic-projection-64"):
            self.assert_migrated(self.cm.load(name))
        changed = manifest(source("routed-rows"))["ir"]
        changed["network"][0]["args"] = "((x, 1, slots), {})"
        with self.assertRaisesRegex(InputError, "version"):
            compile_ir(changed, self.cm.registry)

    def test_shared_and_frozen(self):
        ir = manifest(source("F5"))["ir"]
        del ir["evidence"]
        ir["parameters"]["W"]["shape"] = [3, 3]
        ir["parameters"]["V"] = dict(shape=[3, 3], frozen=True)
        linear = ir["network"][-1]
        ir["network"].extend([dict(linear, module="q", **{"in": dict(x="y", w="@W")}),
                              dict(linear, module="r", **{"in": dict(x="y", w="@V")})])
        graph = compile_ir(ir, self.cm.registry).graph
        w, v = [c.outputs["value"].value_id for c in graph.calls if c.op == "Parameter"]
        self.assertEqual(len(graph.contributions(w)), 2)
        self.assertEqual(graph.producer(graph.gradients[w].value_id).op, "GradSum")
        self.assertNotIn(v, graph.gradients)
        self.assertEqual([n.op for n in graph.calls if n.module == "r" and n.phase == "backward"], ["LinearDX"])

    def test_invalid_source(self):
        p = source("F5")
        for extra in ("loss: sum", "foo: !tag x", "other: 1", "blocks: &a [*a]"):
            with self.assertRaises(InputError):
                parse(p.read_text() + "\n" + extra, p)
        ir = manifest(p)["ir"]
        with self.assertRaisesRegex(InputError, "missing_semantics"):
            compile_ir(dict(ir, loss="custom"), self.cm.registry)
        with self.assertRaisesRegex(InputError, "objective"):
            compile_ir(dict(ir, objective="y"), self.cm.registry)
        ir["network"][1]["in"]["x"] = "absent"
        with self.assertRaisesRegex(InputError, r"model.yaml:\d+.*absent"):
            compile_ir(ir, self.cm.registry)
        ir = manifest(source("Mistral"))["ir"]
        ir["config"]["kv_heads"] = 3
        with self.assertRaisesRegex(InputError, "kv_heads"):
            compile_ir(ir, self.cm.registry)
        ir["config"]["kv_heads"] = 2
        self.assertEqual(len(compile_ir(ir, self.cm.registry).graph.parameters), 21)

    def test_invalid_guards_variants_and_ports(self):
        p = source("F5")
        for extra in ("symbols: {tokens: '>=9'}", "symbols: {tokens: [false, 9]}",
                      "routing: {}\nconfig: {layers: true, experts: 2, choices: 1}",
                      "routing: {}\nconfig: {layers: 1, experts: 1, choices: 2}",
                      "matrix: [[]]\nvariants: [{model: {}}]", "variants: [{model: [[kind, F5]]}]",
                      "matrix: [[{model: {a: false}}], [{model: {a: 0}}]]"):
            with self.subTest(extra=extra), self.assertRaises(InputError):
                parse(p.read_text() + "\n" + extra, p)
        with self.assertRaises(InputError):
            parse(b"\x80", p)
        schema = LinearOp.signature
        with self.assertRaisesRegex(InputError, "duplicate_port"):
            OpSchema(schema.inputs * 2, schema.outputs, schema.attrs)
        ir = manifest(p)["ir"]
        ir.update(config={"max_seq_len": 8}, bind={"max_seq_len": 4})
        bundle = compile_ir(ir, self.cm.registry)
        self.assertEqual(bundle.structure["symbols"]["length"], (1, 4))
        self.assertEqual(self.prepared(bundle).metadata["length"], 4)
        env = self.environment(bundle, length=5)
        env["task"]["symbols"] = {"length": 2}
        self.assertEqual(self.cm.prepare(env["task"], env["hardware"], env["catalogs"]).reason, "shape_guard")
        ir["inputs"] = [dict(shape=[4, 888], dtype="FP32")]
        with self.assertRaisesRegex(InputError, "signature"):
            compile_ir(ir, self.cm.registry)

    def test_rule_matching_before_layout_choice(self):
        from costmodel.task.catalog import RuleCatalog

        node = next(n for n in self.cm.load("F5").graph.calls if n.op == "Linear")
        rule = dict(op="Linear", version=1)
        catalog = RuleCatalog.build(dict(version=1, layouts=[
            dict(rule, id="a", match={"module": node.module}),
            dict(rule, id="b", match={"version": True}),
            dict(rule, id="c", match={"missing": None})],
            exchanges=[dict(id="d", version=1, match={"members": [0, 1]})]))
        choices, pending = LayoutPlanner(catalog).layouts((node,), {})
        self.assertFalse(pending)
        self.assertEqual(choices[node.id.index].rule, ("a", 1))
        self.assertFalse(catalog.exchanges({}, (False, 1)))
        self.assertTrue(catalog.exchanges({}, (0, 1)))

    def test_sparse_attention_sources_are_exact(self):
        path = ROOT / "models" / "DeepSeek-V4.1-Flash" / "v1" / "model.yaml"
        ir = manifest(path)["variants"][0]["ir"]
        ir["sources"]["kv"]["from"] = "compress.unknown.y"
        with self.assertRaisesRegex(InputError, "shared_source"):
            compile_ir(ir, self.cm.registry)
        ir["config"]["ratios"][0][-1] = False
        with self.assertRaisesRegex(InputError, "ratios"):
            compile_ir(ir, self.cm.registry)

    def test_capacity_and_inverse_slots(self):
        for width, gates in ((8, (Fraction(1, 2),)*2), (12, (Fraction(1, 4), Fraction(3, 4)))):
            rows = [dict(valid=True, experts=[0, 1], gates=gates)] * 4
            policy = dict(mode="actual", rows=rows, capacity=2, overflow="drop")
            table = build_routes(tuple(range(4)), 0, 0, policy, shape=(4, 2))
            self.assertEqual(table.histogram, (2, 2, 0, 0))
            slots = [(i, k, 0, expert, 1) for i, row in enumerate(table.rows) for k, expert in row.active()]
            self.assertEqual([(i, row.gates[k]) for i, row in enumerate(table.rows) for k, _ in row.active()],
                             [(i, gate) for i in range(2) for gate in gates])
            for columns, purposes in ((8, ("dispatch", "dx")), (width, ("y", "dy"))):
                pattern = dispatch((0, 1), slots, columns * 2)
                self.assertEqual(dict(pattern.inverse), {(i, k): (0, 1, k, i) for i in range(2) for k in range(2)})
                volumes = {r.purpose: dict(r.matrix) for r in pattern.requests if r.purpose in purposes}
                size = 64 if columns == 8 else 96
                expected = {p: {(0, 1) if p in ("dispatch", "dy") else (1, 0): size} for p in purposes}
                self.assertEqual(volumes, expected)
            b = GraphBuilder()
            x = b.source("packed", TensorSpec((4, 8)))
            w = b.parameter(ParameterRef("experts", (4, 8, width)))
            offsets = b.source("offsets", TensorSpec((5,), "int64", False))
            y = apply(b, "experts", "GroupedMatmul", dict(x=x, weights=[w], offsets=offsets),
                      dict(rows=table.histogram))["y"]
            backward(b, y)
            self.assertEqual((y.spec.shape, b.gradients[x.value_id].spec.shape), ((4, width), (4, 8)))
            self.assertEqual([n.work.flops for n in b.calls if n.traits.get("grouped")],
                             [512 if width == 8 else 768] * 3)

    def environment(self, bundle, *, length=4, routing=None):
        env = config("f5")
        task = env["task"]
        load = task["load"]
        task.update(model=bundle, length=length, loss=bundle.structure["loss"])
        load.update(length=length, layers=list(bundle.graph.routers))
        if routing is not None:
            load["routing"] = routing
        load["sequences"][0]["updates"][0]["packs"][0].update(
            capacity=length, documents=[[0, length]], labels=[[i, 1, 1] for i in range(length)])
        return env

    def prepared(self, bundle, **options):
        env = self.environment(bundle, **options)
        return self.cm.prepare(env["task"], env["hardware"], env["catalogs"]).graph

    def test_bound_view_and_segment(self):
        ir = manifest(source("F5"))["ir"]
        view = {"shape": ["$tokens", 3], "strides": [4, 1]}
        ir["network"][1:1] = [
            {"call": "View", "in": {"x": "x"}, "attrs": view, "out": "x"},
            {"call": "Input", "attrs": {"name": "map", "shape": [2]}, "out": "map"},
            {"call": "Segment", "in": {"x": "x", "map": "map"}, "out": "x",
             "attrs": {"rows": "$tokens", "references": "$tokens"}},
        ]

        def bind(length):
            env = self.environment(compile_ir(ir, self.cm.registry), length=length)
            return self.cm.prepare(env["task"], env["hardware"], env["catalogs"])

        self.assertEqual(bind(2).reason, "bounds")
        view["strides"] = [3, 1]
        self.assertEqual(bind(4).location, "Segment.map")
        self.assertFalse(bind(2).graph.gaps)

    def test_bound_copy_and_reduction_work(self):
        ir = manifest(source("F5"))["ir"]
        ir["network"].insert(1, {"call": "Copy", "in": {"x": "x"}, "attrs": {"dtype": "BF16"}, "out": "x"})
        ir["network"].extend([
            {"call": "Reduce", "in": {"x": "y"}, "attrs": {"axis": 1}, "out": "rows"},
            {"call": "Reduce", "in": {"x": "rows"}, "attrs": {"axis": 0}, "out": "total"},
        ])
        ir["objective"] = "total"
        bundle = compile_ir(ir, self.cm.registry)
        for dtype, casts in (("BF16", 0), ("FP32", 12)):
            env = self.environment(bundle)
            env["task"]["precision"] = dtype
            calls = self.cm.prepare(env["task"], env["hardware"], env["catalogs"]).graph.calls
            self.assertEqual([n.work.counts["cast"] for n in calls if n.op.startswith("Copy")], [casts, casts])
            self.assertEqual([n.work.counts["add"] for n in calls if n.op == "Reduce"], [16, 3])

    def test_individual_expert_gradients(self):
        blocks = public_blocks()
        moe = blocks["MoE"]
        gate = moe["parameters"].pop("gate")
        names = [f"gate{i}" for i in range(4)]
        for i, name in enumerate(names):
            moe["parameters"][name] = dict(gate, shape=gate["shape"][1:], frozen=i == 2)
        step = next(s for s in moe["body"] if s.get("role") == "gate")
        step["in"]["weights"] = ["@" + name for name in names]
        bundle = compile_ir(manifest(source("Mixtral"))["ir"], self.cm.registry, public=blocks)
        rows = [dict(valid=True, experts=[0, i], gates=[0.5, 0.5]) for i in (1, 2, 1, 1)]
        graph = self.prepared(bundle, routing=dict(mode="actual", rows=rows))
        grads = [(n.attrs["group"], n.work.flops) for n in graph.calls
                 if n.op == "GroupedDW" and len(n.outputs["grad"].spec.shape) == 2]
        self.assertEqual(grads, [(0, 4096), (1, 3072), (3, 0)] * 2)
        plan = self.cm.compile(self.two_rank_task(bundle, rows * 2), dict(D=2, E=2))
        work = [0, 0]
        for key, launch in plan.instructions.items():
            if key.operation != "GroupedDW" or len(next(iter(launch.cost.outputs.values())).shape) != 2:
                continue
            flops = launch.cost.effectiveWork.flops
            work[key.rank] += flops
            for (_, port), block in launch.cost.inputs.items():
                if port in ("dy", "x"):
                    self.assertEqual(flops, 2 * block.shape[0] * 16 * 32)
        self.assertEqual(work, [2 * (8192 + 6144), 0])

    def test_bound_compositions_and_input_guards(self):
        group = dict(path="extra", nodes=[2], inputs={"x": [0, "value"]}, outputs={"y": [2, "y"]})
        bundle = self.cm.load(dict(kind="nested", compositions=[group]))
        self.assertIn("extra", self.prepared(bundle).metadata["compositions"])
        self.assertNotIn("extra", self.cm.load("nested").graph.metadata["compositions"])
        group.update(nodes=[4], inputs={"x": [2, "y"], "map": [3, "value"]}, outputs={"y": [4, "y"]})
        bundle = self.cm.load(dict(kind="F5", compositions=[group]))
        region = self.prepared(bundle).metadata["compositions"]["extra"]
        self.assertEqual((region["nodes"], region["outputs"]["y"]), ((), region["inputs"]["x"]))
        env = self.environment(bundle)
        for options, reason in ((dict(symbols={"tokens": 5}), "shape_guard"),
                                (dict(precision_overrides={"typo.Linear": {}}), "unknown_selector")):
            result = self.cm.prepare(dict(env["task"], **options), env["hardware"], env["catalogs"])
            self.assertEqual(result.reason, reason)

    def test_graph_port_and_owner_conflicts(self):
        b = GraphBuilder()
        x = b.parameter(ParameterRef("x", (3,), shared="W"))
        with self.assertRaises(InputError):
            b.parameter(ParameterRef("W", (3,), shared="other"))
        self.assertIs(b.parameter(ParameterRef("W", (3,))), x)
        with self.assertRaises(InputError):
            b.append("Add", [("x", x), (PortKey("x"), x)], {}, {})
        self.assertEqual(len(b.calls), 1)

    def test_causal_value_only_gradient(self):
        b = GraphBuilder()
        inputs = {name: b.source(name, TensorSpec((4, 4), differentiable=name == "v"))
                  for name in ("q", "k", "v", "rotary")}
        out = apply(b, "attn", "CausalSDPA", inputs, dict(heads=1, kv_heads=1, d=4, length=4))
        backward(b, out["y"])
        grad, = [n for n in b.calls if n.op == "CausalSDPAGrad"]
        self.assertEqual({key.name for key, _ in grad.inputs.items()}, {"q", "k", "rotary", "dy", "lse"})

    def test_attention_and_grouped_query_costs(self):
        for name, kv in (("Llama", 2), ("Mistral", 1)):
            bundle = self.cm.load(name)
            self.assertEqual(bundle.coverage["mode"], "static")
            for length in (4, 7):
                graph = self.prepared(bundle, length=length)
                self.assertFalse(graph.gaps)
                qkvo = 2 * 16 * (16 + kv * 8)
                self.assertEqual(graph.work["parameters"], 32*16*2 + 16 + 2*(qkvo + 3*16*32 + 2*16))
                attention = [n for n in graph.calls if n.op == "DenseAttention"]
                self.assertEqual(len(attention), 2)
                for node in attention:
                    self.assertEqual(node.inputs["k"].spec.shape, (length, kv*8))
                    self.assertEqual(node.work.flops, 4*length**2*16)
                    dy, = [n for n in graph.calls if n.forward == node.id]
                    self.assertEqual(dy.work.flops, 2*node.work.flops)
                    self.assertEqual(dy.inputs["softmax"].spec.dtype, "FP32")
                    self.assertEqual(dy.inputs["probabilities"].spec.shape, (length, 2, length))
                    self.assertEqual(dy.outputs["k"].spec.shape, node.inputs["k"].spec.shape)
                self.assertFalse(any(n.op.startswith("aten.") for n in graph.calls))

    def test_routing_changes_bound_forward_and_backward(self):
        bundle = self.cm.load("Mixtral")
        self.assertEqual(dict(bundle.graph.routers), {0: (4, 2), 1: (4, 2)})
        rows = [dict(valid=True, experts=[0, 1], gates=[0.5, 0.5])] * 4
        for cap in (4, 2, 0):
            graph = self.prepared(bundle, routing=dict(mode="actual", rows=rows, capacity=cap, overflow="drop"))
            self.assertFalse(graph.gaps)
            self.assertEqual(graph.metadata["route.0"], (cap, cap, 0, 0))
            grouped = [n for n in graph.calls if n.traits.get("grouped")]
            self.assertEqual(len(grouped), 2*3*3)
            for n in grouped:
                self.assertEqual(n.domain["rows"], (cap, cap, 0, 0))
                self.assertEqual(n.work.flops, 2*2*cap*16*32)
            for n in graph.calls:
                if n.op == "CompactDispatch":
                    self.assertEqual(n.outputs["y"].spec.shape, (2*cap, 16))
                if n.op == "CompactCombine":
                    self.assertEqual(n.work.counts["mul"], 2*cap*16)
                if n.op == "SoftmaxRouterGrad":
                    self.assertEqual(n.inputs["probabilities"].spec.shape, (4, 4))

    def two_rank_task(self, bundle, rows=None, **layouts):
        from tests.test_traffic import two_devices

        env = self.environment(bundle, routing=dict(mode="actual", rows=rows) if rows else None)
        two_devices(env)
        task, catalog = env["task"], env["catalogs"]
        if rows:
            task["global_batch"] = 2
            task["load"]["sequences"][0]["updates"][0]["packs"] *= 2
        ops = {n.op for n in bundle.graph.calls if not n.traits.get("control")}
        for name in sorted(ops - {rule["op"] for rule in catalog["layouts"]}):
            catalog["layouts"].append(dict(id="layout-" + name, version=1, op=name))
            catalog["kernels"].append(dict(id=name, version=1, op=name, discrete=dict(slots=1)))
        catalog["exchanges"][0].update(service=dict(discrete=dict(engines="D2H")), count_bytes=0)
        for rule in catalog["layouts"]:
            rule.update(layouts.get(rule["op"], {}))
        return self.cm.prepare(task, env["hardware"], catalog)

    def test_pipeline_sources_and_context_owners(self):
        task = self.two_rank_task(self.cm.load("Llama"))
        planner = LayoutPlanner(task.catalog, task.workload)
        stages = planner.partition(task.graph, dict(P=2))
        self.assertIn(("head.weight", 1), stages.parameters)
        self.assertFalse({d.port for d in stages.demands} & {"labels", "weights", "upstream"})
        groups = planner.partition(task.graph, dict(C=2, T=2, domains=[[0, 1, 2, 3]]))
        self.assertEqual({d.members for d in groups.demands if d.kind == "Context"}, {(0, 2), (1, 3)})

    def test_projection_axes_and_contributors(self):
        bundle = self.cm.load("F5")
        before = self.cm.trace("F5").fingerprint
        for axes, shape, ranks in ((dict(w=-1, y=-1), (3, 3), (0,)), (dict(x=0, y=0), (5, 3), (0, 1))):
            rules = {op: dict(axes=axes, tail="uneven") for op in ("Linear", "LinearDX", "LinearDW")}
            task = self.two_rank_task(bundle, **rules)
            self.assertIsInstance(task.logical_graph, TrainingGraph)
            self.assertEqual(task.logical_graph.fingerprint, before)
            self.assertFalse(hasattr(task.logical_graph, "metadata"))
            plan = LayoutPlanner(task.catalog, task.workload).partition(task.graph, dict(T=2, domains=[[0, 1]]))
            self.assertEqual({local.rank for local in plan.calls.values() if local.op == "Linear"}, {0, 1})
            weight = plan.parameters["W", 0]
            self.assertEqual((weight.shape, weight.contributors), (shape, ranks))

    def test_local_elementwise_and_attention_work(self):
        task = self.two_rank_task(self.cm.load("Llama"), Add=dict(axes=dict(left=1, right=1, y=1)),
                                  DenseAttention=dict(axes=dict(q=1, k=1, v=1, y=1, probabilities=1, softmax=1)))
        plan = self.cm.compile(task, dict(T=2, domains=[[0, 1]]))
        for op, metric, count in (("Add", "add", 32), ("DenseAttention", "exp", 16)):
            self.assertEqual({launch.cost.effectiveWork.counts[metric] for k, launch in plan.instructions.items()
                              if k.operation == op}, {count})

    def test_attention_head_coverage(self):
        config = dict(T=2, domains=[[0, 1]], kv_mode="repeat", kv_inverse="sum")
        for model in ("Llama", "Mistral"):
            bundle = self.cm.load(model)
            for port in ("q", "k", "v"):
                task = self.two_rank_task(bundle, DenseAttention=dict(axes={port: 1}))
                self.assertEqual(self.cm.compile(task, config).reason, "row_layout")
            task = self.two_rank_task(bundle, DenseAttention=dict(axes=dict(q=1, y=1, probabilities=1, softmax=1)))
            plan = self.cm.compile(task, config)
            self.assertEqual({t.cost.effectiveWork.counts["rotary"] for k, t in plan.instructions.items()
                              if k.operation == "DenseAttention"}, {192})

    def test_layout_choice_types(self):
        bundle = self.cm.load("F5")
        task = self.two_rank_task(bundle)
        for field in ("layouts", "implementations", "algorithms", "locked", "SP"):
            self.assertEqual(self.cm.compile(task, {field: "false"}).reason, "schema")
        task = self.two_rank_task(bundle, Linear=dict(sp="false"))
        self.assertEqual(self.cm.compile(task, dict(T=2, domains=[[0, 1]])).reason, "schema")

    def test_two_routed_layers_on_one_dma_engine(self):
        blocks = public_blocks()
        blocks["MoE"]["body"] = blocks["TopKMoE"]["body"]
        full = compile_ir(manifest(source("Mixtral"))["ir"], self.cm.registry, public=blocks)
        for bundle in (self.cm.load("Mixtral"), full):
            self.check_routed_plan(bundle)

    def check_routed_plan(self, bundle):
        rows = [dict(valid=True, experts=[0, 1], gates=[0.5, 0.5])] * 8
        plan = self.cm.compile(self.two_rank_task(bundle, rows), dict(D=2, E=2))
        returns = [c for c in plan.exchanges.calls if c.request.purpose == "dx"]
        self.assertEqual([c.request.position[2] for c in returns], [1, 0])
        self.assertEqual([sum(m.payload for m in c.messages) for c in returns], [256, 256])
        for key, launch in plan.instructions.items():
            work = launch.cost.effectiveWork
            if key.operation == "SwiGLU":
                self.assertEqual(work.counts["sigmoid"], 512 if key.rank == 0 else 0)
            if key.operation in ("GroupedMatmul", "GroupedDX", "GroupedDW"):
                self.assertEqual(work.flops, 16384 if key.rank == 0 else 0)
            if key.operation in ("CompactCombine", "Combine"):
                self.assertEqual(work.counts["mul"], 128)

    def test_public_variant_and_cache_invalidation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.enterContext(patch.dict(os.environ, COSTMODEL_MODEL_PATH=folder))
            variant = root / "operators" / "custom.yaml"
            variant.parent.mkdir()
            path = root / "Custom" / "v1" / "model.yaml"
            path.parent.mkdir(parents=True)
            path.write_text(source("Llama").read_text().replace("Llama", "Custom").replace("Attention", "Fast"))
            self.assertEqual(self.cm.load("Custom").reason, "missing_semantics")
            variant.write_text("blocks:\n  Fast: {extends: Base}\n"
                               "  Base: {extends: Attention, replace: {DenseAttention: FastCore}}\n")
            self.assertEqual(self.cm.load("Custom").reason, "missing_semantics")
            ops = self.cm.registry
            cm = CostModel(OpRegistry({**ops.definitions, "FastCore": ops.resolve("DenseAttention")}))
            self.assertEqual(sum(n.op == "FastCore" for n in cm.load("Custom").graph.calls), 2)
            variant.write_text(variant.read_text().replace("FastCore", "DenseAttention"))
            self.assertEqual(sum(n.op == "DenseAttention" for n in cm.load("Custom").graph.calls), 2)
            variant.write_text(variant.read_text().replace("DenseAttention:", "Unknown:"))
            self.assertEqual(cm.load("Custom").reason, "operator_mapping")
            variant.write_text("blocks:\n  Fast: {extends: Base}\n  Base: {extends: Fast}\n")
            self.assertEqual(cm.load("Custom").reason, "operator_mapping")

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "optional offline capture")
    def test_moe_variant_passes_config_to_router(self):
        from transformers.models.mixtral import modeling_mixtral
        from costmodel.model.capture import capture_ir, Draft

        class TrackedMoE(modeling_mixtral.MixtralSparseMoeBlock):
            pass

        with TemporaryDirectory() as folder:
            variant = Path(folder) / "operators" / "tracked.yaml"
            variant.parent.mkdir()
            variant.write_text("""blocks:
  TrackedMoE:
    extends: MoE
    match: [TrackedMoE]
    config: {track: router_statistics}
    replace:
      SoftmaxRouter: {call: SoftmaxRouter, attrs: {statistics: $track}}
""")
            with patch.object(modeling_mixtral, "MixtralSparseMoeBlock", TrackedMoE):
                draft = capture_ir(prototype("Mixtral", router_statistics=True), library=folder)
            self.assertIsInstance(draft, Draft)
            self.assertEqual(draft.counts["TrackedMoE"], 2)
            routers = [n for n in draft.reference.graph.calls if n.op == "SoftmaxRouter"]
            self.assertEqual([(n.attrs["choices"], n.attrs["statistics"]) for n in routers], [(2, True)] * 2)
            self.assertNotIn("SoftmaxRouter", draft.yaml)

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "optional offline capture")
    def test_transformers_capture_and_native_flops(self):
        import torch
        from torch.utils.flop_counter import FlopCounterMode
        from costmodel.model.capture import capture_ir, Draft

        for name in ("Llama", "Mixtral", "Mistral"):
            factory = prototype(name)
            draft = capture_ir(factory)
            self.assertIsInstance(draft, Draft)
            ir = parse(draft.yaml, source(name))["ir"]
            self.assertEqual(ir, manifest(source(name))["ir"])
            self.assertEqual(draft.counts["Attention"], 2)
            bundle = self.cm.load(name)
            self.assertEqual(draft.reference.fingerprint, bundle.fingerprint)
            graph = self.prepared(bundle)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2)
                native = factory().model
                self.assertEqual(sum(p.numel() for p in native.parameters()), graph.work["parameters"])
                mask = torch.zeros(1, 1, 4, 4, dtype=torch.bfloat16)
                with FlopCounterMode(display=False) as counter:
                    logits = native(torch.arange(4)[None], attention_mask=mask).logits
                    labels = torch.ones(4, dtype=torch.long)
                    torch.nn.functional.cross_entropy(logits[0].float(), labels).backward()
                self.assertEqual(counter.get_total_flops(), graph.effective_flops)
        tied = capture_ir(prototype("Llama", tie_word_embeddings=True)).reference.graph
        table = next(n for n in tied.calls if n.op == "Embedding").inputs["table"]
        self.assertEqual(len(tied.contributions(table.value_id)), 2)
        unsupported = capture_ir(prototype("Mistral", sliding_window=128))
        self.assertEqual((unsupported.status, unsupported.reason), ("PENDING", "missing_semantics"))
        self.assertIn("self_attn", unsupported.location)
        unknown = capture_ir(prototype("Llama"), loss="custom")
        self.assertEqual((unknown.status, unknown.reason), ("PENDING", "missing_semantics"))

    @unittest.skipUnless(find_spec("torchtitan"), "optional TorchTitan")
    def test_torchtitan_causal_sdpa(self):
        from costmodel.model.capture import capture_ir, Draft
        from costmodel.model.capture.torchtitan import factory

        path = self.cache / "config.json"
        path.write_text(json.dumps(dict(dim=16, n_layers=2, n_heads=2, n_kv_heads=1,
                                        vocab_size=32, multiple_of=8, max_seq_len=16)))
        draft = capture_ir(factory(path, "Titan", "v1"))
        self.assertIsInstance(draft, Draft)
        self.assertEqual(draft.counts["RotaryBuffer"], 1)
        graph = self.prepared(draft.reference)
        self.assertEqual(graph.work["parameters"], 7248)
        view, = [n for n in graph.calls if n.op == "View"]
        self.assertEqual(view.inputs["x"].spec.shape, (16, 8))
        self.assertEqual(view.outputs["y"].spec.shape, (4, 8))
        env = self.environment(draft.reference, length=20)
        self.assertEqual(self.cm.prepare(env["task"], env["hardware"], env["catalogs"]).reason, "shape_guard")
        for op, cost in (("CausalSDPA", 4*16*10), ("CausalSDPAGrad", 10*16*10)):
            calls = [n for n in graph.calls if n.op == op]
            self.assertEqual([n.work.flops for n in calls], [cost, cost])
        self.assertEqual(calls[0].inputs["lse"].spec.shape, (4, 2))

    @unittest.skipUnless(find_spec("swift") and find_spec("transformers"), "optional MS-Swift")
    def test_swift_local_dummy_model(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        from costmodel.model.capture import capture_ir, Draft
        from costmodel.model.capture.ms_swift import factory

        vocab = {"<unk>": 0, "<pad>": 1, **{str(i): i for i in range(2, 32)}}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>").save_pretrained(self.cache)
        config = prototype("Llama", architectures=["LlamaForCausalLM"]).args[0]
        config.save_pretrained(self.cache)
        draft = capture_ir(factory(self.cache, "Llama", "v1", model_type="llama"))
        self.assertIsInstance(draft, Draft)
        self.assertEqual(draft.yaml, source("Llama").read_text())
