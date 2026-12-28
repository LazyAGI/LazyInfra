"""Small equivalence witnesses for the opt-in Model IR prototypes."""
from collections import OrderedDict
from copy import deepcopy
from fractions import Fraction
from functools import partial
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from costmodel.common.contracts import InputError
from costmodel.model import cache, model
from costmodel.model.builder import GraphBuilder
from costmodel.model.compiler import compile_ir
from costmodel.model.graph import ParameterRef, TensorSpec
from costmodel.model.ir import manifest, parse
from costmodel.model.operators import OpRegistry
from costmodel.model.operators.expand import apply, backward
from costmodel.model.routing import build_routes
from costmodel.planning.patterns import dispatch
from costmodel.prediction import CostModel
from tests import ROOT, config

LIBRARY = ROOT / "tests" / "fixtures" / "ir"


def source(name):
    return LIBRARY / name / "v1" / "model.yaml"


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

    def library(self):
        self.enterContext(patch.dict(os.environ, COSTMODEL_MODEL_PATH=str(LIBRARY)))
        self.enterContext(patch.object(model, "LIBRARY", ROOT / "models" / "ir"))

    def test_migrated_signatures(self):
        old = {name: self.cm.load(name) for name in ("F5", "flash")}
        self.library()
        self.assertEqual(model.ModelAnalyzer().structure("flash"), old["flash"].graph.metadata["structure"])
        self.assertFalse(list(self.cache.iterdir()))
        for name, expected in old.items():
            actual = self.cm.load(name)
            self.assertEqual(actual.fingerprint, expected.fingerprint)
            self.assertEqual(actual.graph, expected.graph)
        graph = self.cm.load("DeepSeek-V4.1-Flash").graph
        self.assertEqual((len(graph.calls), len(graph.parameters), len(graph.values.aliases)), (3899, 586, 161))
        merge = graph.calls[3148]
        self.assertEqual(merge.op, "GradSum")
        self.assertEqual([v.value_id.node.index for _, v in merge.inputs.items()],
                         [2892, 2943, 2994, 3045, 3096, 3147])
        self.assertEqual(self.cm.load(dict(kind="flash", engram_trainable=1)).reason, "missing_bundle")

    def test_disk_and_corrupt_cache(self):
        self.library()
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

    def test_signature_catalog(self):
        # Only inspect D01 signatures here. Full D02 equivalence is a separate migration check.
        total = 0
        for path in [*LIBRARY.glob("*/v1/model.yaml"), *(ROOT / "models/ir").glob("*/v1/model.yaml")]:
            if path.parent.parent.name in ("Llama", "Mistral", "Mixtral"):
                continue
            candidate = manifest(path)
            (_, legacy), = model._manifests(candidate["bundle_name"], "v1")
            expected = [v["signature"] for v in legacy["variants"]]
            self.assertCountEqual([v["signature"] for v in candidate["variants"]], expected)
            total += len(expected)
        self.assertEqual(total, 39)
        self.library()
        self.assertEqual(self.cm.load(dict(name="projection")).reason, "ambiguous_version")
        self.assertFalse(list(self.cache.iterdir()))

    def test_alias_respects_library_precedence(self):
        root = ROOT / "models" / "ir"
        with patch.dict(os.environ, COSTMODEL_MODEL_PATH=str(root)):
            path, _, _ = model.ModelAnalyzer._select(dict(kind="flash"))
            self.assertEqual(path, root / "DeepSeek-V4.1-Flash" / "v1" / "model.yaml")

    def test_registry_compatibility(self):
        from costmodel.model.operators import IR_OPERATORS

        self.library()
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
        expected = self.cm.load(spec)
        self.library()
        self.assertEqual(self.cm.load(spec), expected)
        normal = self.cm.load("flash")
        synthetic = self.cm.load(dict(kind="flash", source_version="synthetic-v1"))
        self.assertEqual(normal.graph, synthetic.graph)
        self.assertNotEqual(normal.fingerprint, synthetic.fingerprint)
        self.assertEqual(len(list(self.cache.glob("*/manifest.json"))), 3)
        self.assertEqual(self.cm.load(dict(spec, source_version="synthetic-v1")).reason, "missing_bundle")

    def test_fingerprinted_capture_fragments(self):
        names = ("routed-rows", "synthetic-projection-64")
        expected = [self.cm.load(name) for name in names]
        self.library()
        for name, original in zip(names, expected):
            self.assertEqual(self.cm.load(name), original)
        changed = deepcopy(manifest(source("routed-rows"))["ir"])
        changed["network"][0]["args"] = "((x, 1, slots), {})"
        with self.assertRaisesRegex(InputError, "version"):
            compile_ir(changed, self.cm.registry)

    def test_shared_and_frozen(self):
        ir = deepcopy(manifest(source("F5"))["ir"])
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
        ir = deepcopy(manifest(p)["ir"])
        with self.assertRaisesRegex(InputError, "missing_semantics"):
            compile_ir(dict(ir, loss="custom"), self.cm.registry)
        with self.assertRaisesRegex(InputError, "objective"):
            compile_ir(dict(ir, objective="y"), self.cm.registry)
        ir["network"][1]["in"]["x"] = "absent"
        with self.assertRaisesRegex(InputError, r"model.yaml:\d+.*absent"):
            compile_ir(ir, self.cm.registry)
        ir = deepcopy(manifest(source("Mistral"))["ir"])
        ir["config"]["kv_heads"] = 3
        with self.assertRaisesRegex(InputError, "kv_heads"):
            compile_ir(ir, self.cm.registry)
        ir["config"]["kv_heads"] = 2
        self.assertEqual(len(compile_ir(ir, self.cm.registry).graph.parameters), 21)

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

    def test_attention_and_grouped_query_costs(self):
        self.library()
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
        self.library()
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

    def test_two_routed_layers_on_one_dma_engine(self):
        from tests.test_traffic import two_devices

        self.library()
        bundle = self.cm.load("Mixtral")
        rows = [dict(valid=True, experts=[0, 1], gates=[0.5, 0.5])] * 8
        env = self.environment(bundle, routing=dict(mode="actual", rows=rows))
        two_devices(env)
        task, catalog = env["task"], env["catalogs"]
        task["global_batch"] = 2
        task["load"]["sequences"][0]["updates"][0]["packs"] *= 2
        ops = {n.op for n in bundle.graph.calls if not n.traits.get("control")}
        for name in sorted(ops - {rule["op"] for rule in catalog["layouts"]}):
            catalog["layouts"].append(dict(id="layout-" + name, version=1, op=name))
            catalog["kernels"].append(dict(id=name, version=1, op=name, discrete=dict(slots=1)))
        catalog["exchanges"][0].update(service=dict(discrete=dict(engines="D2H")), count_bytes=0)
        prepared = self.cm.prepare(task, env["hardware"], catalog)
        plan = self.cm.compile(prepared, dict(D=2, E=2))
        returns = [c for c in plan.exchanges.calls if c.request.purpose == "dx"]
        self.assertEqual([c.request.position[2] for c in returns], [1, 0])
        self.assertEqual([sum(m.payload for m in c.messages) for c in returns], [256, 256])
        for key, launch in plan.instructions.items():
            work = launch.cost.effectiveWork
            if key.operation == "SwiGLU":
                self.assertEqual(work.counts["sigmoid"], 512 if key.rank == 0 else 0)
            if key.operation in ("GroupedMatmul", "GroupedDX", "GroupedDW"):
                self.assertEqual(work.flops, 16384 if key.rank == 0 else 0)
            if key.operation == "CompactCombine":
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

        self.library()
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
