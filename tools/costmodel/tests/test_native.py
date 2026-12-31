import gc
import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from costmodel import native
from costmodel.common.io import read
from costmodel.compiler import distribute
from costmodel.ir import GradientTargets, Mesh, trace
from costmodel.ops import (
    Component,
    Linear,
    LogicalResult,
    Op,
    Phase,
    Schema,
    register_op,
)
from costmodel.scheduling import Scheduler


class ExtensionTest(unittest.TestCase):
    def test_selective_dispatch_and_lifetime(self):
        contexts = []

        class CustomLinear(Linear):
            def workload(self, ctx):
                contexts.append(ctx)
                phase = super().workload(ctx)
                phase.compute = {"Custom": 5}
                phase.add_compute("Custom", 2)
                return phase

        register_op("CustomLinear", CustomLinear(), version="2")
        gc.collect()
        graph = trace(
            "flow Net [x] -> [y] { [x] -> CustomLinear<out:8> -> [y] }",
            {"x": {"shape": [2, 8]}},
            goals=GradientTargets(inputs=["x"]),
        )
        self.assertEqual(sum(c["callbacks"] for c in graph.stats.values()), 0)
        self.assertEqual(graph.stats["workload"]["calls"], 0)
        data = graph.portable()
        loaded = native.load(data)
        self.assertEqual(sum(c["calls"] for c in loaded.stats.values()), 0)
        result = distribute(loaded, Mesh())
        self.assertEqual(result.stats["partition"]["callbacks"], 0)
        self.assertEqual(result.stats["workload"]["callbacks"], 3)
        self.assertEqual(result.summary["compute"], {"Custom": 21})
        self.assertIs(contexts[0].op, contexts[2].op)
        self.assertIs(contexts[1].op.op.op.schema, native.schema("CustomLinear"))
        del result, loaded, graph
        self.assertEqual([c.phase.name for c in contexts], ["Forward", "Dgrad", "Wgrad"])
        self.assertEqual(contexts[0].op.x.logical.shape, [2, 8])
        data["logic"]["declarations"][0]["version"] = "1"
        with self.assertRaisesRegex(ValueError, "incompatible schema"):
            native.load(data)

    def test_nested_mutations(self):
        spec = native.TensorSpec([2, 8])
        logical = LogicalResult({"Y": spec}, routes={"Y": ["X"]})
        with self.assertRaises(AttributeError):
            logical.routes["Y"].append("W")
        with self.assertRaises(TypeError):
            logical.params["W"] = spec
        with self.assertRaises(TypeError):
            logical.forward.compute["Custom"] = 7
        with self.assertRaises(ValueError):
            logical.forward.add_compute("Custom", -1)
        self.assertEqual(logical.forward.compute, {})
        with self.assertRaises(TypeError):
            logical.outputs["Y"].shape[0] = 3
        logical.forward.reads = ["X"]
        read = logical.forward.reads[0]
        with self.assertRaises(AttributeError):
            logical.forward.reads.append("W")
        logical.forward.reads += ("W",)
        self.assertEqual((read.ref, logical.forward.reads[1].ref), ("X", "W"))
        local = native.PartitionResult()
        local.grad_layout = {"X": {"tp": "P"}}
        with self.assertRaises(TypeError):
            local.grad_layout["X"]["tp"] = "R"
        local.grad_layout = {**local.grad_layout, "W": {"tp": "S0"}}
        self.assertEqual(local.grad_layout["W"]["tp"], "S0")

    def test_extension_initialization(self):
        class Declared(Linear):
            components = (Component("gemm", {"factor": 2}),)

        class CustomInit(Linear):
            def __init__(self):
                super().__init__()

        register_op("Declared", Declared())
        self.assertEqual(native.components("Declared")[0].capability, "gemm")
        with self.assertRaisesRegex(ValueError, "initialization"):
            register_op("Init", CustomInit())
        op = Declared()
        op.infer = lambda c: None
        with self.assertRaisesRegex(ValueError, "define infer on the class"):
            register_op("Dynamic", op)

    def test_custom_and_declarative_op(self):
        class Gate(Op):
            def infer(self, c):
                return LogicalResult({"Y": c.x})

            def backward(self, c):
                return [Phase("Backward", ["dY"], ["dX"])]

            def partition(self, c):
                return super().partition(c)

            def workload(self, c):
                p = c.phase
                p.compute = {"Gate": c.op.x.size(c.op.mesh)}
                return p

        register_op("Gate", Gate(), Schema("Gate"))
        register_op("Atomic", Linear(), components=[Component("gemm", {"factor": 2})])
        graph = trace(
            "flow Net [x] -> [y] { [x] -> Gate -> Gate -> Atomic<out:8> -> [y] }",
            {"x": {"shape": [2, 8]}},
            goals=GradientTargets(inputs=["x"]),
        )
        result = distribute(graph, Mesh())
        self.assertEqual(graph.stats["infer"]["callbacks"], 2)
        self.assertEqual(graph.stats["backward"]["callbacks"], 2)
        self.assertEqual(result.stats["workload"]["callbacks"], 4)
        self.assertEqual(result.stats["partition"]["callbacks"], 2)
        self.assertEqual(result.summary["compute"]["Gate"], 64)
        self.assertEqual(len(result["nodes"]), 3)
        self.assertEqual(native.components("Atomic")[0].capability, "gemm")

    def test_per_plan_state(self):
        class Strategy(native.ScheduleStrategy):
            def schedule(self, graph):
                return native.ExecutablePlan(graph, "run", "test")

        class Policies(Scheduler):
            def strategies(self, graph, hardware):
                return [Strategy(), Strategy()]

        graph = native.DistributedIR(
            "candidate", "job", [native.Rank("a", 16), native.Rank("b", 32)],
            resources=[native.Resource("sm", native.ResourceKind.SM_SLOTS, 1)],
        )
        plans = Policies().plans(graph, native.HardwareModel([], []))
        self.assertIsInstance(plans, tuple)
        plan, other = plans
        self.assertIs(plan.graph, other.graph)
        self.assertIsNot(plan, other)
        a, b = native.RunState(plan), native.RunState(plan)
        self.assertEqual(a.ranks, tuple(a.ranks))
        a.ranks[1].live_bytes = 12
        self.assertEqual((a.ranks[0].live_bytes, b.ranks[1].live_bytes), (0, 0))
        exact = Fraction(2**15000 + 1, 3)
        rank = a.ranks[-1]
        rank.remaining_work = [0]
        with self.assertRaises(TypeError):
            rank.remaining_work[0] = exact
        rank.set_remaining_work(0, exact)
        self.assertEqual(a.ranks[1].remaining_work[0], exact)
        self.assertEqual(b.ranks[1].remaining_work, ())
        with self.assertRaises(ValueError):
            a.active_phases = []
        a.active_phases = [[1]]
        with self.assertRaises(AttributeError):
            a.active_phases[0].append(2)
        a.set_active_phases(0, [1, 2])
        self.assertEqual(a.active_phases, ((1, 2),))
        del a
        gc.collect()
        self.assertEqual(rank.live_bytes, 12)
        self.assertEqual(native.Measurement("link", "copy", 8, exact).elapsed_ns, exact)


class CompatibilityTest(unittest.TestCase):
    def test_alias_scope(self):
        source = """flow Net<p=true> [x] -> [y] {
            match $p -> [h] {
                true  { [x] -> a:SiLU -> [h] }
                false { [x] -> a:SiLU -> [h] }
            }
            [h] -> b:SiLU -> [y]
        }"""
        inputs = {"x": {"shape": [1, 4, 8]}}
        self.assertEqual(trace(source, inputs).node_count, 2)
        with self.assertRaisesRegex(ValueError, "alias a on lines 3 and 6"):
            trace(source.replace("b:SiLU", "a:SiLU"), inputs)

    def test_port_order_enum_and_seeds(self):
        source = """flow Net<mode:{column,replicate}=replicate> [x] -> [z,a] {
            [x] -> Linear<out:8,tp:$mode,bias:true> -> [z]
            [z] -> repeat 12 SiLU -> [a]
        }"""
        inputs = {"x": {"shape": [2, 8]}}
        graph = trace(source, inputs, arguments=json.loads('{"mode":"column"}'))
        single, expected = native.distribute_batch(graph, [Mesh(), Mesh(tp=2)])
        self.assertIs(single.model, expected.model)
        self.assertEqual(graph.node(0).backward[0].name, "Wgrad")
        self.assertEqual(single.phase(0).id, "n0/Forward")
        self.assertEqual(expected["values"]["p0"]["local"], (8, 4))
        saved = json.loads(json.dumps(graph.portable(), sort_keys=True))
        for field in ("logic", "autograd"):
            self.assertEqual(distribute(saved, Mesh(tp=2)), expected)
            del saved[field]
        self.assertEqual(distribute(saved, Mesh(tp=2)), expected)
        self.assertEqual(trace(source, inputs, goals=GradientTargets(targets=[])).seeds, [])
        with self.assertRaises(ValueError):
            trace(source, inputs, arguments={"mode": "unknown"})

    def test_etp_topology(self):
        for tp in (1, 3):
            with self.assertRaisesRegex(ValueError, "ETP"):
                Mesh(tp=tp, etp=2)
        mesh = Mesh(tp=4, dp=2, etp=2)
        self.assertEqual(mesh.groups()["world_size"], 8)
        self.assertEqual([mesh.etp_members(i) for i in (0, 3, 5)], [[0, 1], [2, 3], [4, 5]])
        self.assertEqual(mesh.expert_replicas(5), [5, 7])

    def test_sequence_shards_are_gathered_before_expert_gemm(self):
        model = Path(__file__).resolve().parents[1] / "models" / "qwen"
        cfg = read(model.with_suffix(".json"))
        graph = trace(
            model.with_suffix(".flow").read_text(),
            cfg["inputs"],
            symbols=cfg["symbols"],
            goals=GradientTargets.from_training(cfg["training"]),
        )
        mesh = Mesh(tp=4, sp=True, ep=2, etp=2, dp=2, zero=3)
        ir = distribute(graph, mesh).portable()
        nodes, phases, values = ir["nodes"], ir["phases"], ir["values"]
        dispatch = next(k for k, n in nodes.items() if n["op"] == "Dispatch")
        expert = next(k for k, n in nodes.items() if n["op"] == "GroupedLinear")
        weight = nodes[expert]["ports"]["W"]
        gather = phases[dispatch + "/Forward"]
        self.assertEqual(gather["communication"]["kind"], "AllGather")
        self.assertEqual(gather["send_bytes"], gather["read_bytes"])
        self.assertEqual(gather["write_bytes"], 2 * gather["read_bytes"])
        x = values[nodes[expert]["ports"]["X"]]
        self.assertEqual(x["local"][1] * (mesh.tp // mesh.etp), x["shape"][1])
        batch, tokens, width = x["local"]
        work = 2 * batch * tokens * width * values[weight]["local"][-1]
        self.assertEqual(sum(phases[expert + "/Forward"]["compute"].values()), work)
        owner = values[weight]["parameter"]
        self.assertEqual(
            phases[owner + "/Sync.expert_replica"]["send_bytes"], 4 * math.prod(values[weight]["local"])
        )

    def test_models(self):
        models = Path(__file__).resolve().parents[1] / "models"
        for name in ("deepseek", "qwen", "sensenova"):
            config = read(models / (name + ".json"))
            source = (models / (name + ".flow")).read_text()
            opts = {
                "symbols": config.get("symbols"),
                "arguments": config.get("arguments"),
                "goals": GradientTargets.from_training(config["training"]),
            }
            graph = trace(source, config["inputs"], **opts)
            direct = trace(source, config["inputs"], **opts, cache=False)
            self.assertEqual(graph._dump(), direct._dump())
            mesh = Mesh(tp=2, sp=True)
            with ThreadPoolExecutor(2) as pool:
                other = pool.submit(distribute, direct, mesh, cache=False)
                ir = distribute(graph, mesh)
            self.assertEqual(ir._dump(), other.result()._dump())
            self.assertGreater(ir.stats["partition"]["hits"], 0)
            self.assertEqual(sum(c["callbacks"] for c in ir.stats.values()), 0)
            self.assertEqual(ir.stats["infer"]["calls"] + ir.stats["backward"]["calls"], 0)
            if name == "sensenova":
                phases = ir["phases"]
                for node in ("n31", "n2425"):
                    self.assertEqual(phases[node + "/Forward"]["communication"]["kind"], "AllGather")
                self.assertEqual(phases["n31/Backward"]["communication"]["kind"], "ReduceScatter")
                self.assertEqual(phases["n2425/Backward"]["local_transform"], "Slice")
                self.assertEqual(phases["n2425/Backward"]["send_bytes"], 0)
