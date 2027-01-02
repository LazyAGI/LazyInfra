import gc
import json
import unittest
from unittest.mock import patch

from costmodel import native
from costmodel.compiler import distribute, distribute_batch
from costmodel.ir import GradientTargets, Mesh, differentiate, trace


class LinearTest(unittest.TestCase):
    def setUp(self):
        self.source = "flow Layer [x] -> [y] { [x] -> g -> Linear<out:16,tp:column> -> [y] }"
        self.inputs = {"x": {"shape": [1, 4, 8], "sequence_parallel": True}}
        self.graph = trace(self.source, self.inputs, goals=GradientTargets(inputs=("x",)))

    def test_gradient_dependencies(self):
        phases = self.graph.backward["n1"]["phases"]
        self.assertEqual(phases["Dgrad"]["forward_reads"], ("p0",))
        self.assertEqual(phases["Wgrad"]["forward_reads"], ("v1",))
        frozen = GradientTargets(inputs=("x",), freeze=("p0",))
        graph = trace(self.source, self.inputs, goals=frozen)
        self.assertEqual(set(graph.backward["n1"]["phases"]), {"Dgrad"})
        self.assertEqual(distribute(graph, Mesh())["summary"]["saved_candidate_bytes"], 0)

    def test_gradient_selection_is_independent_of_weight_dtype(self):
        source = "flow Net [x] -> [y] { [x] -> Linear<out:8,weight_dtype:int8> -> [y] }"
        spec = {"shape": [1, 4, 8]}
        graph = trace(source, {"x": spec})
        self.assertEqual(set(graph.backward["n0"]["phases"]), {"Wgrad"})
        record = graph.portable()
        record["logic"]["declarations"][0]["forward"]["reads"].reverse()
        self.assertEqual(distribute(native.load(record), Mesh()), distribute(graph, Mesh()))
        spec["requires_grad"] = True
        graph = trace(source, {"x": spec}, goals=GradientTargets(freeze=["p0"]))
        self.assertEqual(set(graph.backward["n0"]["phases"]), {"Dgrad"})

    def test_empty_gather_and_single_stream(self):
        for op in ("HCMean", "ExpandHC"):
            source = self.source.replace("16,tp:column>", "8,tp:column> -> " + op + "<streams:1>")
            graph = trace(source, self.inputs)
            self.assertEqual(distribute(graph, Mesh(tp=2)).values["v3"].local, (1, 4, 4))
        graph = trace(self.source, {"x": {"shape": [1, 0, 8], "sequence_parallel": True}})
        comm = distribute(graph, Mesh(tp=2, sp=True))["phases"]["n0/Forward"]["communication"]
        self.assertEqual((comm["active"], comm["count"], comm["barrier"]), (True, 1, False))

    def test_reuse_logical_graph(self):
        with self.assertRaises(TypeError):
            self.graph.forward["nodes"]["n1"]["op"] = "Add"
        with self.assertRaisesRegex(ValueError, "gradient targets changed"):
            distribute(self.graph, Mesh(), {"freeze": ["p0"]})
        model = json.loads(json.dumps(self.graph.portable()))
        self.assertEqual(distribute(model, Mesh()), distribute(self.graph, Mesh()))

    def test_local_work_and_communication(self):
        single = distribute(self.graph, Mesh())
        split = distribute(self.graph, Mesh(tp=2, sp=True))
        self.assertEqual(split["nodes"]["n1"]["op"], "Linear")
        self.assertEqual(split["values"]["p0"]["local"], (8, 8))
        for name in ("Forward", "Dgrad", "Wgrad"):
            work = split["phases"]["n1/" + name]["compute"]
            self.assertEqual(sum(work.values()), 2 * 4 * 8 * 8)
        self.assertEqual(split["phases"]["n1/Wgrad"]["write_bytes"], 8 * 8 * 4)
        for phase, kind in (("n0/Forward", "AllGather"), ("n0/Backward", "ReduceScatter")):
            idle = single["phases"][phase]["communication"]
            self.assertEqual((idle["kind"], idle["send_bytes"], idle["barrier"]), ("NoOp", 0, False))
            active = split["phases"][phase]["communication"]
            self.assertEqual((active["kind"], active["send_bytes"]), (kind, 32))

    def test_views_and_snapshots(self):
        fail = AssertionError("unexpected text round trip")
        with patch("json.dumps", side_effect=fail), patch("json.loads", side_effect=fail):
            g = self.graph
            self.assertIs(g.nodes[1], g.node(1))
            self.assertIs(g.values["v1"].spec, g.spec("v1"))
            self.assertEqual(g.parameters["p0"].slot, "W")
            changed = differentiate(g, GradientTargets(inputs=["x"], freeze=["p0"]))
            self.assertEqual(changed.stats["infer"]["calls"], 0)
            self.assertEqual(list(changed.backward["n1"]["phases"]), ["Dgrad"])
            self.assertEqual(len(g.nodes[1].backward), 2)
            ir = distribute(g, Mesh(tp=2, sp=True))
            self.assertIs(ir.phases[1], ir.phase(1))
            self.assertEqual(ir.values["p0"].local, (8, 8))
            self.assertEqual(ir.storage["s1"].owner, 1)
            with self.assertRaises(KeyError):
                ir.phases["bad"]
            with self.assertRaises(IndexError):
                ir.nodes[-3]
            saved = ir.portable()
            for key in saved.keys() - {"values"}:
                self.assertEqual(ir[key], saved[key])
            ir.summary["compute"].clear()
            ir["phases"]["n1/Forward"]["reads"].clear()
            self.assertEqual(ir.portable(), saved)
        phases, access = ir.phases, ir.phases["n1/Forward"].reads[0]
        del ir
        gc.collect()
        self.assertEqual(phases[::-1][0].id, "n0/Backward")
        self.assertEqual((access.port, access.ref), ("X", 1))

    def test_cache_independence_and_gradient_layout(self):
        source = """flow Layer [x] -> [y,z] {
            [x] -> g -> Linear<out:16,tp:column> -> [y]
            [x] -> g -> Linear<out:16,tp:replicate> -> [z]
        }"""
        g = trace(source, self.inputs, goals=GradientTargets(inputs=["x"]), cache=False)
        mesh = Mesh(tp=2, sp=True)
        direct = distribute(g, mesh, cache=False)
        for graph in (g, native.load(g.portable(), cache=False)):
            single, split = distribute_batch(graph, [Mesh(), mesh])
            self.assertNotEqual(single, split)
            self.assertEqual(split._dump(), direct._dump())
            self.assertEqual(split.stats["partition"]["hits"], 1)
            self.assertEqual(split.stats["workload"]["hits"], 2)
            self.assertEqual(split.phases["n0/Backward"].communication.kind, "ReduceScatter")
            self.assertEqual(split.phases["n2/Backward"].communication.kind, "Slice")

    def test_loaded_declarations_affect_cache_identity(self):
        source = """flow Layer [x] -> [a,b] {
            [x] -> Linear<out:8> -> [a]
            [x] -> Linear<out:8> -> [b]
        }"""
        saved = trace(source, self.inputs, goals=GradientTargets(inputs=["x"])).portable()
        saved["autograd"]["nodes"]["n1"]["phases"]["Dgrad"]["reads"].reverse()
        graph = native.load(saved, cache=False)
        ir = distribute(graph, Mesh())
        self.assertEqual(ir.stats["partition"]["calls"], 2)
        self.assertEqual(ir.phases["n1/Dgrad"].reads[0].port, "W")
        self.assertEqual(ir._dump(), distribute(graph, Mesh(), cache=False)._dump())

    def test_restored_declarations_are_checked_before_reuse(self):
        for value in (0.5, False, -1):
            saved = self.graph.portable()
            saved["logic"]["topology"][0][1] = value
            with self.subTest(index=value), self.assertRaisesRegex(ValueError, "invalid declaration"):
                native.load(saved)
        saved = self.graph.portable()
        saved["autograd"]["nodes"]["n1"]["phases"]["Dgrad"]["reads"].remove("dY")
        with self.assertRaises(ValueError):
            native.load(saved)

    def test_partition_batch_reports_first_faulty_mesh(self):
        with self.assertRaisesRegex(ValueError, r"mesh\[1\]"):
            distribute_batch(self.graph, [Mesh(), Mesh(tp=3), Mesh(tp=5)])

    def test_index_scores_uses_complete_keys_and_fp32_adjoint(self):
        flow = "flow Net [x,k] -> [y] { [x,k] -> IndexScores<head:4> -> [y] }"
        inputs = {"x": {"shape": [2, 4, 8], "dtype": "fp8"}, "k": {"shape": [2, 4, 4], "dtype": "fp8"}}
        goals = GradientTargets(inputs=["x", "k"])
        ir = distribute(trace(flow, inputs, goals=goals), Mesh())
        compute = ir["phases"]["n0/Backward"]["compute"]
        self.assertEqual(compute["TensorCore.fp32xfp8.fp32"], 2 * 2 * 4 * 4 * 2 * 4 * 2)
        inputs["k"]["sequence_parallel"] = True
        with self.assertRaisesRegex(ValueError, "complete keys"):
            distribute(trace(flow, inputs, goals=goals), Mesh(tp=2, sp=True))

    def test_invalid_partition(self):
        with self.assertRaisesRegex(ValueError, "cannot evenly partition"):
            distribute(self.graph, Mesh(tp=3))


class SharedWeightTest(unittest.TestCase):
    def test_recompute_and_sync(self):
        for group, mesh in (("fsdp", Mesh(fsdp=4)), ("gtp_remat", Mesh(gtp=4))):
            with self.subTest(group=group):
                source = (
                    f"comm weight:AllGather on {group}\ncomm grad:ReduceScatter on {group}\n"
                    "flow Net [x] -> [y] { [x] -> Linear<out:8,share:t> -> Linear<out:8,share:t> -> [y] }"
                )
                graph = trace(source, {"x": {"shape": [4, 2, 8]}})
                ir = distribute(graph, mesh, {"recompute": ["*"]})
                phases = ir["phases"]
                self.assertEqual(len(ir["parameters"]["p0"]["restorations"]), 2)
                self.assertIn("re.v1", phases["n1/Wgrad"]["dependencies"])
                merge = phases["p0/GradSum"]
                self.assertEqual(len(merge["dependencies"]), 2)
                sync = phases["p0/Sync." + group]
                self.assertEqual(sync["dependencies"], [merge["writes"][0]["ref"]])
                self.assertEqual(sync["communication"]["kind"], "ReduceScatter")
