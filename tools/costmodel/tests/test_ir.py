import json
import unittest

from costmodel.compiler import distribute
from costmodel.ir import GradientTargets, Mesh, trace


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
