import unittest

from costmodel.compiler import distribute
from costmodel.ir import GradientTargets, Mesh, trace


class OperatorTest(unittest.TestCase):
    def test_matmul_softmax(self):
        source = "flow Scores [x,w] -> [y] { [x,w] -> MatMul -> Softmax -> [y] }"
        inputs = {"x": {"shape": [2, 3, 4]}, "w": {"shape": [4, 6]}}
        graph = trace(source, inputs, goals=GradientTargets(inputs=("x", "w")))
        phases = distribute(graph, Mesh())["phases"]
        for name in ("Forward", "GradX", "GradZ"):
            self.assertEqual(
                phases["n0/" + name]["compute"], {"TensorCore.bf16xbf16.fp32": 2 * 6 * 4 * 6}
            )
        self.assertEqual(
            phases["n1/Forward"]["compute"],
            {"CUDA.fp32": 102, "Special.Exp.fp32": 36, "Special.Compare.fp32": 30},
        )
        self.assertEqual(phases["n1/Backward"]["compute"], {"CUDA.fp32": 138})

    def test_context_parallel_flash_attention(self):
        source = """
        flow Context [x] -> [y] {
            [x] -> ContextShard -> Ulysses<to:head> -> [q]
            mask = none
            [q,q,q,mask] -> FlashAttention<head:4,causal:false> -> Ulysses<to:sequence> -> ContextGather -> [y]
        }
        """
        inputs = {"x": {"shape": [2, 8, 4, 4]}}
        graph = trace(source, inputs, goals=GradientTargets(inputs=("x",)))
        ir = distribute(graph, Mesh(cp=2))
        phases = ir["phases"]
        self.assertEqual(phases["n0/Forward"]["local_transform"], "Slice")
        self.assertEqual(phases["n4/Backward"]["local_transform"], "Slice")
        for key in ("n0/Backward", "n4/Forward"):
            comm = phases[key]["communication"]
            self.assertEqual((comm["kind"], comm["send_bytes"]), ("AllGather", 256))
        for node in ("n1", "n3"):
            for direction in ("Forward", "Backward"):
                comm = phases[f"{node}/{direction}"]["communication"]
                self.assertEqual((comm["kind"], comm["send_bytes"]), ("AllToAll", 128))
        ports = ir["nodes"]["n2"]["ports"]
        self.assertEqual(tuple(ir["values"][ports["Q"]]["local"]), (2, 8, 2, 4))
        self.assertEqual(tuple(ir["values"][ports["LSE"]]["local"]), (2, 8, 2))
        self.assertEqual([r["port"] for r in phases["n2/Forward"]["reads"]], ["Q", "K", "V"])
        self.assertEqual(phases["n2/Backward"]["workspace"], 4 * 2 * 8 * 2 * 4)
        self.assertEqual(len(phases[ports["Q"] + "/GradSum"]["reads"]), 3)
        inference = distribute(trace(source, inputs), Mesh(cp=2))
        self.assertNotIn("LSE", inference["nodes"]["n2"]["ports"])

    def test_pipeline_transfer(self):
        source = "flow Transfer [x] -> [y] { [x] -> NoOp -> SendRecv<stage:1> -> [y] }"
        graph = trace(source, {"x": {"shape": [2, 4, 8]}}, goals=GradientTargets(inputs=("x",)))
        phases = distribute(graph, Mesh(pp=2))["phases"]
        self.assertEqual(phases["n0/Forward"]["aliases"], {"v1": "@x"})
        for direction, stages in (("Forward", (0, 1)), ("Backward", (1, 0))):
            comm = phases["n1/" + direction]["communication"]
            self.assertEqual((comm["kind"], comm["send_bytes"]), ("SendRecv", 128))
            self.assertEqual((comm["from_stage"], comm["to_stage"]), stages)

    def test_reduce_scatter(self):
        source = (
            "flow Embed [x] -> [y] { [x] -> Embedding<vocab:64,dim:8,tp:vocab> -> ReduceScatter -> [y] }"
        )
        graph = trace(source, {"x": {"shape": [1, 4, 1], "dtype": "i32"}})
        ir = distribute(graph, Mesh(tp=2))
        self.assertEqual(tuple(ir["values"]["v2"]["local"]), (1, 2, 8))
        for direction, kind in (("Forward", "ReduceScatter"), ("Backward", "AllGather")):
            comm = ir["phases"]["n1/" + direction]["communication"]
            self.assertEqual((comm["kind"], comm["send_bytes"]), (kind, 32))
