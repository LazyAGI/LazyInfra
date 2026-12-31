import unittest

from costmodel.compiler import partition
from costmodel.ir import GradientTargets, Mesh, trace
from costmodel.ops import schema


class OperatorInterface(unittest.TestCase):
    def test_linear_required_attributes_types_and_defaults(self):
        linear = schema("Linear")
        for options in (
            {},
            {"out": 0},
            {"out": True},
            {"out": 3.5},
            {"out": 5, "tp": "diagonal"},
            {"out": 5, "unknown": 1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                linear.bind(options)
        bound = linear.bind({"out": 5})
        self.assertIs(bound["bias"], False)
        self.assertEqual((bound["tp"], bound["weight_dtype"]), ("replicate", "bf16"))

    def test_attention_rejects_incompatible_heads_and_masks(self):
        flow = (
            "flow Net [q,k,v,m] -> [y] { [q,k,v,m] -> FlashAttention<head:4> -> [y] }"
        )
        for kv_heads, mask_width in ((3, 5), (2, 4)):
            with self.subTest(kv_heads=kv_heads, mask_width=mask_width):
                kv = {"shape": [1, 5, kv_heads, 4]}
                inputs = {
                    "q": {"shape": [1, 3, 4, 4]},
                    "k": kv,
                    "v": kv,
                    "m": {"shape": [3, mask_width], "dtype": "bool"},
                }
                with self.assertRaisesRegex(ValueError, "FlashAttention"):
                    trace(flow, inputs)


class LinearBehavior(unittest.TestCase):
    @staticmethod
    def linear(dtype, weight_dtype, bias=False):
        options = f"out:5,weight_dtype:{weight_dtype},bias:{str(bias).lower()}"
        flow = f"flow Net [x] -> [y] {{ [x] -> Linear<{options}> -> [y] }}"
        model = trace(
            flow,
            {"x": {"shape": [2, 3], "dtype": dtype}},
            goals=GradientTargets(inputs=["x"]),
        )
        return partition(model, Mesh())

    def test_fp32_forward_and_two_adjoints_have_different_accesses(self):
        ir = self.linear("fp32", "fp32")
        # X[2,3], W[3,5], Y[2,5] occupy 24, 60 and 40 bytes respectively.
        for name, reads, writes in (
            ("Forward", {"X": 24, "W": 60}, {"Y": 40}),
            ("Dgrad", {"dY": 40, "W": 60}, {"dX": 24}),
            ("Wgrad", {"X": 24, "dY": 40}, {"dW": 60}),
        ):
            with self.subTest(phase=name):
                phase = ir.phases["n0/" + name]
                self.assertEqual(phase.compute, {"TensorCore.fp32xfp32.fp32": 60})
                self.assertEqual({r.port: r.bytes for r in phase.reads}, reads)
                self.assertEqual({w.port: w.bytes for w in phase.writes}, writes)
                self.assertEqual(phase.read_bytes + phase.write_bytes, 124)

    def test_bias_add_and_reduction(self):
        ir = self.linear("fp32", "fp32", bias=True)
        self.assertEqual(ir.phases["n0/Forward"].compute["CUDA.fp32"], 2 * 5)
        grad = ir.phases["n0/Bgrad"]
        self.assertEqual(grad.compute, {"CUDA.fp32": (2 - 1) * 5})
        self.assertEqual((grad.read_bytes, grad.write_bytes), (40, 20))

    def test_packed_odd_weight_count_preserves_full_gradient(self):
        for dtype, size in (("fp4", 8), ("fp8", 15), ("bf16", 30)):
            with self.subTest(dtype=dtype):
                ir = self.linear("bf16", dtype)
                self.assertEqual(ir.summary["resident_weight_bytes"], size)
                for name, activation_bytes in (("Forward", 12), ("Dgrad", 20)):
                    phase = ir.phases["n0/" + name]
                    self.assertEqual(phase.read_bytes, activation_bytes + size)
                    self.assertEqual(
                        phase.compute, {f"TensorCore.bf16x{dtype}.fp32": 60}
                    )
                self.assertEqual(ir.phases["n0/Wgrad"].write_bytes, 15 * 4)
                self.assertEqual(
                    ir.phases["n0/Wgrad"].compute, {"TensorCore.bf16xbf16.fp32": 60}
                )


class AttentionBehavior(unittest.TestCase):
    def test_grouped_query_pairs_include_prefix_and_window(self):
        # Each row lists the number of keys visible to each query, aligned at the right.
        for q_len, k_len, window, visible in (
            (4, 4, 0, [1, 2, 3, 4]),
            (4, 4, 2, [1, 2, 2, 2]),
            (3, 5, 4, [3, 4, 4]),
            (5, 3, 0, [0, 0, 1, 2, 3]),
        ):
            with self.subTest(q=q_len, k=k_len, window=window):
                flow = f"""flow Net [q,k,v] -> [y] {{
                    m = none
                    [q,k,v,m] -> FlashAttention<head:4,causal:true,window:{window}> -> [y]
                }}"""
                kv = {"shape": [1, k_len, 2, 4]}
                inputs = {"q": {"shape": [1, q_len, 4, 4]}, "k": kv, "v": kv}
                model = trace(
                    flow, inputs, goals=GradientTargets(inputs=["q", "k", "v"])
                )
                ir = partition(model, Mesh())
                pairs = 4 * sum(visible)
                # Two forward products. Backward replays QK before four gradient products.
                for name, products in (("Forward", 2), ("Backward", 5)):
                    work = ir.phases["n0/" + name].compute
                    self.assertEqual(work["Special.Exp.fp32"], pairs)
                    self.assertEqual(
                        work["TensorCore.bf16xbf16.fp32"], products * 2 * pairs * 4
                    )
                self.assertEqual(ir.phases["n0/Backward"].workspace, q_len * 4 * 4 * 4)


class NormalizationBehavior(unittest.TestCase):
    def test_only_training_materializes_group_statistics(self):
        flow = "flow Net [x] -> [y] { [x] -> RMSNorm<group:4> -> [y] }"
        model = trace(
            flow, {"x": {"shape": [2, 3, 8]}}, goals=GradientTargets(inputs=["x"])
        )
        ir = partition(model, Mesh())
        stat = ir.nodes[0].ports["rstd"]
        self.assertEqual(tuple(ir.values[stat].local), (2, 3, 2))
        self.assertEqual(ir.values[stat].bytes, 12 * 4)
        self.assertIn(stat, ir.phases["n0/Backward"].dependencies)
        self.assertEqual(ir.phases["n0/Forward"].compute["Special.Rsqrt.fp32"], 12)
        forward = partition(model.with_goals(GradientTargets(targets=[])), Mesh())
        self.assertNotIn("rstd", forward.nodes[0].ports)
        self.assertEqual(forward.phases["n0/Forward"].write_bytes, 2 * 3 * 8 * 2)
