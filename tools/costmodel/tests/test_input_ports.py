"""Use the same sequence capacity for expanded and prebuilt graphs."""

import gc
import unittest

from costmodel import native as n
from costmodel.dsl import expand
from tests.test_architecture import assemble


class InputPorts(unittest.TestCase):
    def test_feature_width_is_not_a_sequence(self):
        if "PortProjection" not in n.operators():
            n.register_op("PortProjection", n.Op("Linear"))
        cases = [
            ("x", "PatchConv<out:4>", "y"),
            ("x", "MergeConv<out:4>", "y"),
            ("x", "PortProjection<out:4>", "y"),
            ("x", "GroupLinear<groups:2,rank:4>", "y"),
            ("x", "ExpandHC<streams:2>", "y"),
            ("x", "HCMean<streams:2>", "y"),
            ("x,x", "SignedRootGate<streams:2,norm:true>", "y"),
            ("x", "Sample", "y"),
            ("x", "Router<experts:4,top:2>", "w,i"),
            ("x,x", "GatedNorm<group:8>", "y"),
            ("x", "CopyTP -> LMHead<out:8>", "y"),
            ("x", "Cast<to:fp32> -> Linear<out:4>", "y"),
            ("x", "Softmax -> Linear<out:4>", "y"),
            ("x,x", "Mul -> Linear<out:4>", "y"),
            ("x", "Split<left:4> -> [a,b] [b] -> Linear<out:4>", "y"),
        ]
        config = {"inputs": {"x": {"shape": ["B", 8]}}, "symbols": {"B": 2}}
        short = {**config, "microbatches": [{"sequence_lengths": [1, 1]}]}
        long = {**config, "microbatches": [{"sequence_lengths": [8, 8]}]}
        for args, op, outputs in cases:
            with self.subTest(op=op):
                program = expand(
                    f"flow Net [x] -> [{outputs}] {{ [{args}] -> {op} -> [{outputs}] }}",
                    {},
                )
                model = n._build_many_real(assemble(program, short)).models[0]
                for source in (program, model):
                    with self.assertRaisesRegex(ValueError, "ambiguous"):
                        assemble(source, config)
                    with self.assertRaisesRegex(ValueError, "sequence lengths"):
                        assemble(source, long)
                    self.assertEqual(assemble(source, short).workload.tokens_per_step, 2)

    def test_token_ids_remain_data_before_embedding(self):
        program = expand(
            "flow Net [x] -> [y] { [x] -> Embedding<vocab:64,dim:4> -> Linear<out:4> -> [y] }",
            {},
        )
        config = {
            "inputs": {"x": {"shape": ["B", "S"], "dtype": "i32"}},
            "symbols": {"B": 2, "S": 8},
        }
        self.assertEqual(assemble(program, config).workload.tokens_per_step, 16)

    def test_pure_mask_keeps_its_role_across_aliases_and_exports(self):
        for axis in (5, "S"):
            for alias in ("", "[m] -> NoOp -> NoOp -> [a]"):
                with self.subTest(axis=axis, alias=alias):
                    mask = "a" if alias else "m"
                    source = f"{{ {alias} [x,{mask}] -> ApplyMask -> [y] }}"
                    program = expand("flow Net [x,m] -> [y] " + source, {})
                    inputs = {
                        "x": {"shape": [3, 5], "dtype": "fp32"},
                        "m": {"shape": [3, axis], "dtype": "bool"},
                    }
                    config = {"inputs": inputs, "symbols": {"S": 5}}
                    request = assemble(program, config)
                    self.assertEqual(request.workload.tokens_per_step, 3)
                    model = n._build_many_real(request).models[0]
                    self.assertEqual(tuple(model.spec("@m").shape), (3, 5))
                    long = {**config, "microbatches": [{"sequence_lengths": [5, 5, 5]}]}
                    for item in (program, model):
                        with self.assertRaisesRegex(ValueError, "sequence lengths"):
                            assemble(item, long)
                    mixed = expand(f"flow Net [x,m] -> [y,{mask}] " + source, {})
                    self.assertEqual(assemble(mixed, long).workload.tokens_per_step, 15)

    def test_no_grad_mask_keeps_the_data_port(self):
        program = expand(
            "flow Net [x,m] -> [a,b] { [x,m] -> EngramHash<order:2,heads:2> -> [a,b] }",
            {},
        )
        inputs = {"x": {"shape": [3, 5], "dtype": "fp32"}, "m": {"shape": [3, "S"], "dtype": "bool"}}
        config = {"inputs": inputs, "symbols": {"S": 5}}
        model = n._build_many_real(assemble(program, config)).models[0]
        for item in (program, model):
            self.assertEqual(assemble(item, config).workload.tokens_per_step, 3)

    def test_attention_alias_does_not_override_query_lengths(self):
        source = """flow Net [q,k,v,m] -> [y] {
            [m] -> NoOp -> [a]
            [q,k,v,a] -> FlashAttention<head:4> -> [y]
        }"""
        for axis in (5, "S"):
            inputs = {
                "q": {"shape": [1, 3, 4, 4]},
                "k": {"shape": [1, 5, 2, 4]},
                "v": {"shape": [1, 5, 2, 4]},
                "m": {"shape": [3, axis], "dtype": "bool"},
            }
            cfg = {"inputs": inputs, "symbols": {"S": 5}}
            short = {**cfg, "microbatches": [{"sequence_lengths": [3]}]}
            long = {**cfg, "microbatches": [{"sequence_lengths": [5, 5, 5]}]}
            program = expand(source, {})
            model = n._build_many_real(assemble(program, short)).models[0]
            for item in (program, model):
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    assemble(item, cfg)
                with self.assertRaisesRegex(ValueError, "sequence lengths"):
                    assemble(item, long)

    def test_unpack_prefix_is_only_shape_metadata(self):
        program = expand("flow Net [x,p] -> [a,b] { [x,p] -> Unpack -> [a,b] }", {})
        inputs = {"x": {"shape": [1, 6, 8]}, "p": {"shape": [1, "S", 8]}}
        request = assemble(program, {"inputs": inputs, "symbols": {"S": 2}})
        self.assertEqual(request.workload.tokens_per_step, 6)
        self.assertEqual(tuple(n._build_many_real(request).models[0].spec("@p").shape), (1, 2, 8))

    def test_resolver_refunds_the_path_buffer(self):
        for length in (45, 46, 47, 48):
            alias = "A" * (length - len("Net/"))
            program = expand(f"flow Net [x] -> [y] {{ [x] -> {alias}:SiLU -> [y] }}", {})
            self.assertEqual(len(program["operators"][0]["path"]), length)
            samples = []
            for _ in range(4):
                n._request_boundary(lambda p=program: n._input_resolver(p, []))
                gc.collect()
                samples.append(n._host_usage()[1:3])
            for live, pending in samples[1:]:
                self.assertLessEqual(live, samples[0][0])
                self.assertEqual(pending, 0)
