"""Synthetic checks on local shapes, physical services and conversion lifetimes."""

import json
from pathlib import Path
import unittest

from costmodel.absolute import predict
from costmodel.model.precision import PrecisionCompiler, layout


def tensor(shape=(3, 5), identity="x", dtype="bf16", **kwargs):
    return dict(id=identity, shape=shape, dtype=dtype, **kwargs)


def kinds(result):
    return [op["conversion"] for op in result["audit"]["conversions"]]


class PrecisionTests(unittest.TestCase):
    def test_disabled_layout_flags_preserve_source_scale_groups(self):
        spec = dict(materialize_qdq=False, transpose_copy=False)
        inputs = dict(x=tensor(dtype="fp8", encoding=dict(group=4)))
        result = PrecisionCompiler().compile("linear", "forward", inputs, (3, 2), 60,
                                              defaults=dict(inputs=dict(x=spec)))
        self.assertEqual(kinds(result), ["Dequantize"])

    def test_materialized_qdq_and_layout_copy(self):
        spec = dict(format="e2m1", group=4, materialize_qdq=True, transpose_copy=True)
        rule = dict(inputs={"w": spec}, compute="bf16", cache_weights=True)
        compiler = PrecisionCompiler()
        inputs = dict(w=tensor((2, 3, 5), identity="w", weight=True))
        result = compiler.compile("linear", "dx", inputs, (2, 5), 60, defaults=rule)
        self.assertEqual(kinds(result), ["QDQ", "TransposeCopy"])
        self.assertEqual(result["audit"]["conversion_bytes"], 8*30)
        self.assertEqual(result["audit"]["conversion_instructions"], 7*30)
        self.assertEqual(result["workspace_bytes"], 2*30)
        self.assertEqual(result["weight_cache_bytes"], 2*30)
        reused = compiler.compile("linear", "dx", inputs, (2, 5), 60, defaults=rule)
        self.assertEqual(kinds(reused), [])
        spec["transpose_copy"] = False
        direct = compiler.compile("linear", "dx", inputs, (2, 5), 60, defaults=rule)
        self.assertEqual(kinds(direct), ["QDQ"])
        for bad in (dict(fuse=True), dict(format="bf16"), dict(transpose_copy=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compiler.compile("linear", "dx", inputs, (2, 5), 60, defaults=rule,
                                 override=dict(inputs=dict(w=bad)))

    def test_quantized_output_workspace_overlaps_live_casts(self):
        inputs = dict(x=tensor((2, 3)), w=tensor((3, 5), identity="w"))
        result = PrecisionCompiler().compile("linear", "forward", inputs, (2, 5), 60,
                                             defaults=dict(compute="fp32", output="fp8"))
        self.assertEqual(result["workspace_bytes"], 4 * (6 + 15 + 10))
        self.assertEqual(result["intermediates"], [("workspace", n) for n in (24, 60, 40)])

    def test_selector_precedence_and_direction(self):
        policy = {"default": {"forward": {"compute": "bf16"}},
                  "operators": {"a.b": {"forward": {"compute": "fp8"},
                                        "dx": {"compute": "fp32"}},
                                "a.*": {"forward": {"compute": "fp16"},
                                        "recompute": {"fuse": True}}}}
        c = PrecisionCompiler(policy)
        self.assertEqual(c.resolve("a.b", "forward")["compute"], "fp8")
        self.assertEqual(c.resolve("a.b", "dx")["compute"], "fp32")
        self.assertTrue(c.resolve("a.b", "recompute")["fuse"])
        self.assertEqual(c.resolve("a.c", "forward")["compute"], "fp16")
        self.assertEqual(c.resolve("a.b", "forward", override={"compute": "bf16"})["compute"], "bf16")
        self.assertNotIn("compute", c.resolve("a.b", "dw"))
        for bad in (dict(compute="int7"), dict(accumulate="fp8"),
                    dict(inputs={"x": {"group": 0}}), dict(stage_ms=1)):
            with self.assertRaises(ValueError):
                PrecisionCompiler({"default": {"forward": bad}})

    def test_two_dimensional_scales_and_matrix_boundaries(self):
        spec = dict(group=32, group_rows=32, scale_dtype="ue8m0", alignment=16, pad=True)
        row = layout((2, 33, 35), "fp8", spec)
        self.assertEqual(row["groups"], 8)
        self.assertEqual(row["padded_elements"], 8192)
        self.assertEqual(row["bytes"], 8208)
        self.assertEqual(row["padding_bytes"] + row["scale_bytes"] + 2*33*35, 8208)
        # FP4 rows start on separate bytes, even when each has an odd width.
        self.assertEqual(layout((3, 5), "fp4", {"scale_bytes": 1})["bytes"], 12)
        self.assertEqual(layout((0, 32), "fp8")["bytes"], 0)

    def test_native_qdq_and_fused(self):
        c = PrecisionCompiler()
        rule = dict(inputs={"x": dict(format="e2m1", group=4, scale_dtype="ue8m0")},
                    compute="bf16")
        qdq = c.compile("matmul", "forward", {"x": tensor()}, (3, 2), 60, defaults=rule)
        self.assertEqual(kinds(qdq), ["Quantize", "Pack", "Unpack", "Dequantize"])
        self.assertEqual(qdq["ops"][0]["bytes"], 30 + 15 + 6)
        self.assertEqual(qdq["ops"][-1]["bytes"], 30 + 12)
        self.assertGreater(qdq["workspace_bytes"], 0)
        fused = c.compile("matmul", "forward", {"x": tensor()}, (3, 2), 60,
                          defaults=rule, override={"fuse": True})
        self.assertEqual(fused["audit"]["conversion_bytes"], 0)
        self.assertEqual(fused["workspace_bytes"], 0)
        self.assertEqual(fused["audit"]["conversion_instructions"], qdq["audit"]["conversion_instructions"])
        native = c.compile("matmul", "forward", {"x": tensor()}, (3, 2), 60, defaults=rule,
                           override={"compute": "fp4"})
        self.assertEqual(kinds(native), ["Quantize", "Pack"])
        self.assertEqual(native["ops"][-1]["bytes"], 9 + 6 + 12)
        self.assertEqual(native["ops"][-1]["dtype"], "fp4")

    def test_output_to_input_same_width_reencoding(self):
        c = PrecisionCompiler()
        codec = dict(format="e4m3", group=4, scale_dtype="ue8m0", pad=True)
        producer = c.compile("producer", "forward", {}, (3, 5), 60, output_id="shared",
                             defaults={"output": codec})
        source = producer["output"]
        self.assertEqual(kinds(producer), ["Quantize", "Pack"])
        self.assertEqual(source["encoding"]["scale_dtype"], "ue8m0")
        for changed in (dict(format="e5m2"), dict(scale_dtype="e4m3"), dict(group=2),
                        dict(group_rows=2), dict(alignment=32), dict(pad=False)):
            result = c.convert("consumer", "forward", source, dict(codec, **changed))
            self.assertIn("Quantize", kinds(result))
            self.assertIn("Dequantize", kinds(result))
        self.assertEqual(c.convert("consumer", "forward", source, codec)["ops"], [])
        self.assertEqual(c.transfer("wire", "forward", source)["wire_bytes"], 30)
        moved = c.transfer("wire", "forward", source,
                           defaults=dict(communication=dict(codec, format="e5m2")))
        self.assertTrue(moved["before"] and moved["after"])
        self.assertEqual(moved["output"]["encoding"], source["encoding"])

    def test_activation_and_weight_cache_scopes(self):
        c = PrecisionCompiler()
        rule = dict(compute="fp8", reuse_inputs=True, cache_weights=True)
        args = {"x": tensor(), "w": tensor(identity="w", weight=True)}

        def run():
            return c.compile("linear", "forward", args, (3, 5), 150, defaults=rule)

        first = run()
        self.assertGreater(first["weight_cache_bytes"], 0)
        self.assertGreater(first["cache_bytes"], 0)
        self.assertEqual(kinds(run()), [])
        c.reset(keep_weights=True)
        self.assertEqual(kinds(run()), ["Quantize"])
        args["w"]["version"] = 2
        self.assertEqual(kinds(run()), ["Quantize"])
        c.transfer("receive", "forward", args["x"])
        self.assertEqual(kinds(run()), ["Quantize"])
        c.reset()
        self.assertEqual(kinds(run()), ["Quantize", "Quantize"])

    def test_tf32_reads_fp32_and_keeps_compute_format(self):
        c = PrecisionCompiler()
        for accumulator in ("fp16", "bf16", "fp32"):
            result = c.compile("matmul", "dx", {"dy": tensor(), "w": tensor(dtype="fp32")},
                               (3, 5), 150, defaults={"compute": "tf32", "accumulate": accumulator})
            self.assertEqual(kinds(result), ["Cast"])
            self.assertEqual(result["audit"]["inputs"]["dy"]["target"], "fp32")
            self.assertEqual(result["ops"][-1]["dtype"], "tf32")
            self.assertEqual(result["ops"][-1]["accumulate"], accumulator)
            self.assertEqual(result["ops"][-1]["bytes"], 15 * (4 + 4 + 2))

    def test_fp32_source_three_tensor_products(self):
        c = PrecisionCompiler()
        source = tensor(dtype="fp32")
        result = c.compile("gram", "optimizer", {"x": source}, (3, 3), 90,
                           defaults={"compute": "bf16x3", "output": "fp32"})
        self.assertEqual(kinds(result), ["SplitBF16"])
        self.assertEqual(result["ops"][-1]["dtype"], "bf16")
        self.assertEqual(result["ops"][-1]["flops"], 270)
        self.assertEqual(result["ops"][-1]["bytes"], 4 * (15 + 9))

    def test_three_component_matrix_product(self):
        compiler = PrecisionCompiler()
        rule = dict(compute="bf16x9", accumulate="fp32")
        inputs = dict(x=tensor((3, 5), dtype="fp32"), w=tensor((5, 2), identity="w"))
        result = compiler.compile("linear", "dw", inputs, (3, 2), 60, defaults=rule)
        self.assertEqual(kinds(result), ["SplitBF16", "Cast", "SplitBF16"])
        x, cast, w, main = result["ops"]
        self.assertEqual(x["instructions"], {"cast": 45, "subtract": 30})
        self.assertEqual((x["bytes"], cast["bytes"], w["bytes"]), (150, 60, 100))
        self.assertEqual(result["workspace_bytes"], 15*6 + 10*(4+6))
        self.assertEqual((main["dtype"], main["flops"], main["bytes"]), ("bf16", 540, 174))
        self.assertEqual((main["components"], main["products"]), (3, 9))
        self.assertEqual(result["output"]["dtype"], "fp32")
        fused = compiler.compile("linear", "dw", inputs, (3, 2), 60, defaults=rule,
                                 override={"fuse": True})
        self.assertEqual(fused["workspace_bytes"], 0)
        self.assertEqual(fused["audit"]["bytes"], 15*4 + 10*2 + 6*4)
        with self.assertRaisesRegex(ValueError, "FP32 accumulation"):
            compiler.compile("linear", "dw", inputs, (3, 2), 60, defaults=rule,
                             override={"accumulate": "fp16"})
        with self.assertRaisesRegex(ValueError, "matrix product"):
            compiler.compile("bias", "forward", dict(x=tensor((10,))), (10,), 10, defaults=rule)

    def test_directional_wire_and_shard_shapes(self):
        c = PrecisionCompiler()
        spec = dict(communication={"format": "fp8", "group": 4, "scale_bytes": 1})
        result = c.transfer("weights", "forward", tensor((6, 5)), defaults=spec, send_shape=(3, 5))
        self.assertEqual(result["wire_bytes"], 42)
        self.assertEqual(result["before"][0]["bytes"], 30 + 21)
        self.assertEqual(result["after"][0]["bytes"], 42 + 60)
        host = c.transfer("host", "backward", tensor(), defaults=spec, receive_shape=())
        self.assertFalse(host["after"])


class PrecisionIntegration(unittest.TestCase):
    def test_unknown_operand_rejected_by_public_predict(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "examples/precision.json").read_text())
        cfg["model"]["precision_policy"]["operators"]["attention.q1"]["dx"]["inputs"] = {"typo": "fp8"}
        with self.assertRaisesRegex(ValueError, "unknown_precision_port"):
            predict(cfg)

    def test_old_gradient_read_starts_on_second_microbatch(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "examples/absolute.json").read_text())
        cfg["training"].update(global_batch_size=48, sequence_length=8192)
        for delayed, name, phase in ((True, "expert.gate", "dw"),
                                     (False, "expert.gradients", "backward")):
            cfg["model"]["expert_grad_accum"] = delayed
            result = predict(cfg, audit=True)
            row = next(r for r in result["precision_audit"]
                       if r["name"] == name and r["phase"] == phase and r["layer"] == 0)
            old = row["gradient_accumulation"]
            self.assertEqual(row["gradient_accumulation_executions"], 2)
            self.assertEqual(old["added_bytes"], 4 * old["adds"])
            # At 90% of 4,800 bytes/ns the added read is bandwidth limited.
            self.assertEqual(row["gradient_accumulation_ns"], 2 * ((old["added_bytes"]+4319)//4320))

    def test_complete_update_audit(self):
        path = Path(__file__).resolve().parents[1] / "examples/precision.json"
        cfg = json.loads(path.read_text())
        result = predict(cfg, audit=True)
        self.assertEqual(result["status"], "ESTIMATED")
        rows = result["precision_audit"]
        self.assertTrue(result["precision_summary"]["reused_templates"])
        totals = result["precision_summary"]["conversion_totals"]
        self.assertEqual(sum(row["conversion_ns"] for row in rows)*256, totals["service_ns"])
        self.assertEqual(sum(row["conversion_step_bytes"] for row in rows)*256, totals["bytes"])
        first = {(r["name"], r["phase"]): r for r in rows if r["layer"] == 0}
        self.assertEqual(first["attention.q1", "forward"]["compute"], "fp8")
        self.assertEqual(first["attention.q1", "dx"]["compute"], "bf16")
        self.assertTrue(first["attention.q1", "recompute"]["inputs"]["w"]["reused"])
        self.assertIn("Dequantize", [op["conversion"] for op in first["expert.gate", "forward"]["conversions"]])
        cfg["model"]["precision_policy"]["operators"]["expert.gate"]["forward"]["compute"] = "fp4"
        with self.assertRaisesRegex(ValueError, "unsupported dense precision"):
            predict(cfg)

    def test_accumulator_peak_service_and_resource_bound(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "examples/absolute.json").read_text())
        rule = dict(compute="bf16", accumulate="fp16")
        cfg["model"]["precision_policy"] = dict(operators={"attention.q1": {"forward": rule}})
        with self.assertRaisesRegex(ValueError, "bf16[+]fp16"):
            predict(cfg)
        cfg["hardware"]["dense_tflops"] = {"bf16+fp16": 1}
        slow = predict(cfg, audit=True, catalog=True)
        row = next(r for r in slow["precision_audit"]
                   if r["name"] == "attention.q1" and r["phase"] == "forward")
        self.assertEqual(row["resource"], "bf16+fp16")
        work = slow["stages"][0]["work"]["bf16+fp16"]
        self.assertEqual(slow["limiting_resource"]["resource"], "bf16+fp16")
        self.assertAlmostEqual(slow["lower_bound_ms"], work / 1e9)
        self.assertTrue(any(s["accumulate"] == "fp16"
                            for s in slow["primitive_catalog"].values() if s["kind"] == "operator"))
        cfg["hardware"]["dense_tflops"]["bf16+fp16"] = 2
        fast = predict(cfg)
        self.assertLess(fast["step_ms"], slow["step_ms"])
        self.assertAlmostEqual(fast["lower_bound_ms"] * 2, slow["lower_bound_ms"])
        rule.update(compute="tf32", accumulate="fp32")
        with self.assertRaisesRegex(ValueError, "tf32[+]fp32"):
            predict(cfg)
        cfg["hardware"]["dense_tflops"] = {"tf32+fp32": 1}
        self.assertIn("tf32+fp32", predict(cfg)["stages"][0]["work"])
        for invalid in ({"x+fp32": 1}, {"bf16+fp16": 0}, {"tf32+fp32": True}, []):
            cfg["hardware"]["dense_tflops"] = invalid
            with self.assertRaises(ValueError):
                predict(cfg)

    def test_pipeline_transfer_is_priced(self):
        cfg = dict(training=dict(framework="megatron", world_size=160, pp=10, ep=16, cp=8,
                                 vpp=2, sequence_length=2048, global_batch_size=2),
                   hardware=dict(gpu="B300"), model=dict(recompute="full"))
        plain = predict(cfg)
        policy = dict(operators={"pipeline": {"forward": {"communication": "fp8"}}})
        cfg["model"].update(precision_policy=policy)
        compressed = predict(cfg, audit=True)
        self.assertLess(compressed["stages"][0]["service_ms"]["pipeline_comm"],
                        plain["stages"][0]["service_ms"]["pipeline_comm"])
        rows = [row for row in compressed["precision_audit"] if row["name"] == "pipeline"]
        self.assertGreater(sum(row["conversion_ns"] for row in rows), 0)


if __name__ == "__main__":
    unittest.main()
