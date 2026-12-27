"""Synthetic checks on local shapes, physical services and conversion lifetimes."""

from fractions import Fraction
from functools import partial
import unittest

from tests.test_counted import audit
from tests import FieldChecks, config
from tests.test_prediction import estimate

from costmodel.model.precision import PrecisionCompiler, layout


def tensor(shape=(3, 5), identity="x", dtype="bf16", **kwargs):
    return dict(id=identity, shape=shape, dtype=dtype, **kwargs)


def kinds(result):
    return [op["conversion"] for op in result["audit"]["conversions"]]


def launches(result):
    return ((op, stage) for op in result.plan.base.instructions.values() for stage in op.stages)


class PrecisionTests(FieldChecks):
    def setUp(self):
        self.compiler = PrecisionCompiler()

    def test_disabled_layout_flags_preserve_source_scale_groups(self):
        spec = dict(materialize_qdq=False, transpose_copy=False)
        inputs = dict(x=tensor(dtype="fp8", encoding=dict(group=4)))
        result = self.compiler.compile("linear", "forward", inputs, (3, 2), 60,
                                       defaults=dict(inputs=dict(x=spec)))
        self.assertEqual(kinds(result), ["Dequantize"])

    def test_materialized_qdq_and_layout_copy(self):
        spec = dict(format="e2m1", group=4, materialize_qdq=True, transpose_copy=True)
        rule = dict(inputs={"w": spec}, compute="bf16", cache_weights=True)
        inputs = dict(w=tensor((2, 3, 5), identity="w", weight=True))
        run = partial(self.compiler.compile, "linear", "dx", inputs, (2, 5), 60, defaults=rule)
        result = run()
        self.assertEqual(kinds(result), ["QDQ", "TransposeCopy"])
        self.assertEqual(result["spans"], [("workspace", 60, 0, 1)])
        self.assertFields(result["audit"], conversion_bytes=8*30, conversion_instructions=7*30)
        self.assertFields(result, workspace_bytes=2*30, weight_cache_bytes=2*30)
        self.assertEqual(kinds(run()), [])
        spec["transpose_copy"] = False
        self.assertEqual(kinds(run()), ["QDQ"])
        for bad in (dict(fuse=True), dict(format="bf16"), dict(transpose_copy=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(override=dict(inputs=dict(w=bad)))

    def test_quantized_output_workspace_overlaps_live_casts(self):
        inputs = dict(x=tensor((2, 3)), w=tensor((3, 5), identity="w"))
        result = self.compiler.compile("linear", "forward", inputs, (2, 5), 60,
                                       defaults=dict(compute="fp32", output="fp8"))
        self.assertFields(result, workspace_bytes=4 * (6 + 15 + 10), intermediates=[("workspace", n) for n in (24, 60, 40)])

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
            self.assertRaises(ValueError, PrecisionCompiler, {"default": {"forward": bad}})

    def test_two_dimensional_scales_and_matrix_boundaries(self):
        spec = dict(group=32, group_rows=32, scale_dtype="ue8m0", alignment=16, pad=True)
        row = layout((2, 33, 35), "fp8", spec)
        self.assertFields(row, groups=8, padded_elements=8192, bytes=8208)
        self.assertEqual(row["padding_bytes"] + row["scale_bytes"] + 2*33*35, 8208)
        # FP4 rows start on separate bytes, even when each has an odd width.
        self.assertEqual(layout((3, 5), "fp4", {"scale_bytes": 1})["bytes"], 12)
        self.assertEqual(layout((0, 32), "fp8")["bytes"], 0)

    def test_native_qdq_and_fused(self):
        rule = dict(inputs={"x": dict(format="e2m1", group=4, scale_dtype="ue8m0")},
                    compute="bf16")
        run = partial(self.compiler.compile, "matmul", "forward", {"x": tensor()}, (3, 2), 60, defaults=rule)
        qdq = run()
        self.assertEqual(kinds(qdq), ["Quantize", "Pack", "Unpack", "Dequantize"])
        self.assertEqual(qdq["ops"][0]["bytes"], 30 + 15 + 6)
        self.assertEqual(qdq["ops"][-1]["bytes"], 30 + 12)
        self.assertGreater(qdq["workspace_bytes"], 0)
        fused = run(override={"fuse": True})
        self.assertFields(fused["audit"], conversion_bytes=0, conversion_instructions=qdq["audit"]["conversion_instructions"])
        self.assertEqual(fused["workspace_bytes"], 0)
        native = run(override={"compute": "fp4"})
        self.assertEqual(kinds(native), ["Quantize", "Pack"])
        self.assertFields(native["ops"][-1], bytes=9 + 6 + 12, dtype="fp4")

    def test_output_to_input_same_width_reencoding(self):
        codec = dict(format="e4m3", group=4, scale_dtype="ue8m0", pad=True)
        producer = self.compiler.compile("producer", "forward", {}, (3, 5), 60, output_id="shared",
                                         defaults={"output": codec})
        source = producer["output"]
        self.assertEqual(kinds(producer), ["Quantize", "Pack"])
        self.assertEqual(source["encoding"]["scale_dtype"], "ue8m0")
        for changed in (dict(format="e5m2"), dict(scale_dtype="e4m3"), dict(group=2),
                        dict(group_rows=2), dict(alignment=32), dict(pad=False)):
            result = self.compiler.convert("consumer", "forward", source, dict(codec, **changed))
            self.assertIn("Quantize", kinds(result))
            self.assertIn("Dequantize", kinds(result))
        self.assertEqual(self.compiler.convert("consumer", "forward", source, codec)["ops"], [])
        self.assertEqual(self.compiler.transfer("wire", "forward", source)["wire_bytes"], 30)
        moved = self.compiler.transfer("wire", "forward", source,
                                       defaults=dict(communication=dict(codec, format="e5m2")))
        self.assertTrue(moved["before"] and moved["after"])
        self.assertEqual(moved["output"]["encoding"], source["encoding"])

    def test_activation_and_weight_cache_scopes(self):
        rule = dict(compute="fp8", reuse_inputs=True, cache_weights=True)
        args = {"x": tensor(), "w": tensor(identity="w", weight=True)}

        run = partial(self.compiler.compile, "linear", "forward", args, (3, 5), 150, defaults=rule)

        first = run()
        self.assertGreater(first["weight_cache_bytes"], 0)
        self.assertGreater(first["cache_bytes"], 0)
        self.assertEqual(kinds(run()), [])
        self.compiler.reset(keep_weights=True)
        self.assertEqual(kinds(run()), ["Quantize"])
        args["w"]["version"] = 2
        self.assertEqual(kinds(run()), ["Quantize"])
        self.compiler.transfer("receive", "forward", args["x"])
        self.assertEqual(kinds(run()), ["Quantize"])
        self.compiler.reset()
        self.assertEqual(kinds(run()), ["Quantize", "Quantize"])

    def test_parallel_operands_share_the_consumer_not_the_cast(self):
        args = {port: tensor(identity=port, dtype="fp32") for port in ("x", "w")}
        result = self.compiler.compile("matmul", "dx", args, (3, 3), 90)
        self.assertEqual(result["reads"], {"x": 0, "w": 1})
        self.assertEqual(result["spans"], [("workspace", 30, 0, 2), ("workspace", 30, 1, 2)])
        fused = self.compiler.compile("matmul", "dx", args, (3, 3), 90, defaults={"fuse": True})
        self.assertEqual(fused["spans"], [])
        self.assertEqual(fused["reads"], {"x": 2, "w": 2})

    def test_tf32_reads_fp32_and_keeps_compute_format(self):
        for accumulator in ("fp16", "bf16", "fp32"):
            result = self.compiler.compile("matmul", "dx", {"dy": tensor(), "w": tensor(dtype="fp32")},
                                           (3, 5), 150, defaults={"compute": "tf32", "accumulate": accumulator})
            self.assertEqual(kinds(result), ["Cast"])
            self.assertEqual(result["audit"]["inputs"]["dy"]["target"], "fp32")
            self.assertFields(result["ops"][-1], dtype="tf32", accumulate=accumulator, bytes=15 * (4 + 4 + 2))

    def test_fp32_source_three_tensor_products(self):
        inputs = dict(x=tensor(dtype="fp32"))
        result = self.compiler.compile("gram", "optimizer", inputs, (3, 3), 90,
                                       defaults={"compute": "bf16x3", "output": "fp32"})
        self.assertEqual(kinds(result), ["SplitBF16"])
        self.assertFields(result["ops"][-1], dtype="bf16", flops=270, bytes=4 * (15 + 9))

    def test_three_component_matrix_product(self):
        rule = dict(compute="bf16x9", accumulate="fp32")
        inputs = dict(x=tensor((3, 5), dtype="fp32"), w=tensor((5, 2), identity="w"))
        run = partial(self.compiler.compile, "linear", "dw", inputs, (3, 2), 60, defaults=rule)
        result = run()
        self.assertEqual(kinds(result), ["SplitBF16", "Cast", "SplitBF16"])
        x, cast, w, main = result["ops"]
        self.assertEqual(x["instructions"], {"cast": 45, "subtract": 30})
        self.assertEqual((x["bytes"], cast["bytes"], w["bytes"]), (150, 60, 100))
        self.assertEqual(result["workspace_bytes"], 15*6 + 10*(4+6))
        self.assertFields(main, dtype="bf16", flops=540, bytes=174, components=3, products=9)
        self.assertEqual(result["output"]["dtype"], "fp32")
        fused = run(override={"fuse": True})
        self.assertEqual(fused["workspace_bytes"], 0)
        self.assertEqual(fused["audit"]["bytes"], 15*4 + 10*2 + 6*4)
        self.assertRaisesRegex(ValueError, "FP32 accumulation", run, override={"accumulate": "fp16"})
        with self.assertRaisesRegex(ValueError, "matrix product"):
            self.compiler.compile("bias", "forward", dict(x=tensor((10,))), (10,), 10, defaults=rule)

    def test_directional_wire_and_shard_shapes(self):
        spec = dict(communication={"format": "fp8", "group": 4, "scale_bytes": 1})
        result = self.compiler.transfer("weights", "forward", tensor((6, 5)), defaults=spec, send_shape=(3, 5))
        self.assertEqual(result["wire_bytes"], 42)
        self.assertEqual(result["before"][0]["bytes"], 30 + 21)
        self.assertEqual(result["after"][0]["bytes"], 42 + 60)
        host = self.compiler.transfer("host", "backward", tensor(), defaults=spec, receive_shape=())
        self.assertFalse(host["after"])


class PrecisionIntegration(unittest.TestCase):
    def test_unknown_operand_rejected_by_public_predict(self):
        cfg = config("precision")
        cfg["model"]["precision_policy"]["operators"]["attention.q1"]["dx"]["inputs"] = {"typo": "fp8"}
        self.assertEqual(estimate(cfg).reason, "unknown_precision_port")

    def test_old_gradient_read_starts_on_second_microbatch(self):
        cfg = config()
        cfg["training"].update(global_batch_size=48, sequence_length=8192)
        for delayed, name in ((True, "expert.gate"), (False, "expert.gradients")):
            cfg["model"]["expert_grad_accum"] = delayed
            result = estimate(cfg)
            prices = result.prepared.performance
            extra = [(op.wave, s) for op, s in launches(result)
                     if op.id.layer == 0 and s["key"]["kernel"] == name + ".add_previous"]
            self.assertEqual(sorted(wave for wave, _ in extra), [1, 2])
            plan = result.plan.base
            slices = [s for s in plan.storage.objects.values() if s.category == "gradient_input"
                      and s.acquire.layer == 0 and s.release[-1].operation == name + ".add_previous"]
            self.assertEqual(sorted(plan.instructions[s.acquire].wave for s in slices), [1, 2])
            self.assertTrue(all(s.acquire.operation == name for s in slices))
            for _, stage in extra:
                op = stage["key"]["primitive"]
                self.assertEqual(op["bytes"], 4 * op["flops"])
                self.assertEqual(prices.lookup(stage).body, Fraction(op["bytes"], 4320))

    def test_complete_update_audit(self):
        cfg = config("precision")
        result = estimate(cfg)
        self.assertEqual(result.status, "ESTIMATED")
        meta = result.prepared.graph.metadata
        self.assertEqual(meta["waves"], (0, 0))
        self.assertEqual(audit(meta, 0, "attention.q1")["compute"], "fp8")
        self.assertEqual(audit(meta, 0, "attention.q1", "dx")["compute"], "bf16")
        self.assertTrue(audit(meta, 0, "attention.q1", "recompute")["inputs"]["w"]["reused"])
        conversions = audit(meta, 0, "expert.gate")["conversions"]
        self.assertIn("Dequantize", [op["conversion"] for op in conversions])
        emitted = [s for _, s in launches(result) if "conversion" in s["key"]["primitive"]]
        self.assertTrue(emitted)
        profiles = [result.prepared.performance.lookup(s) for s in emitted]
        self.assertGreater(sum(p.body for p in profiles), 0)
        self.assertEqual(sum(p.basis.totals["g0.hbm"] for p in profiles),
                         sum(s["key"]["primitive"]["bytes"] for s in emitted))
        cfg["model"]["precision_policy"]["operators"]["expert.gate"]["forward"]["compute"] = "fp4"
        self.assertEqual(estimate(cfg).reason, "dense_tflops")

    def test_accumulator_peak_service_and_resource_bound(self):
        cfg = config()
        rule = dict(compute="bf16", accumulate="fp16")
        cfg["model"]["precision_policy"] = dict(operators={"attention.q1": {"forward": rule}})
        self.assertEqual(estimate(cfg).actual, "bf16+fp16")
        cfg["hardware"]["dense_tflops"] = {"bf16+fp16": 1}
        slow = estimate(cfg)
        resource = "g0.bf16+fp16"
        services = [s for _, s in launches(slow) if resource in s["totals"]]
        self.assertTrue(services)
        self.assertTrue(all(s["key"]["accumulate"] == "fp16" for s in services))
        amount = sum(s["totals"][resource] for s in services)
        self.assertEqual(sum(slow.prepared.performance.lookup(s).lower for s in services), amount / 1000)
        cfg["hardware"]["dense_tflops"]["bf16+fp16"] = 2
        fast = estimate(cfg)
        self.assertLess(fast.evaluation.step_ns, slow.evaluation.step_ns)
        self.assertTrue(all(s["peaks"][resource] == 2000 for _, s in launches(fast) if resource in s["totals"]))
        rule.update(compute="tf32", accumulate="fp32")
        self.assertEqual(estimate(cfg).actual, "tf32+fp32")
        cfg["hardware"]["dense_tflops"] = {"tf32+fp32": 1}
        other = estimate(cfg)
        self.assertTrue(any("g0.tf32+fp32" in s["totals"] for _, s in launches(other)))
        for invalid in ({"x+fp32": 1}, {"bf16+fp16": 0}, {"tf32+fp32": True}, []):
            cfg["hardware"]["dense_tflops"] = invalid
            self.assertEqual(estimate(cfg).status, "INVALID_INPUT")

    def test_shared_source_packets_reach_local_readers(self):
        cfg = config()
        cfg["hardware"].update(gpu="B300", memory_gb=1500)
        cfg["training"].update(world_size=8, pp=4, cp=1, ep=2, global_batch_size=2, sequence_length=256)
        keys = dict(forward=dict(output="fp32"), recompute=dict(output="bf16"))
        cfg["model"].update(index_projection="latent", index_cache=False,
                            precision_policy=dict(operators={"index.k": keys}))
        base = estimate(cfg).plan.base
        objects = base.storage.objects.values()
        self.assertFalse(any(s.acquire.operation == "compressed.dkv" for s in objects))
        packets = {}
        for message, send in base.endpoints["send"].items():
            name = base.instructions[send].stages[0]["key"]["primitive"]["name"]
            if name not in ("index.keys.send", "candidate.send"):
                continue
            receive = base.endpoints["receive"][message]
            owner, = (s for s in objects if send in s.release)
            target, = (s for s in objects if receive in s.release and s.category == "receive")
            self.assertEqual((owner.acquire.rank, target.acquire.rank), (2, 3))
            self.assertEqual(owner.size, target.size)
            self.assertTrue(all(k.rank == 2 for k in owner.release))
            consumers = {(k.layer, k.purpose, k.operation) for k in target.release
                         if k.purpose in ("original", "replay")}
            self.assertEqual(len(consumers), 4)
            packets[name] = owner.size, consumers
        self.assertEqual(packets["candidate.send"], (256 * 2048 * 4, {
            (layer, purpose, "index.scan") for layer in (32, 36) for purpose in ("original", "replay")}))
        self.assertEqual(packets["index.keys.send"], (256 * 128 * 4, {
            (layer, purpose, op) for layer in (32, 36)
            for purpose, op in (("original", "index.scan.k.Cast"), ("replay", "index.keys.value.Cast"))}))

    def test_communication_outputs_live_until_conversion_or_consumer(self):
        cfg = config()
        cfg["training"]["sequence_length"] = 1024
        operators = {name: {"forward": {"output": "fp32"}}
                     for name in ("index.keys", "compressed.kv", "expert.combine", "engram.reply")}
        cfg["model"]["precision_policy"] = dict(operators=operators)
        base = estimate(cfg).plan.base
        objects = base.storage.objects.values()
        for name, size, consumer in (("index.keys", 1024*4096*4, "index.scan.k.Cast"),
                                     ("compressed.kv", 1024*512*4, "attention.sparse.hybrid.global_kv.Cast"),
                                     ("expert.combine", 384*5120*4, "expert.combine.value.Cast"),
                                     ("engram.reply", 1533*256*4, "engram.reply.value.Cast")):
            layer = 14 if name == "engram.reply" else 20
            value, = (s for s in objects if s.acquire.operation == name + ".receive.Cast"
                      and s.acquire.layer == layer and s.acquire.purpose == "original")
            self.assertEqual(value.size, size)
            self.assertIn(consumer, {k.operation for k in value.release})
            self.assertTrue(all(k.rank == value.acquire.rank for k in value.release))

    def test_pipeline_packet_owns_both_gradient_slices(self):
        cfg = config()
        cfg["training"].update(pp=2, global_batch_size=8, sequence_length=1024)
        policy = {phase: {"communication": "fp8"} for phase in ("forward", "backward")}
        cfg["model"]["precision_policy"] = dict(operators={"pipeline": policy})
        result = estimate(cfg)
        base = result.plan.base
        encoders = [k for k in base.order if k.operation == "pipeline.send.Quantize" and k.stage == "backward"]
        self.assertEqual(len(encoders), 2)
        buffers = [s for s in base.storage.objects.values() if s.acquire.stage == "backward"]
        wire, = (s for s in buffers if s.category == "send")
        self.assertEqual(wire.acquire, encoders[0])
        self.assertEqual(wire.size, 2 * 1351680)
        self.assertEqual(wire.release[-1].purpose, "receive")
        decoded = [s for s in buffers if s.category == "decoded"]
        self.assertEqual([s.size for s in decoded], [2621440, 2621440])
        self.assertTrue(all(s.release[-1].operation == "19.GradSum" for s in decoded))

    def test_pipeline_transfer_is_priced(self):
        cfg = dict(training=dict(framework="megatron", world_size=160, pp=10, ep=16, cp=8,
                                 vpp=2, sequence_length=2048, global_batch_size=2),
                   hardware=dict(gpu="B300"), model=dict(recompute="full"))

        def transport(result):
            stages = [s for t, s in launches(result)
                      if t.phase == "forward" and t.id.rank == 0 and s["key"]["kernel"] == "pipeline"]
            self.assertTrue(stages)
            return sum(result.prepared.performance.lookup(s).body for s in stages)

        base = transport(estimate(cfg))
        cfg["model"]["precision_policy"] = dict(operators={"pipeline": {"forward": {"communication": "fp8"}}})
        compressed = estimate(cfg)
        self.assertLess(transport(compressed), base)
        objects = compressed.plan.base.storage.objects.values()
        for s in objects:
            if s.category in {"adjoint", "activation", "decoded"}:
                self.assertTrue(all(k.rank == s.acquire.rank for k in s.release))
        decoded = [s for s in objects if s.category == "decoded"]
        self.assertEqual(len(decoded), 19)
        self.assertTrue(any(len(s.release) > 2 for s in decoded))
        for port, kind in (("send", "Quantize"), ("receive", "Dequantize")):
            rows = [s for _, s in launches(compressed) if s["key"]["kernel"] == f"pipeline.{port}.{kind}"]
            self.assertGreater(sum(compressed.prepared.performance.lookup(s).body for s in rows), 0)


if __name__ == "__main__":
    unittest.main()
