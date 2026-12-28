"""Flash edge, format and schedule regression cases."""

from tests.test_counted import audit, move, moves, records, workload
from tests import FieldChecks


def first_layer(operators=None, ep=16, **options):
    training = dict(sequence_length=1024, ep=ep)
    return workload(training, precision_policy=dict(operators=operators or {}), **options)


class FlashPrecisionTests(FieldChecks):
    def assertConversion(self, row, port, source, size):
        self.assertEqual(row["inputs"][port]["source"], source)
        self.assertEqual(row["conversion_bytes"], size)

    def test_shared_latent_keys_keep_producer_encoding_for_each_phase(self):
        for cp, producer in ((1, "index.k"), (2, "index.keys")):
            training = dict(world_size=8, sequence_length=256, global_batch_size=8, pp=4, cp=cp, ep=2)
            policy = {producer: dict(forward=dict(output="fp32"), recompute=dict(output="bf16"))}
            layers = workload(training, index_projection="latent", index_cache=False, recompute="full",
                              precision_policy=dict(operators=policy))
            for layer in (2, 20, 24, 28, 32, 36):
                with self.subTest(cp=cp, layer=layer):
                    size = 6*128*(128 if layer == 2 else 256)
                    self.assertConversion(audit(layers, layer, "index.scan"), "k", "fp32", size)
                    self.assertConversion(audit(layers, layer, "index.scan", "recompute"), "k", "bf16", 0)
            send, = [c for c in moves(layers,20,"forward") if c["name"] == "index.keys.send"]
            self.assertEqual(send["bytes"], 256*128*(4 if cp == 1 else 2)//cp)

    def test_expert_input_uses_producer_layout_once(self):
        for ep, name, alignment in ((1, "expert.permute", 8), (16, "expert.dispatch", 1)):
            policy = {name: dict(forward=dict(output="fp32"))}
            for mode in ("none", "full"):
                opts = dict(ep=ep, recompute=mode, expert_alignment=alignment)
                base = first_layer(**opts)
                block = first_layer(policy, **opts)
                rows = block["experts"]["padded"]
                self.assertEqual(rows, 3072 if ep == 1 else 1536)
                for op in ("expert.gate", "expert.up"):
                    for phase in ("forward", "dw"):
                        self.assertConversion(audit(block, 0, op, phase), "x", "fp32", 6*rows*5120)
                delta = 2*rows*5120
                for key, active in (("activation_bytes", "none"), ("replay_bytes", "full")):
                    change = block["storage"][0][key] - base["storage"][0][key]
                    self.assertEqual(change, delta if mode == active else 0)
                if ep == 1:
                    self.assertFalse(any(c["domain"] == "ep" for c in moves(block,0,"forward")))

    def test_backward_fetch_precedes_recompute_and_rejects_stale_packet(self):
        policy = {"expert.weights": dict(forward=dict(output="fp32"),
                                        backward=dict(output="bf16", communication="bf16"))}
        training = dict(world_size=256, sequence_length=8192, global_batch_size=32, cp=8, ep=16)
        last = workload(training, recompute="full", expert_weight_comm="fp4", expert_packet_cache_bytes=999999999,
                        precision_policy=dict(operators=policy))
        self.assertEqual(last["storage"][39]["retained_weight_bytes"], 0)
        self.assertIn("expert.weights", [c["name"] for c in moves(last,39,"backward")])
        for part in ("gate", "up", "down"):
            name = "expert." + part
            self.assertEqual(audit(last, 39, name)["conversion_bytes"], 1698693120)
            self.assertConversion(audit(last, 39, name, "recompute"), "w", "bf16", 0)

    def test_swiglu_gradient_views_and_projection_reshapes(self):
        groups = {"expert": 256*6, "shared": 256}
        policy = {f"{kind}.swiglu.grad": dict(backward=dict(output="fp32")) for kind in groups}
        policy.update({name: dict(dx=dict(output="fp32")) for name in ("attention.o2", "attention.o1")})
        block = first_layer(policy)
        for kind, rows in groups.items():
            for part in ("gate", "up"):
                for phase in ("dx", "dw"):
                    row = audit(block,0, kind + "." + part, phase)
                    self.assertConversion(row, "dy", "fp32", 6*rows*2304)
                    self.assertEqual(row["inputs"]["dy"]["shape"], (rows, 2304))
        self.assertEqual(audit(block,0, "attention.o1", "dw")["inputs"]["dy"]["source"], "fp32")
        self.assertEqual(audit(block,0, "attention.sparse", "backward")["inputs"]["dy"]["source"], "fp32")

    def test_attention_and_index_compute_require_operand_conversion(self):
        policy = {"attention.sparse*": dict(forward=dict(compute="fp8")),
                  "index.scan": dict(forward=dict(compute="fp8")),
                  "attention.q1": dict(dx=dict(compute="bf16x9"))}
        block = first_layer(policy)
        for name in ("attention.sparse.csa2", "index.scan"):
            op = audit(block, 2, name)
            self.assertTrue(all(v["target"] == "fp8" for v in op["inputs"].values()))
            self.assertGreater(op["conversion_bytes"], 0)
        self.assertEqual(audit(block,2, "attention.q1", "dx")["flops"], 9*2*256*5120*1280)
        bad = {"index.scan": dict(forward=dict(compute="bf16x9"))}
        self.assertRaisesRegex(ValueError, "matrix product", first_layer, bad)

    def test_old_gradient_read_where_accumulation_occurs(self):
        train = dict(world_size=256, sequence_length=8192, global_batch_size=64, cp=8, ep=16)
        for delayed in (True, False):
            layer = workload(train, expert_grad_accum=delayed)
            extra = [op for _, cost in records(layer,0,"backward") for op in cost["ops"]
                     if op.get("after_first_wave") and op["name"].startswith("expert.")]
            self.assertEqual(len(extra), 3 if delayed else 1)
            count = 24*3*5120*2304 // (1 if delayed else 16)
            self.assertEqual(sum(op["flops"] for op in extra), count)
            self.assertEqual(sum(op["bytes"] for op in extra), 4*count)
        self.assertFalse(any(op.get("after_first_wave") for _, cost in records(first_layer(), 0, "backward")
                             for op in cost["ops"]))

    def test_directions_and_downstream_storage(self):
        policy = {"attention.q1": {
            "forward": dict(compute="bf16", output="fp32"),
            "recompute": dict(compute="fp8", output="bf16"),
            "dx": dict(compute="bf16", inputs={"w": {"format": "fp4"}}),
            "dw": dict(compute="fp32", output="bf16"),
        }}
        block = first_layer(policy, recompute="full")
        for phase, source in (("forward", "fp32"), ("recompute", "bf16")):
            self.assertEqual(audit(block, 0, "attention.norm", phase)["inputs"]["x"]["source"], source)
        self.assertEqual(audit(block,0, "attention.q1", "recompute")["compute"], "fp8")
        dx = audit(block,0, "attention.q1", "dx")
        self.assertEqual([x["conversion"] for x in dx["conversions"]],
                         ["Quantize", "Pack", "Unpack", "Dequantize"])
        self.assertEqual(audit(block,0, "attention.q1", "dw")["compute"], "fp32")
        buffer = next(c["accumulation"] for _, c in records(block,0,"backward")
                      if "accumulation" in c and c["audit"]["name"] == "attention.q1")
        self.assertEqual(buffer["conversions"][0]["dst_dtype"], "fp32")
        plain = first_layer()
        saved = first_layer(policy)
        self.assertEqual(saved["storage"][0]["activation_bytes"] - plain["storage"][0]["activation_bytes"], 256*1280*2)

    def test_reuse_and_fusion(self):
        spec = dict(format="e4m3", group=32, scale_dtype="ue8m0")
        rule = dict(reuse_inputs=True, cache_weights=True, inputs=dict(x=spec, w=spec))
        policy = {"expert.gate": dict(forward=rule, dx=dict(rule, inputs=dict(dy=spec, w=spec))),
                  "expert.up": dict(forward=rule)}
        block = first_layer(policy, recompute="full")
        first = audit(block, 0, "expert.gate")
        self.assertGreater(first["weight_cache_bytes"], 0)
        shared = audit(block, 0, "expert.up")
        self.assertEqual(shared["inputs"]["x"]["producer"], first["precision_id"])
        for phase in ("recompute", "dx"):
            self.assertTrue(audit(block, 0, "expert.gate", phase)["inputs"]["w"]["reused"])
        fused = first_layer({"expert.gate": dict(forward=dict(rule, fuse=True))})
        row = audit(fused, 0, "expert.gate")
        self.assertFields(row, conversion_bytes=0, weight_cache_bytes=0)
        self.assertGreater(row["conversion_instructions"], 0)

    def test_paired_projection_retains_both_conversion_chains(self):
        codec = dict(format="fp8", group=16, scale_bytes=1)
        rule = dict(forward=dict(inputs={"x": codec, "w": codec}, reuse_inputs=True, output="fp8"))
        block = first_layer({"expert.gate": rule, "expert.up": rule}, expert_gate_up=True)
        pair, = [cost for _, cost in records(block, 0, "forward")
                 if cost.get("audit", {}).get("name") == "expert.gate_up"]
        row = pair["audit"]
        self.assertEqual(row["output_shape"][-1], 4608)
        self.assertTrue(row["inputs"]["expert.up.x"]["reused"])
        self.assertEqual(len(pair["ops"]), len(row["conversions"]) + 1)
        self.assertEqual(sum(op["conversion"] == "Quantize" for op in row["conversions"]), 5)
        self.assertEqual(len(pair["weight_reads"]["expert"]), 2)

    def test_ep_payload_scale_and_schedule(self):
        codec = dict(format="fp4", group=48, scale_dtype="ue8m0", alignment=256, pad=True)
        policy = {"expert.dispatch": dict(forward=dict(communication=codec, output="fp32"))}
        block = first_layer(policy)
        row = audit(block, 0, "expert.dispatch")
        rows = 256*6
        groups = rows*((5120+47)//48)
        self.assertFields(row["wire"], scale_bytes=groups, bytes=(groups*(48//2+1)+255)//256*256)
        self.assertEqual(audit(block, 0, "expert.gate")["inputs"]["x"]["source"], "fp32")
        event = move(block, 0, "forward", "expert.dispatch")
        self.assertEqual(event["bytes"], row["wire"]["bytes"] + 8*rows)
        self.assertEqual(event["before"][-1]["conversion"], "Pack")
        self.assertEqual(event["after"][0]["conversion"], "Unpack")

    def test_muon_compensated_matmul_and_owner_shape(self):
        codec = dict(format="fp4", group=32, group_rows=32, scale_dtype="ue8m0")
        policy = {"expert.weights": dict(forward=dict(communication=codec)),
                  "expert.gate.muon.gram": dict(optimizer=dict(compute="bf16x3", output="fp32"))}
        block = first_layer(policy, optimizer="muon", muon_steps=10)
        owner = audit(block, 0, "expert.weights")
        self.assertEqual(owner["inputs"]["send"]["shape"], (24*3*5120//4, 2304))
        self.assertEqual(owner["wire"]["groups"], 24*3*5120*2304//(32*32))
        gram = audit(block,0, "expert.gate.muon.gram", "optimizer")
        self.assertFields(gram, flops=3*2*2304*2304*5120*10*24//4, compute="bf16x3")
        self.assertIn("SplitBF16", [x["conversion"] for x in gram["conversions"]])
