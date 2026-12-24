"""Flash edge, format and schedule regression cases."""

import unittest

from costmodel.model.absolute_flash import build_flash_workload


def first_layer(operators, ep=16, **options):
    training = dict(world_size=64, sequence_length=1024, global_batch_size=16, micro_batch_size=1,
                    pp=1, vpp=1, tp=1, cp=4, dp=16, ep=ep)
    model = dict(options, precision_policy=dict(operators=operators))
    return build_flash_workload(dict(training=training, model=model))["blocks"][1]


def audit(block, name, phase):
    return next(entry for entry in block["precision_audit"]
                if entry["name"] == name and entry["phase"] == phase)


class FlashPrecisionTests(unittest.TestCase):
    def test_shared_latent_keys_keep_producer_encoding_for_each_phase(self):
        for cp, producer in ((1, "index.k"), (2, "index.keys")):
            training = dict(world_size=8, sequence_length=256, global_batch_size=8, micro_batch_size=1,
                            pp=4, vpp=1, tp=1, cp=cp, dp=2//cp, ep=2)
            policy = {producer: dict(forward=dict(output="fp32"), recompute=dict(output="bf16"))}
            model = dict(index_projection="latent", index_cache=False, recompute="full",
                         precision_policy=dict(operators=policy))
            layers = build_flash_workload(dict(training=training, model=model))["blocks"][1:]
            for layer in (2, 20, 24, 28, 32, 36):
                with self.subTest(cp=cp, layer=layer):
                    forward = audit(layers[layer], "index.scan", "forward")
                    replay = audit(layers[layer], "index.scan", "recompute")
                    self.assertEqual(forward["inputs"]["k"]["source"], "fp32")
                    self.assertEqual(forward["conversion_bytes"], 6*128*(128 if layer == 2 else 256))
                    self.assertEqual(replay["inputs"]["k"]["source"], "bf16")
                    self.assertEqual(replay["conversion_bytes"], 0)
            send, = [c for c in layers[20]["forward"]["comm"] if c["name"] == "index.keys.send"]
            self.assertEqual(send["bytes"], 256*128*(4 if cp == 1 else 2)//cp)

    def test_expert_input_uses_producer_layout_once(self):
        for ep, name, alignment in ((1, "expert.permute", 8), (16, "expert.dispatch", 1)):
            policy = {name: dict(forward=dict(output="fp32"))}
            for mode in ("none", "full"):
                opts = dict(ep=ep, recompute=mode, expert_alignment=alignment)
                base = first_layer({}, **opts)
                block = first_layer(policy, **opts)
                rows = block["experts"]["padded"]
                self.assertEqual(rows, 3072 if ep == 1 else 1536)
                for op in ("expert.gate", "expert.up"):
                    for phase in ("forward", "dw"):
                        entry = audit(block, op, phase)
                        self.assertEqual(entry["inputs"]["x"]["source"], "fp32")
                        self.assertEqual(entry["conversion_bytes"], 6*rows*5120)
                delta = 2*rows*5120
                self.assertEqual(block["activation_bytes"] - base["activation_bytes"],
                                 delta if mode == "none" else 0)
                self.assertEqual(block["replay_bytes"] - base["replay_bytes"],
                                 delta if mode == "full" else 0)
                if ep == 1:
                    self.assertFalse(any(c["domain"] == "ep" for c in block["forward"]["comm"]))

    def test_backward_fetch_precedes_recompute_and_rejects_stale_packet(self):
        policy = {"expert.weights": dict(forward=dict(output="fp32"),
                                        backward=dict(output="bf16", communication="bf16"))}
        training = dict(world_size=256, sequence_length=8192, global_batch_size=32, micro_batch_size=1,
                        pp=1, vpp=1, tp=1, cp=8, dp=32, ep=16)
        model = dict(recompute="full", expert_weight_comm="fp4", expert_packet_cache_bytes=999999999,
                     precision_policy=dict(operators=policy))
        result = build_flash_workload(dict(training=training, model=model))
        last = result["blocks"][-2]
        self.assertEqual(last["retained_weight_bytes"], 0)
        self.assertIn("expert.weights", [c["name"] for c in last["backward"]["comm"]])
        for part in ("gate", "up", "down"):
            forward = audit(last, "expert." + part, "forward")
            replay = audit(last, "expert." + part, "recompute")
            self.assertEqual(forward["conversion_bytes"], 1698693120)
            self.assertEqual(replay["inputs"]["w"]["source"], "bf16")
            self.assertEqual(replay["conversion_bytes"], 0)

    def test_swiglu_gradient_views_and_projection_reshapes(self):
        block = first_layer({
            "expert.swiglu.grad": dict(backward=dict(output="fp32")),
            "shared.swiglu.grad": dict(backward=dict(output="fp32")),
            "attention.o2": dict(dx=dict(output="fp32")),
            "attention.o1": dict(dx=dict(output="fp32")),
        })
        for kind, rows in (("expert", 256*6), ("shared", 256)):
            for part in ("gate", "up"):
                for phase in ("dx", "dw"):
                    row = audit(block, kind + "." + part, phase)
                    self.assertEqual(row["inputs"]["dy"]["source"], "fp32")
                    self.assertEqual(row["inputs"]["dy"]["shape"], [rows, 2304])
                    self.assertEqual(row["conversion_bytes"], 6*rows*2304)
        self.assertEqual(audit(block, "attention.o1", "dw")["inputs"]["dy"]["source"], "fp32")
        self.assertEqual(audit(block, "attention.sparse", "backward")["inputs"]["dy"]["source"], "fp32")

    def test_attention_and_index_compute_require_operand_conversion(self):
        policy = {"attention.sparse*": dict(forward=dict(compute="fp8")),
                  "index.scan": dict(forward=dict(compute="fp8")),
                  "attention.q1": dict(dx=dict(compute="bf16x9"))}
        train = dict(world_size=64, sequence_length=1024, global_batch_size=16, micro_batch_size=1,
                     pp=1, vpp=1, tp=1, cp=4, dp=16, ep=16)
        block = build_flash_workload(dict(training=train, model=dict(
            precision_policy=dict(operators=policy))))["blocks"][3]
        for name in ("attention.sparse.csa2", "index.scan"):
            op = audit(block, name, "forward")
            self.assertTrue(all(v["target"] == "fp8" for v in op["inputs"].values()))
            self.assertGreater(op["conversion_bytes"], 0)
        self.assertEqual(audit(block, "attention.q1", "dx")["flops"], 9*2*256*5120*1280)
        with self.assertRaisesRegex(ValueError, "matrix product"):
            first_layer({"index.scan": dict(forward=dict(compute="bf16x9"))})

    def test_old_gradient_read_where_accumulation_occurs(self):
        train = dict(world_size=256, sequence_length=8192, global_batch_size=64, micro_batch_size=1,
                     pp=1, vpp=1, tp=1, cp=8, dp=32, ep=16)
        for delayed in (True, False):
            model = dict(expert_grad_accum=delayed)
            layer = build_flash_workload(dict(training=train, model=model))["blocks"][1]
            extra = [op for op in layer["backward"]["ops"]
                     if op.get("after_first_wave") and op["name"].startswith("expert.")]
            self.assertEqual(len(extra), 3 if delayed else 1)
            count = 24*3*5120*2304 // (1 if delayed else 16)
            self.assertEqual(sum(op["flops"] for op in extra), count)
            self.assertEqual(sum(op["bytes"] for op in extra), 4*count)
        self.assertFalse(any(op.get("after_first_wave") for op in first_layer({})["backward"]["ops"]))

    def test_directions_and_downstream_storage(self):
        policy = {"attention.q1": {
            "forward": dict(compute="bf16", output="fp32"),
            "recompute": dict(compute="fp8", output="bf16"),
            "dx": dict(compute="bf16", inputs={"w": {"format": "fp4"}}),
            "dw": dict(compute="fp32", output="bf16"),
        }}
        block = first_layer(policy, recompute="full")
        norm = audit(block, "attention.norm", "forward")
        replay = audit(block, "attention.norm", "recompute")
        self.assertEqual(norm["inputs"]["x"]["source"], "fp32")
        self.assertEqual(replay["inputs"]["x"]["source"], "bf16")
        self.assertEqual(audit(block, "attention.q1", "recompute")["compute"], "fp8")
        dx = audit(block, "attention.q1", "dx")
        self.assertEqual([x["conversion"] for x in dx["conversions"]],
                         ["Quantize", "Pack", "Unpack", "Dequantize"])
        self.assertEqual(audit(block, "attention.q1", "dw")["compute"], "fp32")
        buffer = audit(block, "attention.q1.dw.accumulate", "dw")
        self.assertEqual(buffer["conversions"][0]["dst_dtype"], "fp32")
        plain = first_layer({})
        saved = first_layer(policy)
        self.assertEqual(saved["activation_bytes"] - plain["activation_bytes"], 256*1280*2)

    def test_reuse_and_fusion(self):
        spec = dict(format="e4m3", group=32, scale_dtype="ue8m0")
        rule = dict(reuse_inputs=True, cache_weights=True, inputs=dict(x=spec, w=spec))
        policy = {"expert.gate": dict(forward=rule, dx=rule), "expert.up": dict(forward=rule)}
        block = first_layer(policy, recompute="full")
        first = audit(block, "expert.gate", "forward")
        self.assertGreater(first["weight_cache_bytes"], 0)
        shared = audit(block, "expert.up", "forward")
        self.assertEqual(shared["inputs"]["x"]["producer"], first["precision_id"])
        self.assertTrue(audit(block, "expert.gate", "recompute")["inputs"]["w"]["reused"])
        self.assertTrue(audit(block, "expert.gate", "dx")["inputs"]["w"]["reused"])
        fused = first_layer({"expert.gate": dict(forward=dict(rule, fuse=True))})
        row = audit(fused, "expert.gate", "forward")
        self.assertEqual(row["conversion_bytes"], 0)
        self.assertGreater(row["conversion_instructions"], 0)
        self.assertEqual(row["weight_cache_bytes"], 0)

    def test_ep_payload_scale_and_schedule(self):
        codec = dict(format="fp4", group=48, scale_dtype="ue8m0", alignment=256, pad=True)
        policy = {"expert.dispatch": dict(forward=dict(communication=codec, output="fp32"))}
        block = first_layer(policy)
        row = audit(block, "expert.dispatch", "forward")
        rows = 256*6
        groups = rows*((5120+47)//48)
        self.assertEqual(row["wire"]["scale_bytes"], groups)
        self.assertEqual(row["wire"]["bytes"], (groups*(48//2+1)+255)//256*256)
        self.assertEqual(audit(block, "expert.gate", "forward")["inputs"]["x"]["source"], "fp32")
        event = next(c for c in block["forward"]["comm"] if c["name"] == "expert.dispatch")
        self.assertEqual(event["bytes"], row["wire"]["bytes"] + 8*rows)
        ops, i = block["forward"]["ops"], event["before_op"]
        self.assertEqual(ops[i-1]["conversion"], "Pack")
        self.assertEqual(ops[i]["conversion"], "Unpack")

    def test_muon_compensated_matmul_and_owner_shape(self):
        codec = dict(format="fp4", group=32, group_rows=32, scale_dtype="ue8m0")
        policy = {"expert.weights": dict(forward=dict(communication=codec)),
                  "expert.gate.muon.gram": dict(optimizer=dict(compute="bf16x3", output="fp32"))}
        block = first_layer(policy, optimizer="muon", muon_steps=10)
        owner = audit(block, "expert.weights", "forward")
        self.assertEqual(owner["inputs"]["send"]["shape"], [24*3*5120//4, 2304])
        self.assertEqual(owner["wire"]["groups"], 24*3*5120*2304//(32*32))
        gram = audit(block, "expert.gate.muon.gram", "optimizer")
        self.assertEqual(gram["flops"], 3*2*2304*2304*5120*10*24//4)
        self.assertEqual(gram["compute"], "bf16x3")
        self.assertIn("SplitBF16", [x["conversion"] for x in gram["conversions"]])
