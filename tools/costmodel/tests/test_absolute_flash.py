"""Independent integer checks for the single-configuration Flash ledger."""
import unittest

from costmodel.model.absolute_flash import build_flash_workload
from costmodel.planning.patterns import window_exchange


MIB = 2 ** 20


def workload(training=None, **model):
    t = dict(world_size=64, sequence_length=32768, global_batch_size=16, micro_batch_size=1,
             pp=1, vpp=1, tp=1, cp=4, ep=4)
    t.update(training or {})
    t["dp"] = t["world_size"] // (t["pp"] * t["cp"])
    return build_flash_workload(dict(training=t, model=model))


def event(block, phase, name, key="comm"):
    return next(item for item in block[phase][key] if item["name"] == name)


def names(block, phase, key="comm"):
    return [item["name"] for item in block[phase][key]]


class FlashWorkTests(unittest.TestCase):
    def test_delayed_dense_gradients_only_in_decoder(self):
        cfg = dict(global_batch_size=32)
        common = dict(dense_grad_accum=True, keep_dense_layers=40, dense_across=True)
        all_layers = workload(cfg, **common)["blocks"]
        scoped = workload(cfg, **common, dense_grad_scope="transformer")["blocks"]
        full_bytes = 4*129280*5120
        for pos in (0, -1):
            before, after = all_layers[pos], scoped[pos]
            self.assertEqual(before["gradient_bytes"], full_bytes)
            self.assertEqual(after["gradient_bytes"], full_bytes//64)
            self.assertEqual(event(before, "sync", "dense.gradients")["bytes"], full_bytes)
            self.assertEqual(event(after, "backward", "dense.gradients")["bytes"], full_bytes)
            self.assertNotIn("dense.gradients", names(after, "sync"))
            adds = [op["name"] for op in after["backward"]["ops"] if op.get("after_first_wave")]
            self.assertEqual(adds, ["dense.gradients.add_previous"])
        for block in scoped[1:-1]:
            self.assertIn("dense.gradients", names(block, "sync"))
            self.assertNotIn("dense.gradients", names(block, "backward"))
        with self.assertRaisesRegex(ValueError, "dense_grad_scope"):
            workload(dense_grad_scope="unknown")

    def test_latent_index_keys_and_concatenated_gram_slots(self):
        cfg = dict(sequence_length=1024, cp=4, ep=16)
        result = workload(cfg, index_projection="latent", engram_projection="concat",
                          recompute="full", document_lengths=[1, 1023])
        layers = result["blocks"][1:]
        def shape(index, key):
            return event(layers[index], "forward", key, "ops")["shape"]

        self.assertEqual(shape(2, "index.q"), [1, 256, 1280, 4096])
        self.assertEqual(shape(2, "index.k"), [1, 128, 512, 128])
        self.assertEqual(shape(2, "index.weights"), [1, 256, 5120, 32])
        self.assertEqual(event(layers[2], "forward", "index.keys")["bytes"], 511*128*2)
        self.assertNotIn("index.k", names(layers[24], "forward", "ops"))
        self.assertNotIn("index.keys", names(layers[24], "forward"))
        self.assertIn("index.q", names(layers[24], "forward", "ops"))
        self.assertEqual(shape(1, "engram.gate"), [1, 256, 6144, 25600])
        self.assertEqual(layers[1]["parameter_groups"]["engram"]["references"], 256*24)
        self.assertEqual(event(layers[1], "recompute", "engram.gate", "ops")["flops"],
                         2*256*6144*25600)
        self.assertEqual(event(layers[1], "backward", "engram.gate.dx", "ops")["shape"],
                         [1, 256, 25600, 6144])

    def test_expert_gate_up_combines_gemms_but_preserves_muon_partitions(self):
        opts = dict(recompute="full", optimizer="muon", expert_alignment=64)
        old = workload(**opts)["blocks"][1]
        block = workload(**opts, expert_gate_up=True)["blocks"][1]
        for field in ("parameters", "activation_bytes", "replay_bytes", "useful_microbatch_flops"):
            self.assertEqual(old[field], block[field])
        for phase, suffix in (("forward", ""), ("recompute", ""), ("backward", ".dx"),
                              ("backward", ".dw"), ("optimizer", ".muon.gram")):
            merged = event(block, phase, "expert.gate_up" + suffix, "ops")
            self.assertEqual(merged["flops"], sum(event(old, phase, "expert." + part + suffix, "ops")["flops"]
                                                  for part in ("gate", "up")))
        shape = event(block, "backward", "expert.gate_up.dx", "ops")["shape"]
        self.assertEqual(shape, [96, 8192*6, 4608, 5120])

    def test_joint_ce_mutates_logits_and_retains_distinct_gradient(self):
        m, vocab, hidden = 8192, 129280, 5120
        policy = {"loss.grad": dict(backward=dict(output="bf16")),
                  "head.output": dict(dx=dict(compute="bf16", output="fp32"),
                                      dw=dict(compute="bf16", output="fp32"))}
        block = workload(fsdp=1, output_precision="fp32", output_forward_precision="bf16",
                         precision_policy=dict(operators=policy), joint_ce=True)["blocks"][-1]
        loss = event(block, "backward", "loss.grad", "ops")
        self.assertEqual(loss["bytes"], (4 + 4 + 2)*m*vocab + 12*m)
        self.assertEqual(block["backward_workspace_bytes"], 2*m*vocab + (4 + 2)*m*hidden)
        self.assertEqual(names(block, "backward", "ops"),
                         ["loss.grad", "head.output.dx", "head.output.dx.cast.value.Cast", "head.output.dw"])
        plain = workload(fsdp=1, output_precision="fp32")["blocks"][-1]
        self.assertEqual(plain["backward_workspace_bytes"], 4*m*vocab)

    def test_window_halo_stops_at_document_boundary(self):
        owners = [i//256 for i in range(1024)]
        for lengths in ([256]*4, [255, 257, 256, 256], [1024]):
            documents = []
            start = 0
            for length in lengths:
                documents.append((start, start + length))
                start += length
            rows = window_exchange(documents, owners, 128, 1024).inverse
            expected = max(map(len, rows.values()), default=0) * 1024
            block = workload(dict(sequence_length=1024), document_lengths=lengths,
                             recompute="full")["blocks"][1]
            for phase in ("forward", "recompute", "backward"):
                self.assertEqual(sum(c["bytes"] for c in block[phase]["comm"]
                                     if c["name"].startswith("window.halo")), expected)

    def test_design_cp4_cp8(self):
        totals = []
        for cp, waves, rows, projection, residual, kv_send, weight_send in (
                (4, 1, 8192, 107374182400, 320, 24, 6075),
                (8, 2, 4096, 53687091200, 160, 56, 12150)):
            result = workload(dict(cp=cp), gradient_dtype="bf16")
            block = result["blocks"][21]  # first full-length KV source
            totals.append(result["model_flops"])
            q = event(block, "forward", "attention.q1", "ops")
            self.assertEqual(q["shape"], [1, rows, 5120, 1280])
            self.assertEqual(q["flops"], projection)
            self.assertEqual(result["pipeline_bytes"], residual*MIB)
            kv = event(block, "forward", "compressed.kv")
            self.assertEqual(kv["bytes"], 32*MIB)
            self.assertEqual(kv["bytes"] * (cp - 1) // cp * waves, kv_send*MIB)
            self.assertEqual(block["experts"]["assignments"] * waves, 49152)
            self.assertEqual(block["experts"]["rows_max"] * waves, 512)
            self.assertEqual(block["experts"]["local"], 96)
            weights = event(block, "forward", "expert.weights")
            self.assertEqual(weights["group_size"], 16)
            self.assertEqual(weights["bytes"], 6480*MIB)
            self.assertEqual(weights["bytes"] // 16, 405*MIB)
            self.assertEqual(weights["bytes"] * 15 // 16 * waves, weight_send*MIB)
        self.assertEqual(*totals)

    def test_documents_and_padding(self):
        t = dict(sequence_length=16)
        plain = workload(t, document_lengths=[5, 11])
        padded = workload(t, document_lengths=[5, 11], attention_padding=True, expert_alignment=16)
        self.assertEqual(plain["model_flops"], padded["model_flops"])
        positions = list(range(1, 6)) + list(range(1, 12))
        ratio2 = plain["blocks"][3]["attention"]
        self.assertEqual(ratio2["groups"], 7)
        self.assertEqual(ratio2["selected"], sum(i // 2 for i in positions))
        self.assertEqual(ratio2["window"], sum(positions))
        ratio1 = plain["blocks"][21]["attention"]
        self.assertEqual(ratio1["scans"], sum(8*((i+7)//8) for i in positions))
        self.assertEqual(ratio1["comparisons"], sum(positions))
        self.assertEqual(padded["blocks"][21]["attention"]["slots"], 16*(128+512))
        self.assertGreater(padded["blocks"][1]["experts"]["padded"], 4*6)

    def test_states_and_sparse_offload(self):
        plain = workload()["blocks"]
        frozen = workload(engram_trainable=False)["blocks"]
        host = workload(engram_offload="full", engram_row_comm="fp8")["blocks"]
        routed = sum(b["parameter_groups"].get("expert", {}).get("elements", 0) for b in plain)
        tables = sum(b["parameter_groups"].get("engram", {}).get("elements", 0) for b in plain)
        self.assertEqual(routed * 4, 543581798400)
        self.assertEqual(tables, 196613849600)
        for i in (2, 15):
            self.assertLess(frozen[i]["optimizer_bytes"], plain[i]["optimizer_bytes"])
            self.assertNotIn("engram.grad", names(frozen[i], "backward"))
            self.assertNotIn("engram.gate.dx", names(frozen[i], "backward", "ops"))
            self.assertEqual(host[i]["host_bytes"], sum(plain[i][k] - host[i][k]
                             for k in ("parameter_bytes", "gradient_bytes", "optimizer_bytes")))
            self.assertEqual(event(host[i], "forward", "engram.rows")["direction"], "h2d")
            self.assertEqual(event(host[i], "backward", "engram.grad.offload")["direction"], "d2h")

    def test_shared_sources_and_vpp(self):
        data = workload(dict(world_size=160, pp=10, vpp=2, cp=8, ep=16, global_batch_size=40),
                        fsdp=1, optimizer_shard=True, precision="fp8", dynamic_ep=True)
        layers = data["blocks"][1:-1]
        for i, layer in enumerate(layers):
            self.assertEqual((layer["pp_rank"], layer["vpp_rank"]), (i//2 % 10, i//20))
        self.assertEqual(names(layers[20], "forward").count("kv.send"), 9)
        self.assertEqual(names(layers[20], "forward").count("index.send"), 1)
        self.assertEqual(names(layers[20], "forward").count("candidate.send"), 9)
        self.assertEqual(event(layers[22], "backward", "kv.grad")["target_pp_rank"], 0)
        self.assertNotIn("index.grad", names(layers[22], "backward"))
        self.assertIn("expert.counts", names(layers[0], "forward"))
        self.assertIn("dense.publish", names(layers[0], "optimizer"))

    def test_vision_recompute_and_frozen_index(self):
        baseline = workload(vision_enabled=True)
        grids = [[6, 6], [3, 3]]
        visual = workload(vision_grids=grids, vision_frozen=True)
        trainable = workload(vision_grids=grids, vision_frozen=False)
        self.assertGreater(visual["model_flops"], baseline["model_flops"])
        self.assertGreater(trainable["model_flops"], visual["model_flops"])
        self.assertNotIn("vision.0.q.dw", names(visual["blocks"][0], "backward", "ops"))
        self.assertEqual(event(visual["blocks"][0], "forward", "vision.0.attention", "ops")["flops"],
                         4*1024*(36**2 + 9**2))
        full = workload(vision_enabled=True, recompute="full")
        self.assertEqual(full["model_flops"], baseline["model_flops"])
        self.assertLess(full["blocks"][3]["activation_bytes"], baseline["blocks"][3]["activation_bytes"])
        self.assertIn("expert.combine", names(full["blocks"][3], "recompute"))
        self.assertNotIn("index.scan", names(full["blocks"][3], "recompute", "ops"))
        uncached = workload(recompute="full", index_cache=False)
        self.assertIn("index.scan", names(uncached["blocks"][3], "recompute", "ops"))

    def test_muon_and_communication_format(self):
        codec = dict(format="e2m1", group=32, scale_dtype="ue8m0")
        policy = {"operators": {"expert.weights": {phase: dict(communication=codec)
                                                     for phase in ("forward", "backward")}}}
        opts = dict(optimizer="muon", muon_steps=10, expert_weight_comm="fp4", precision_policy=policy)
        first = workload(**opts)["blocks"][1]
        gram = event(first, "optimizer", "expert.gate.muon.gram", "ops")
        self.assertEqual(gram["flops"], 2*2304*2304*5120*10*96//16)
        packet = 1620*MIB + 96*3*5120*2304//32
        self.assertEqual(event(first, "forward", "expert.weights")["bytes"], packet)
        self.assertEqual(event(first, "forward", "expert.gate", "ops")["dtype"], "bf16")
        self.assertEqual(event(first, "backward", "expert.weights.receive.Dequantize", "ops")["timing"],
                         "before")
        result = workload(**opts, keep_dense_layers=40, dense_across=True, dense_grad_accum=True,
                          expert_packet_cache_bytes=packet)
        tail = result["blocks"][-2]
        self.assertIn("dense.weights", names(tail, "setup"))
        self.assertIn("dense.gradients", names(tail, "sync"))
        self.assertNotIn("expert.weights", names(tail, "backward"))
        self.assertIn("expert.weights", names(result["blocks"][-3], "backward"))

    def test_dispatch_dependencies(self):
        block = workload(recompute="full")["blocks"][1]
        for phase in ("forward", "recompute"):
            ops = names(block, phase, "ops")
            self.assertEqual(event(block, phase, "expert.dispatch")["before_op"], ops.index("expert.gate"))
            self.assertEqual(event(block, phase, "expert.combine")["before_op"], ops.index("expert.combine"))
        backward = names(block, "backward", "ops")
        self.assertLessEqual(event(block, "backward", "expert.combine.grad")["before_op"],
                             backward.index("expert.down.dw"))
        self.assertGreater(event(block, "backward", "expert.dispatch.grad")["before_op"],
                           backward.index("expert.gate.dx"))

    def test_destination_coalescing_and_reverse(self):
        t = dict(ep=16, sequence_length=4096)
        direct = workload(t, recompute="full")["blocks"][1]
        rank = workload(t, ep_protocol="rank")["blocks"][1]
        hierarchy = workload(t, ep_protocol="node", recompute="full")["blocks"][1]
        self.assertLess(event(rank, "forward", "expert.dispatch")["bytes"],
                        event(direct, "forward", "expert.dispatch")["bytes"])
        send = event(hierarchy, "forward", "expert.combine.node")
        self.assertEqual((send["group_size"], send["stride"]), (2, 8))
        # A destination node owns half of the experts. The miss probability
        # decreases from 1/2 at every draw without replacement.
        self.assertGreater(send["bytes"], 1024*2*5120*2 * 63//64)
        self.assertLessEqual(send["bytes"], 1024*2*5120*2)
        self.assertEqual(send["bytes"], event(hierarchy, "backward", "expert.combine.grad.node")["bytes"])
        self.assertEqual(send["bytes"], event(hierarchy, "recompute", "expert.combine.node")["bytes"])
        self.assertEqual(direct["useful_microbatch_flops"], hierarchy["useful_microbatch_flops"])
        self.assertEqual([n for n in names(hierarchy, "backward") if n.startswith("expert.combine")],
                         ["expert.combine.grad.node", "expert.combine.grad.local"])

    def test_gradient_layout_and_projection_precision(self):
        plain = workload()
        mixed = workload(expert_grad_accum=True, expert_gradient_comm="bf16",
                         output_forward_precision="bf16", output_precision="fp32", router_precision="fp32")
        first = mixed["blocks"][1]
        original = plain["blocks"][1]
        self.assertEqual(event(first, "sync", "expert.gradients")["bytes"] * 2,
                         event(original, "backward", "expert.gradients")["bytes"])
        self.assertGreater(first["gradient_bytes"], original["gradient_bytes"])
        self.assertEqual(event(first, "forward", "router", "ops")["dtype"], "fp32")
        head = mixed["blocks"][-1]
        self.assertEqual(event(head, "forward", "head.output", "ops")["dtype"], "bf16")
        self.assertEqual(event(head, "backward", "head.output.dw", "ops")["dtype"], "fp32")
        self.assertEqual(head["activation_bytes"] - plain["blocks"][-1]["activation_bytes"],
                         8192*129280*2)

    def test_forward_workspace_excludes_gradients_and_replay(self):
        full = workload(recompute="full", optimizer="muon", vision_enabled=True)["blocks"]
        block = full[1]
        self.assertGreater(block["backward_workspace_bytes"], block["forward_workspace_bytes"])
        self.assertGreater(block["optimizer_workspace_bytes"], 0)
        self.assertEqual(event(full[0], "forward", "dense.weights")["bytes"], 5120*129280*2)
        self.assertEqual(block["prefetch_bytes"], sum(v["elements"] * 2
                         for v in block["parameter_groups"].values()))

    def test_reject_invalid_model(self):
        for options in (dict(muon_steps=0), dict(document_lengths=[8]), dict(vision_grids=[[5, 6]]),
                        dict(fsdp=3), dict(precision="fp4"), dict(precision_policy={"bad": {}}),
                        dict(expert_fsdp=True), dict(unknown=True), dict(engram_shards=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                workload(**options)

    def test_local_head_rows_and_empty_shard(self):
        full = workload()["blocks"][-1]
        chosen = workload(head_rows=11)["blocks"][-1]
        empty = workload(head_rows=0)["blocks"][-1]
        for block, n in ((full, 8192), (chosen, 11), (empty, 1)):
            matmul = event(block, "forward", "head.output", "ops")
            self.assertEqual(matmul["shape"], [1, n, 5120, 129280])
            self.assertEqual(matmul["flops"], 2*n*5120*129280)
            self.assertEqual(event(block, "backward", "loss.grad", "ops")["shape"], [n, 129280])
        self.assertIn("head.select", names(chosen, "forward", "ops"))
        self.assertEqual(empty["useful_microbatch_flops"], 0)
        self.assertEqual(chosen["useful_microbatch_flops"], 6*11*5120*129280*4)
        self.assertLess(chosen["activation_bytes"], full["activation_bytes"])
        with self.assertRaises(ValueError):
            workload(head_rows=8193)

    def test_cp_sharded_vision_aggregate(self):
        local = dict(patches=45, merged_rows=5)
        policy = dict(operators={"vision.features": dict(forward=dict(communication="fp32"))})
        partial = workload(vision_local=local, vision_total_rows=21, precision_policy=policy)
        self.assertTrue(any("Partial vision workload" in s for s in partial["warnings"]))
        block = partial["blocks"][0]
        self.assertEqual(event(block, "forward", "vision.0.attention", "ops")["flops"], 0)
        self.assertEqual(event(block, "forward", "vision.project", "ops")["shape"], [1, 5, 1024, 5120])
        self.assertEqual(names(block, "forward").count("vision.features"), 1)
        comm = event(block, "forward", "vision.features")
        self.assertEqual((comm["collective"], comm["group_size"], comm["bytes"]),
                         ("all_reduce", 4, 21*5120*4))
        exact = workload(vision_local=dict(local, attention_pairs=36**2 + 9**2), vision_total_rows=21)
        delta = 4*1024*(36**2 + 9**2)
        self.assertEqual(event(exact["blocks"][0], "forward", "vision.0.attention", "ops")["flops"], delta)
        self.assertEqual(exact["model_flops"] - partial["model_flops"], 32*4*16*delta)
        empty = workload(vision_local=dict(patches=0, merged_rows=0), vision_total_rows=21)
        self.assertIn("vision.features", names(empty["blocks"][0], "forward"))
        with self.assertRaises(ValueError):
            workload(vision_local=local, vision_total_rows=4)
        with self.assertRaises(ValueError):
            workload(vision_local=local, vision_total_rows=21, vision_grids=[[6, 6]])

    def test_trainable_vision_group_work(self):
        local = dict(patches=45, merged_rows=5, attention_pairs=1377)

        def vision(total, shard=local):
            return workload(vision_local=shard, vision_total_rows=total, vision_frozen=False)

        full = vision(21)
        self.assertEqual(full["model_flops"] - vision(20)["model_flops"], 6*1024*5120*16)
        for result in (full, vision(21, dict(patches=0, merged_rows=0))):
            block = result["blocks"][0]
            grad = event(block, "backward", "vision.features.grad")
            self.assertEqual((grad["collective"], grad["bytes"]), ("all_reduce", 21*5120*2))
        inactive = workload(vision_enabled=True, vision_frozen=False)["blocks"][0]
        baseline = workload()["blocks"][0]
        self.assertGreater(inactive["optimizer_bytes"], baseline["optimizer_bytes"])
        for phase in ("backward", "optimizer"):
            self.assertEqual(inactive[phase], baseline[phase])
