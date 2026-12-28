"""Semantic regression of counted workloads, independent of the event clock."""
from functools import lru_cache, partial
from itertools import accumulate

from costmodel.common.contracts import freeze
from costmodel.model.model import ModelAnalyzer
from costmodel.model.workload import packed_task
from costmodel.planning.patterns import dispatch, window_exchange
from tests import FieldChecks

MIB = 2**20
ANALYZER = ModelAnalyzer()
bundle = lru_cache(maxsize=3)(partial(ANALYZER.load, loss="cross_entropy"))


def workload(training=None, **options):
    train = dict(framework="titan", world_size=64, sequence_length=32768, global_batch_size=16, cp=4, ep=4)
    train.update(training or {})
    task, _ = packed_task(dict(training=train, model=options, hardware={"gpu": "H200"}))
    return ANALYZER.bind(bundle(freeze(task["model"])), freeze(task), task["load"]).metadata


def records(meta, layer, phase):
    field, value = ("replay", True) if phase == "recompute" else ("phase", phase)
    for key, region in meta["placement"].items():
        if region["layer"] == layer and region[field] == value:
            cost = meta["precision"].get(key, {})
            yield key, cost.get("recompute", cost) if phase == "recompute" else cost


def moves(meta, layer, phase):
    return [move for key, _ in records(meta, layer, phase) for move in meta["transfers"].get(key, ())
            if phase != "recompute" or move.get("replay", True)]


def move(meta, layer, phase, name):
    return next(x for x in moves(meta, layer, phase) if x["name"] == name)


def audit(meta, layer, name, phase="forward"):
    region = "backward" if phase in ("dx", "dw") else phase
    for _, cost in records(meta, layer, region):
        for row in (cost.get("audit"), *cost.get("messages", ()), *cost.get("matrices", ())):
            if row and (row["name"], row["phase"]) == (name, phase):
                return row
    raise AssertionError((layer, name, phase))


class CountedTests(FieldChecks):
    def test_route_hotspot_retains_all_gradient_slots(self):
        slots = ((0, 0, 0, 5, 1), (0, 1, 0, 6, 1), (1, 0, 0, 5, 1), (2, 0, 1, 0, 0))
        pattern = dispatch((0, 1), slots, 8, weighted="destination", fanout=True)
        self.assertFields(pattern.statistics, rows={0: 1, 1: 3}, peak=1.5)
        self.assertEqual(len(pattern.inverse), 4)
        matrices = {r.purpose: r.matrix for r in pattern.requests}
        self.assertEqual(matrices["dispatch"], {(0, 1): 16, (1, 0): 8})
        for forward, reverse in (("dispatch", "dx"), ("z", "dz"), ("gates", "dg")):
            self.assertEqual(matrices[reverse], {(j, i): n for (i, j), n in matrices[forward].items()})

    def test_delayed_dense_gradients_only_in_decoder(self):
        opts = dict(dense_grad_accum=True, keep_dense_layers=40, dense_across=True)
        common = workload(dict(global_batch_size=32), **opts)
        limited = workload(dict(global_batch_size=32), dense_grad_scope="transformer", **opts)
        for layer in (-1, 40):
            self.assertEqual(common["storage"][layer]["gradient_bytes"], 4*129280*5120)
            self.assertEqual(limited["storage"][layer]["gradient_bytes"], 4*129280*5120//64)
            self.assertEqual(move(common, layer, "sync", "dense.gradients")["bytes"],
                             move(limited, layer, "backward", "dense.gradients")["bytes"])
        self.assertTrue(all(move(limited, i, "sync", "dense.gradients") for i in range(40)))
        self.assertRaises(ValueError, workload, dense_grad_scope="unknown")

    def test_latent_index_keys_and_concatenated_gram_slots(self):
        meta = workload(dict(sequence_length=1024, ep=16), index_projection="latent",
                        engram_projection="concat", recompute="full", document_lengths=[1, 1023])
        for name, shape in (("index.q",(1280,4096)), ("index.k",(512,128)), ("index.weights",(5120,32))):
            self.assertEqual(audit(meta, 2, name)["inputs"]["w"]["shape"], shape)
        self.assertEqual(move(meta, 2, "forward", "index.keys")["bytes"], 511*128*2)
        self.assertFalse(any(t["name"] == "index.keys" for t in moves(meta, 24, "forward")))
        self.assertEqual(meta["refs.1"], 256*24)
        for phase in ("forward", "recompute", "dx"):
            self.assertEqual(audit(meta, 1, "engram.gate", phase)["flops"], 2*256*6144*25600)

    def test_expert_gate_up_combines_gemms_but_preserves_muon_partitions(self):
        opts = dict(recompute="full", optimizer="muon", expert_alignment=64)
        plain, fused = workload(**opts), workload(**opts, expert_gate_up=True)
        self.assertEqual(plain["effective_flops"], fused["effective_flops"])
        for phase in ("forward", "recompute", "dx", "dw"):
            pair = sum(audit(plain, 0, "expert."+name, phase)["flops"] for name in ("gate", "up"))
            self.assertEqual(audit(fused, 0, "expert.gate_up", phase)["flops"], pair)
        for name in ("gate", "up"):
            self.assertEqual(audit(plain,0,f"expert.{name}.muon.gram","optimizer")["flops"],
                             audit(fused,0,f"expert.{name}.muon.gram","optimizer")["flops"])

    def test_joint_ce_mutates_logits_and_retains_distinct_gradient(self):
        opts = dict(fsdp=1, output_precision="fp32", output_forward_precision="bf16",
                    precision_policy=dict(operators={"loss.grad": dict(backward=dict(output="bf16")),
                        "head.output": dict(dx=dict(compute="bf16",output="fp32"))}))
        plain, joint = workload(**opts), workload(**opts, joint_ce=True)
        grad = audit(joint,40,"loss.grad","backward")
        self.assertEqual(grad["bytes"] - audit(plain,40,"loss.grad","backward")["bytes"], 4*8192*129280)
        self.assertEqual(grad["output"], "bf16")
        self.assertGreaterEqual(joint["storage"][40]["backward_workspace_bytes"], 2*8192*129280)
        self.assertEqual(audit(joint,40,"head.output","dx")["output"], "fp32")

    def test_window_halo_stops_at_document_boundary(self):
        for lengths in ([256]*4, [255,257,256,256], [1024]):
            ends = list(accumulate(lengths, initial=0))
            documents = zip(ends, ends[1:])
            rows = window_exchange(documents, [i//256 for i in range(1024)], 128, 1024).inverse
            meta = workload(dict(sequence_length=1024), document_lengths=lengths, recompute="full")
            for phase in ("forward", "recompute", "backward"):
                self.assertEqual(sum(c["bytes"] for c in moves(meta,0,phase) if c["name"].startswith("window.halo")),
                                 max(map(len, rows.values()), default=0)*1024)

    def test_design_cp4_cp8(self):
        totals = []
        for cp in (4,8):
            meta = workload(dict(cp=cp), gradient_dtype="bf16")
            waves = cp//4
            totals.append(meta["effective_flops"])
            self.assertEqual(audit(meta,20,"attention.q1")["flops"], 107374182400//waves)
            self.assertEqual(meta["pipeline_bytes"], 320*MIB//waves)
            self.assertEqual(move(meta,20,"forward","compressed.kv")["bytes"], 32*MIB)
            self.assertEqual(meta["experts"]["assignments"]*waves,49152)
            self.assertEqual(meta["experts"]["rows_max"]*waves,512)
            self.assertFields(move(meta, 20, "forward", "expert.weights"), group_size=16, bytes=6480*MIB)
        self.assertEqual(*totals)

    def test_documents_and_padding(self):
        opts = dict(document_lengths=[5,11])
        a = workload(dict(sequence_length=16), **opts)
        b = workload(dict(sequence_length=16), **opts, attention_padding=True, expert_alignment=16)
        self.assertEqual(a["effective_flops"], b["effective_flops"])
        positions = [*range(1,6), *range(1,12)]
        self.assertEqual(a["global_groups.2"],7)
        self.assertEqual(a["attention"][2]["window"],sum(positions))
        self.assertEqual(a["attention.2.selected"],(sum(i//2 for i in positions)+3)//4)
        self.assertEqual(a["attention.20.scan"],sum(8*((i+7)//8) for i in positions)//4)
        self.assertEqual(a["attention.20.comparisons"],(sum(positions)+3)//4)
        self.assertEqual(b["attention"][1]["slots"],16*(128+512))
        self.assertGreater(b["experts"]["padded"],24)

    def test_states_and_sparse_offload(self):
        base = workload()
        frozen = workload(engram_trainable=False)
        host = workload(engram_offload="full", engram_row_comm="fp8")
        for group, count in (("expert",543581798400//4),("engram",196613849600)):
            elements = sum(v["parameter_groups"].get(group, {}).get("elements", 0) for v in base["storage"].values())
            self.assertEqual(elements, count)
        for layer in (1,14):
            self.assertLess(frozen["storage"][layer]["optimizer_bytes"],base["storage"][layer]["optimizer_bytes"])
            self.assertFalse(any(c["name"]=="engram.grad" for c in moves(frozen,layer,"backward")))
            self.assertEqual(host["storage"][layer]["host_bytes"], sum(base["storage"][layer][k] -
                host["storage"][layer][k] for k in ("parameter_bytes","gradient_bytes","optimizer_bytes")))
            self.assertEqual(move(host,layer,"forward","engram.rows")["direction"], "H2D")
            self.assertEqual(move(host,layer,"backward","engram.grad.offload")["direction"], "D2H")

    def test_shared_sources_and_vpp(self):
        meta = workload(dict(world_size=160, pp=10, vpp=2, cp=8, ep=16, global_batch_size=40),
                        fsdp=1, optimizer_shard=True, precision="fp8", dynamic_ep=True)
        for item in meta["placement"].values():
            layer = min(39,max(0,item["layer"]))
            self.assertEqual((item["pp"],item["vpp"]), (layer//2%10,layer//20))
        names = [c["name"] for c in moves(meta,20,"forward")]
        for kind, n in (("kv",9),("candidate",9),("index",1)):
            self.assertEqual(names.count(kind+".send"),n)
        self.assertEqual(move(meta,22,"backward","kv.grad")["target_pp_rank"],0)
        self.assertFalse(any(m["name"]=="index.grad" for m in moves(meta,22,"backward")))
        self.assertTrue(move(meta,0,"forward","expert.counts"))
        self.assertTrue(move(meta,0,"optimizer","dense.publish"))

    def test_vision_recompute_and_frozen_index(self):
        grids = [[6,6],[3,3]]
        inactive = workload(vision_enabled=True)
        visual = workload(vision_grids=grids)
        trainable = workload(vision_grids=grids, vision_frozen=False)
        self.assertLess(inactive["effective_flops"],visual["effective_flops"])
        self.assertLess(visual["effective_flops"],trainable["effective_flops"])
        self.assertEqual(audit(visual,-1,"vision.0.attention")["flops"], 4*1024*(36**2+9**2))
        full = workload(recompute="full")
        self.assertLess(full["storage"][2]["activation_bytes"],inactive["storage"][2]["activation_bytes"])
        self.assertTrue(move(full,0,"recompute","expert.combine"))
        self.assertRaises(AssertionError, audit, full, 2, "index.scan", "recompute")
        self.assertTrue(audit(workload(recompute="full",index_cache=False),2,"index.scan","recompute"))

    def test_muon_and_communication_format(self):
        codec = dict(format="e2m1",group=32,scale_dtype="ue8m0")
        rules = {phase:dict(communication=codec) for phase in ("forward","backward")}
        opts = dict(optimizer="muon",muon_steps=10,expert_weight_comm="fp4",
                    precision_policy=dict(operators={"expert.weights":rules}))
        meta = workload(**opts)
        self.assertEqual(audit(meta,0,"expert.gate.muon.gram","optimizer")["flops"],2*2304*2304*5120*10*96//16)
        packet = 1620*MIB + 96*3*5120*2304//32
        self.assertEqual(move(meta,0,"forward","expert.weights")["bytes"],packet)
        self.assertEqual(move(meta,0,"backward","expert.weights")["after"][-1]["conversion"],"Dequantize")
        tail = workload(**opts,keep_dense_layers=40,dense_across=True,dense_grad_accum=True,
                        expert_packet_cache_bytes=packet)
        self.assertTrue(move(tail,39,"setup","dense.weights"))
        self.assertTrue(move(tail,39,"sync","dense.gradients"))
        self.assertFalse(any(x["name"]=="expert.weights" for x in moves(tail,39,"backward")))
        self.assertTrue(move(tail,38,"backward","expert.weights"))

    def test_dispatch_dependencies(self):
        meta = workload(recompute="full")
        for phase in ("forward","recompute"):
            dispatch = move(meta,0,phase,"expert.dispatch")
            combine = move(meta,0,phase,"expert.combine")
            self.assertEqual((dispatch["timing"],combine["timing"]),("after","before"))
        self.assertTrue(move(meta,0,"backward","expert.combine.grad"))
        self.assertTrue(move(meta,0,"backward","expert.dispatch.grad"))

    def test_destination_coalescing_and_reverse(self):
        train = dict(ep=16,sequence_length=4096)
        plain = workload(train,recompute="full")
        coalesced = workload(train,ep_protocol="rank")
        node = workload(train,ep_protocol="node",recompute="full")
        self.assertLess(move(coalesced,0,"forward","expert.dispatch")["bytes"],
                        move(plain,0,"forward","expert.dispatch")["bytes"])
        send = move(node,0,"forward","expert.combine.node")
        self.assertEqual((send["group_size"],send["stride"]),(2,8))
        self.assertGreater(send["bytes"],1024*2*5120*2*63//64)
        self.assertLessEqual(send["bytes"],1024*2*5120*2)
        self.assertEqual(send["bytes"],move(node,0,"backward","expert.combine.grad.node")["bytes"])
        self.assertEqual(send["bytes"],move(node,0,"recompute","expert.combine.node")["bytes"])
        self.assertEqual(plain["effective_flops"],node["effective_flops"])
        self.assertEqual([m["name"] for m in moves(node,0,"backward") if m["name"].startswith("expert.combine")],
                         ["expert.combine.grad.node","expert.combine.grad.local"])

    def test_gradient_layout_and_projection_precision(self):
        plain = workload()
        mixed = workload(expert_grad_accum=True,expert_gradient_comm="bf16",output_forward_precision="bf16",
                         output_precision="fp32",router_precision="fp32")
        self.assertEqual(move(mixed,0,"sync","expert.gradients")["bytes"]*2,
                         move(plain,0,"backward","expert.gradients")["bytes"])
        self.assertGreater(mixed["storage"][0]["gradient_bytes"],plain["storage"][0]["gradient_bytes"])
        self.assertEqual(audit(mixed,0,"router")["compute"],"fp32")
        self.assertEqual(audit(mixed,40,"head.output")["compute"],"bf16")
        self.assertEqual(audit(mixed,40,"head.output","dw")["compute"],"fp32")
        self.assertEqual(mixed["storage"][40]["activation_bytes"]-plain["storage"][40]["activation_bytes"],
                         8192*129280*2)

    def test_forward_workspace_excludes_gradients_and_replay(self):
        meta = workload(recompute="full",optimizer="muon",vision_enabled=True)
        mem = meta["storage"][0]
        self.assertGreater(mem["backward_workspace_bytes"],mem["forward_workspace_bytes"])
        self.assertGreater(mem["optimizer_workspace_bytes"],0)
        self.assertEqual(move(meta,-1,"forward","dense.weights")["bytes"],5120*129280*2)
        self.assertEqual(mem["prefetch_bytes"],sum(v["elements"]*2 for v in mem["parameter_groups"].values()))

    def test_reject_invalid_model(self):
        for options in (dict(muon_steps=0),dict(document_lengths=[8]),dict(vision_grids=[[5,6]]),
                        dict(fsdp=3),dict(precision="fp4"),dict(precision_policy={"bad":{}}),
                        dict(expert_fsdp=True),dict(unknown=True),dict(engram_shards=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                workload(**options)
        packed = dict(microbatches=1, positions_per_dp=32, microbatch_cp=[1])
        with self.assertRaisesRegex(ValueError, "packed microbatch"):
            workload(dict(sequence_length=128, cp=2, packed=packed), vision_grids=[[24, 24]])

    def test_local_head_rows_and_empty_shard(self):
        for rows in (8192,11,0):
            meta = workload(head_rows=rows)
            self.assertEqual(audit(meta,40,"head.output")["flops"],2*rows*5120*129280)
            self.assertEqual(audit(meta,40,"loss.grad","backward")["output_shape"],(rows,129280))
        self.assertRaises(ValueError, workload, head_rows=8193)

    def test_cp_sharded_vision_aggregate(self):
        local = dict(patches=45,merged_rows=5)
        policy = dict(operators={"vision.features":dict(forward=dict(communication="fp32"))})
        partial = workload(vision_local=local,vision_total_rows=21,precision_policy=policy)
        self.assertEqual(audit(partial,-1,"vision.0.attention")["flops"],0)
        self.assertEqual(audit(partial,-1,"vision.project")["output_shape"],(5,5120))
        comm = move(partial,-1,"forward","vision.features")
        self.assertEqual((comm["collective"],comm["group_size"],comm["bytes"]),("all_reduce",4,21*5120*4))
        exact = workload(vision_local=dict(local,attention_pairs=1377),vision_total_rows=21)
        self.assertEqual(exact["effective_flops"]-partial["effective_flops"],32*4*16*4*1024*1377)
        self.assertRaises(ValueError, workload, vision_local=local, vision_total_rows=4)
        self.assertRaises(ValueError, workload, vision_local=local, vision_total_rows=21, vision_grids=[[6, 6]])

    def test_trainable_vision_group_work(self):
        local = dict(patches=45,merged_rows=5,attention_pairs=1377)
        full = workload(vision_local=local,vision_total_rows=21,vision_frozen=False)
        other = workload(vision_local=local,vision_total_rows=20,vision_frozen=False)
        self.assertEqual(full["effective_flops"]-other["effective_flops"],6*1024*5120*16)
        empty = workload(vision_local=dict(patches=0,merged_rows=0),vision_total_rows=21,vision_frozen=False)
        for meta in (full, empty):
            grad = move(meta,-1,"backward","vision.features.grad")
            self.assertEqual((grad["collective"],grad["bytes"]),("all_reduce",21*5120*2))
        inactive = workload(vision_enabled=True,vision_frozen=False)
        base = workload()
        self.assertGreater(inactive["storage"][-1]["optimizer_bytes"],base["storage"][-1]["optimizer_bytes"])
        self.assertEqual(len(list(records(inactive,-1,"optimizer"))),len(list(records(base,-1,"optimizer"))))
