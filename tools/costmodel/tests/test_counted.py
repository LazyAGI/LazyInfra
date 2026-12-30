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
    def test_routed_activation_is_weighted_before_down(self):
        graph = bundle(freeze(dict(kind="flash", dual_mhc=True))).graph
        scale = next(node for node in graph.calls if node.op == "RouteScale")
        total = next(node for node in graph.calls if node.op == "RouteSum")
        down = graph.calls[total.inputs["x"].value_id.node.index]
        self.assertEqual(down.inputs["x"].value_id, scale.outputs["y"].value_id)
        grad = next(node for node in graph.calls if node.op == "GateGrad" and node.forward == scale.id)
        self.assertEqual(grad.inputs["x"].value_id, scale.inputs["x"].value_id)
        self.assertEqual(grad.inputs["x"].spec.shape[-1], 2304)
        self.assertIsNone(total.inputs.get("gates"))

    def test_rank_head_rows_match_independently_priced_loss_and_gemms(self):
        options = dict(joint_ce=True, head_chunk_rows=64, fsdp=4, output_precision="fp32",
                       output_forward_precision="fp32", gradient_dtype="fp32")
        train = dict(sequence_length=1024)
        meta = workload(train, head_source_rows=[150, 245, 122, 182, 155, 147, 148, 160]*8, **options)
        reference = workload(train, head_source_rows=[153]*64, **options)
        self.assertEqual(meta["head_balance"]["targets"][:8], (175, 175, 175, 174, 153, 153, 152, 152))
        for phase in ("forward", "backward"):
            for (_, lane), (_, exact) in zip(records(meta, 40, phase), records(reference, 40, phase), strict=True):
                if lane["audit"]["name"] not in ("head.output", "loss.grad", "loss.cross_entropy"):
                    continue
                for op, expected in zip(lane["ops"], exact["ops"], strict=True):
                    member = op.get("member_work")
                    actual = member[4][:2] if member else (op["flops"], op["bytes"])
                    self.assertEqual(actual, (expected["flops"], expected["bytes"]))
        self.assertEqual(move(meta, 40, "forward", "head.hidden")["row_width"], 4*5120)

    def test_streamed_vocabulary_saves_both_adjoints_and_masks_short_members(self):
        from costmodel.planning.vocabulary import member_costs

        kernels = dict(forward=[128, 128, 16], dx=[128, 256, 32], dw=[256, 128, 32],
                       forward_threads=128, scan_nonfinite=True)
        adjoint = dict(compute="bf16x9", output="fp32")
        options = dict(joint_ce=True, head_chunk_rows=64, ce_chunk_rows=64, fsdp=4,
                       gradient_dtype="fp32", output_forward_precision="fp32", output_precision="fp32",
                       precision_policy={"operators": {"head.output": dict(dx=adjoint, dw=adjoint)}},
                       streamed_vocabulary=kernels)
        counts = [150, 245, 122, 182, 24, 47, 48, 60] * 8
        meta = workload(dict(sequence_length=1024), head_source_rows=counts, **options)
        prices = {r["audit"]["name"]: r for _, r in records(meta, 40, "forward") if r.get("audit")}
        self.assertEqual([o["conversion"] for o in prices["head.output"]["ops"]], ["Cast"])
        program = prices["loss.cross_entropy"]
        self.assertEqual(program["ops"][program["gradient_index"]]["direction"], "dw")
        hidden, vocab = 5120, 129280
        weights = 4 * hidden * vocab
        for member, counts in ((0, [64, 64, 47]), (4, [45]), (7, [44])):
            price = member_costs(program, member, 8, False)
            self.assertEqual(price["material_bytes"], 4 * sum(counts) * hidden)
            products = [o for o in price["ops"] if o.get("gemm") and o["flops"]]
            self.assertEqual([o["direction"] for o in products], ["forward", "dx", "dw"] * len(counts))
            for i, rows in enumerate(counts):
                forward, dx, dw = products[3*i:3*i+3]
                self.assertEqual(forward["shape"], (rows, vocab))
                self.assertEqual(dx["shape"], (rows, hidden))
                self.assertEqual(dw["scan_bytes"], 4 * rows * (hidden + vocab))
                self.assertEqual(dw["useful_flops"], 2 * rows * hidden * vocab)
                self.assertEqual(forward["bytes"], weights + 4 * rows * (hidden + vocab))
                self.assertEqual(forward["flops"], 2 * 128 * vocab * hidden)
                self.assertEqual(forward["gemm_grid"], ((1, vocab//128, 128, forward["flops"]),))
                self.assertEqual(dx["bytes"], 2 * (weights + 4 * rows * vocab) + 4 * rows * hidden)
                self.assertEqual(dw["bytes"], 8 * rows * (vocab + hidden) + weights)
                self.assertEqual(dx["flops"], 9 * 2 * 128 * vocab * hidden)
                self.assertEqual(dw["flops"], 9 * 2 * ((rows+31)//32 * 32) * vocab * hidden)
            self.assertEqual(sum(o["bytes"] for o in price["ops"] if o["name"].endswith("chunk_sum")),
                             3 * weights * (len(counts)-1))
            self.assertFalse(any(o.get("conversion") == "SplitBF16" for o in price["ops"]))
        with self.assertRaises(ValueError):
            workload(**dict(options, streamed_vocabulary=dict(kernels, forward_threads=0)))

    def test_local_projection_retains_rank_skew_and_an_ignored_row(self):
        train = dict(sequence_length=1024)
        counts = [0, 17, 23, 256]*16
        meta = workload(train, head_source_rows=counts, redistribute_head=False, output_precision="fp32")
        self.assertEqual(meta["head_balance"]["targets"], (1, 17, 23, 256)*16)
        self.assertFalse(any(meta["head_balance"]["peers"]))
        packets = moves(meta, 40, "forward") + moves(meta, 40, "backward")
        self.assertFalse(any(op["name"] in ("head.counts", "head.hidden", "head.restore") for op in packets))
        for phase in ("forward", "backward"):
            for _, price in records(meta, 40, phase):
                if price["audit"]["name"] == "head.output":
                    work = price["ops"][price["compute_index"]]["member_work"]
                    self.assertEqual([item[0] for item in work[:4]],
                                     [2*r*129280*5120 for r in (1, 17, 23, 256)])

    def test_unfused_loss_distinguishes_saved_scores_and_tiled_nll_gradient(self):
        from costmodel.planning.vocabulary import member_costs
        meta = workload(dict(sequence_length=1024), head_source_rows=[0, 96, 128, 191]*16,
                        redistribute_head=False, output_precision="fp32", ce_chunk_rows=64)
        row = 4*129280
        for phase, name in (("forward", "loss.cross_entropy"), ("backward", "loss.grad")):
            price = next(p for _, p in records(meta, 40, phase) if p["audit"]["name"] == name)
            forward = phase == "forward"
            for member, rows in enumerate((1, 96, 128, 191)):
                local = member_costs(price, member, 64, False)
                self.assertEqual(local["spans"][0][1], (rows if forward else min(rows, 64))*row)
                scans = [x for x in local["ops"] if x["name"] == name and x["bytes"]]
                self.assertEqual(len(scans), (rows+63)//64)
                self.assertEqual(sum(x["l2_bytes"] for x in scans), 4*rows*row)
                if not forward:
                    self.assertEqual(local["material_bytes"], rows*row)
                    clear = sum(op["bytes"] for op in local["ops"] if op["name"] == "loss.clear")
                    self.assertEqual(clear, rows*row)

    def test_softmax_reuses_small_rows_and_rescans_oversized_working_sets(self):
        from costmodel.planning.vocabulary import _log_softmax
        size = 16*4*32768
        for forward in (True, False):
            hit = _log_softmax(16, 32768, (32, size), forward)
            miss = _log_softmax(16, 32768, (32, size-1), forward)
            self.assertEqual(hit["bytes"], (2 if forward else 3)*size)
            self.assertEqual(hit["l2_bytes"], miss["l2_bytes"])
            self.assertEqual(miss["bytes"], 4*size)

    def test_dense_owners_keep_blocks_and_return_the_original_shards(self):
        from costmodel.model.graph import NodeId
        from costmodel.planning.dense_update import dense_packet
        from costmodel.planning.vocabulary import member_costs
        keys = [NodeId(i) for i in range(3)]
        items = [(keys[0], "wide", (11, 9)), (keys[1], "narrow", (3, 2)), (keys[2], "groups", (3, 6, 2))]
        policy = dict(fsdp=4, muon_steps=2, dense_muon_owners={"wide": dict(blocks=3, compute="bf16x9")})
        prices = {}
        anchor = dense_packet(prices, items, policy, 8, 2, 4)
        price = prices[anchor]
        self.assertEqual(price["audit"]["elements"], 141)
        self.assertEqual(price["audit"]["owned"], [[0], [2], [1], []])
        for i in range(4):
            ops = member_costs(price, i, 4, True)["ops"]
            send, recv = [o["endpoint_bytes"] for o in ops if o.get("member_links") is None and "endpoint_bytes" in o]
            self.assertEqual(recv, (send[1], send[0], send[3], send[2], send[4]))
            self.assertEqual(send[1]+send[3]+send[4], 4*[99, 36, 6, 0][i])
            gram = [o for o in ops if o["name"]=="dense.muon.gram"]
            self.assertEqual(len(gram), 2)
            self.assertEqual(gram[0]["flops"], 2*3*3*11*3*9 if not i else 0)
            self.assertEqual(gram[0]["vector_flops"], [0, 2*2*2*6*3, 2*2*2*3, 0][i])

    def test_owner_packets_preserve_expert_projections_and_wire_formats(self):
        from costmodel.model.graph import NodeId
        from costmodel.planning.expert_update import expert_packets
        banks = {(0, layer, "gate_up"): [(NodeId(2*layer+i), role, (12, 5, 7))
                                        for i, role in enumerate(("gate", "up"))] for layer in range(5)}
        prices = {}
        expert_packets(prices, banks, width=4, owners=3, stride=2, iterations=3, grad_width=4)
        full, tail = prices[NodeId(0)], prices[NodeId(8)]
        self.assertEqual(tail["packet_after"], NodeId(0))
        self.assertEqual(sum("fused_into" in p for p in prices.values()), 8)
        self.assertEqual([p["audit"]["matrices"] for p in (full, tail)], [32, 8])
        for packet in (full, tail):
            amount = packet["audit"]["elements"]
            self.assertEqual([op["bytes"] for op in packet["ops"] if "collective" in op], [4*amount, 2*amount])
            work = sum(op["flops"] for op in packet["ops"] if op.get("dtype") == "bf16")
            self.assertEqual(work, packet["audit"]["matrices"]*3*2*5*5*(7+5+7))

    def test_owner_pipeline_orders_both_directions_and_joins_before_apply(self):
        from costmodel.model.graph import NodeId
        from costmodel.planning.expert_update import expert_packets, pipeline_update

        banks = {(0, i, "down"): [(NodeId(i), "down", (6, 5, 7))] for i in range(7)}
        prices = {}
        expert_packets(prices, banks, 2, 3, 2, 1, 4, pipeline=3)
        window = prices[NodeId(0)]
        self.assertEqual(prices[NodeId(6)]["packet_after"], NodeId(0))
        self.assertNotIn("packet_window", prices[NodeId(6)])
        submitted, buffers = [], []

        def emit(parents, ops, *, gradient_stream):
            submitted.append((parents, ops, gradient_stream))
            return len(submitted)-1

        last = pipeline_update(window, {-1}, emit, lambda *args: buffers.append(args))
        transfers = [i for i, (_, _, wire) in enumerate(submitted) if wire]
        self.assertEqual([submitted[i][1][0]["name"].split(".")[-1] for i in transfers],
                         ["assemble", "assemble", "scatter", "assemble", "scatter", "scatter"])
        for first, second in zip(transfers, transfers[1:]):
            self.assertIn(first, submitted[second][0])
        bodies = [i for i, (_, ops, _) in enumerate(submitted) if ops[0]["name"].endswith(".unpack")]
        self.assertEqual(len(bodies), 3)
        self.assertIn(transfers[0], submitted[bodies[0]][0])
        self.assertNotIn(transfers[1], submitted[bodies[0]][0])
        self.assertIn(bodies[0], submitted[transfers[3]-1][0])
        self.assertIn(transfers[-1], submitted[last-2][0])
        self.assertEqual(submitted[last][0], {last-1})
        self.assertEqual(len(buffers), len(window["spans"]))
        for ((a, i), kind, size, ((b, j),)), (_, amount, start, stop) in zip(buffers, window["spans"]):
            self.assertEqual(size, amount)
            self.assertIs(submitted[a][1][i], window["ops"][start])
            self.assertIs(submitted[b][1][j], window["ops"][stop])

    def test_joint_expert_ownership_and_symmetric_residual_products(self):
        from costmodel.model.graph import NodeId
        from costmodel.planning.expert_update import expert_packets

        # A layer alone has fewer experts than owners. A complete packet
        # has six experts and each of the two matrices is assigned once.
        banks = {(0, layer, "gate_up"): [(NodeId(2*layer+i), role, (3, 5, 7))
                                        for i, role in enumerate(("gate", "up"))] for layer in range(2)}
        for recipe, terms in (("bf16x3", 3), ("bf16x3_symmetric", 2)):
            prices = {}
            expert_packets(prices, banks, 2, 6, 2, 3, 4, compute=recipe)
            packet = prices[NodeId(0)]
            self.assertEqual(packet["audit"]["matrices"], 2)
            volume = 2*5*7*4
            self.assertEqual([op["bytes"] for op in packet["ops"] if "collective" in op], [volume]*2)
            products = [op for op in packet["ops"] if op.get("gemm")]
            self.assertEqual(len(products), 2*3*(terms+3+3))
            self.assertEqual(sum(p["flops"] for p in products), 2*3*2*5*5*(terms*7+3*5+3*7))
            self.assertTrue(all(0<=a<=b<len(packet["ops"]) for _,_,a,b in packet["spans"]))
        with self.assertRaises(ValueError):
            expert_packets({}, banks, 1, 6, 2, 3, 4)

    def test_table_optimizer_handles_owner_padding_and_global_reductions(self):
        from costmodel.planning.table_update import sinkhorn_update
        policy = dict(optimizer_chunk_rows=4, sinkhorn_block_rows=2, sinkhorn_steps=5)
        price = sinkhorn_update("scale", (17, 8), 3, 6, policy, fused=True, master=False, gradient_bytes=2)
        self.assertEqual(price["audit"]["valid_rows"], [6, 6, 5]*2)
        rows = [op for op in price["ops"] if op["name"] == "scale.rows"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["member_work"][2][1], (2+2)*5*8 + 8*5 + 4*8)
        self.assertEqual([op["bytes"] for op in price["ops"] if "collective" in op], [4, 32, 32])
        self.assertRaises(ValueError, workload, optimizer="muon", sinkhorn_steps=4)

    def test_equal_split_request_and_gradient_preserve_compact_replies(self):
        meta = workload(dict(sequence_length=1024), dual_mhc=True, recompute="full",
                        optimizer="muon", sinkhorn_steps=3, engram_projection="concat",
                        engram_row_comm="fp8", engram_route_cache_bytes=MIB, engram_peer_rows=[151, 0])
        for layer, capacity in ((1, 151), (14, 96)):
            slots = capacity*64
            self.assertEqual(move(meta, layer, "forward", "engram.counts")["bytes"], 8*64*64)
            self.assertEqual(move(meta, layer, "forward", "engram.request")["bytes"], slots*8)
            self.assertEqual(move(meta, layer, "forward", "engram.reply")["bytes"], 256*24*264)
            msg = move(meta, layer, "backward", "engram.grad")
            self.assertEqual(msg["bytes"], slots*256*2)
            self.assertEqual(msg["timing"], "before")
            self.assertEqual(msg["after"][0]["bytes"], 2*256*24*256*2)
            self.assertEqual(msg["before"][0]["bytes"], 2*msg["bytes"] + msg["after"][0]["bytes"])

    def test_replayed_table_fetch_reuses_routes_and_repacks_owners(self):
        meta = workload(dict(sequence_length=1024), dual_mhc=True, recompute="full",
                        engram_projection="concat", engram_row_comm="fp8", engram_route_cache_bytes=MIB)
        cost = next(p for _, p in records(meta, 1, "forward") if "saved_route" in p)
        self.assertEqual(cost["saved_route"][0], 3*8*256*24)
        self.assertTrue(cost["recompute"]["fresh_rows"])
        send = move(meta, 1, "forward", "engram.reply")
        self.assertTrue(send["repeat_lookup"])
        self.assertEqual(send["bytes"], 256*24*264)
        pack, gather = send["before"]
        self.assertEqual(pack["shape"], ((384006168+63)//64, 256))
        self.assertEqual(gather["bytes"], 256*24*(8+2*264))
        self.assertFalse(move(meta, 1, "forward", "engram.request").get("repeat_lookup", False))

    def test_projection_tiles_are_charged_per_chunk_and_direction(self):
        from costmodel.model.placement import _projection_work
        # Two chunks of 5 rows and one of 3. dW reduces over those rows.
        kernel = (4, 8, 2)
        self.assertEqual(_projection_work("forward", 13, 18, 9, 5, kernel), 2*20*16*18)
        self.assertEqual(_projection_work("dx", 13, 18, 9, 5, kernel), 2*20*24*10)
        self.assertEqual(_projection_work("dw", 13, 18, 9, 5, kernel), 2*12*24*16)

    def test_causal_query_tiles_respect_document_boundaries(self):
        from costmodel.planning.attention import index_tiles
        # The second rank starts inside a document. Padding after it issues
        # no score rows. Candidate truncation must not shrink the physical row.
        docs = (24, 136)
        stats = [index_tiles(docs, 1, 2, i, 16, 4, 8, 1, 176) for i in range(2)]
        self.assertEqual(sum(s[0] for s in stats), 24**2+136**2)
        self.assertEqual([s[3] for s in stats], [88*4, 72*4])
        self.assertEqual(sum(s[1] for s in stats), 8*128*(3+16+2))
        self.assertEqual(sum(s[6] for s in stats), 2+4+5)
        self.assertEqual(stats[0][-1], 16*(5*136+28*4))

    def test_indexer_full_grid_masks_after_gemm_and_skips_all_padding(self):
        from costmodel.planning.attention import _window_counts, index_tiles
        # Two documents with a one-row hole. The first rank gets 5+3
        # queries, the second gets 6 and ends with 3 padding rows.
        def run(lane):
            return index_tiles((5, 9), 1, 2, lane, 8, 4, 8, 1, 18, score_bytes=2,
                               sms=132, full_query_rows=4, alignment=2)
        left, right = run(0), run(1)
        self.assertEqual([left[0], right[0]], [5*5+3*9, 6*9])
        self.assertEqual([left[1], right[1]], [3*4*128, 2*4*128])
        self.assertEqual(left[2]+right[2], 5**2+9**2)
        self.assertEqual(left[10]+right[10], 14)
        self.assertEqual(left[11]+right[11], 2*5+3*9)
        self.assertEqual(_window_counts((5, 9), 9, 0, 8, 4, 3, 1, 4, 2)[0], 12+6)
        meta = workload(dict(sequence_length=1024), index_query_tile_rows=512,
                        index_score_dtype="bf16", index_score_kernel="full")
        index, = [v for _, v in records(meta, 2, "forward") if "context_prices" in v]
        self.assertFalse(index["audit"]["causal_pruning"])
        for lane in index["context_prices"]:
            mask, score = lane["ops"][-5:-3]
            self.assertEqual(mask["bytes"], score["score_elements"])
            self.assertGreaterEqual(score["issued_pairs"], score["score_elements"])

    def test_index_score_precision_is_independent_of_accumulators(self):
        from costmodel.planning.attention import index_tiles
        args = ((24, 136), 1, 2, 0, 16, 4, 8, 1, 176)
        narrow = index_tiles(*args, score_bytes=2)
        self.assertEqual(narrow[:-1], index_tiles(*args)[:-1])
        self.assertEqual(narrow[-1], 16*(3*136+26*4))
        meta = workload(dict(sequence_length=1024), index_query_tile_rows=128, index_score_dtype="bf16")
        index, = [v for _, v in records(meta, 2, "forward") if "context_prices" in v]
        for lane in index["context_prices"]:
            mask, score, topk, order, remap = lane["ops"][-5:]
            self.assertEqual(topk["radix_passes"], 2)
            self.assertEqual(mask["bytes"], 3*score["score_elements"])
            self.assertEqual(order["bytes"], 56*order["shape"][0])
            self.assertEqual(remap["bytes"], 58*order["shape"][0]+index["material_bytes"])

    def test_sparse_cache_counts_preserve_document_and_launch_boundaries(self):
        from costmodel.planning.attention import _window_counts, index_tiles
        docs = (7, 11, 1)
        for wave in (1, 3, 5):
            for lane in range(2):
                raw = selected = union = 0
                for start in range(lane*10, (lane+1)*10, 5):
                    for first in range(start, start+5, wave):
                        keys = set()
                        for row in range(first, min(first+wave, start+5, sum(docs))):
                            left = max(i for i in accumulate(docs, initial=0) if i <= row)
                            live = range(max(row-3, left), row+1)
                            keys.update(live)
                            raw += len(live)
                            selected += min((row+1-left)//2, 3)
                        union += len(keys)
                self.assertEqual(_window_counts(docs, 10, lane, 5, wave, 4, 2, 3), (raw, union, selected))
        narrow = index_tiles((8193,), 1, 1, 0, 2048, 512, 64, 32, score_bytes=2, sms=132)
        self.assertEqual(narrow[10], 8193*2)
        self.assertGreater(narrow[11], narrow[8])
        self.assertGreater(narrow[12], 0)

    def test_radix_latency_keeps_cta_tails_and_serial_launches(self):
        from costmodel.hardware.performance import dependent_loop_ns, stages
        from costmodel.hardware.specification import hardware
        from costmodel.planning.attention import index_tiles

        kernels = {"histogram.bf16.i32": {"blocks_per_sm": 8},
                   "gather.bf16.i32": {"blocks_per_sm": 4, "dependent_cycles": 50},
                   "sort.i64.1024": {"blocks_per_sm": 8, "sm_cycles": 256}}
        device = hardware(dict(gpu="H200", sm_count=128, l2_bytes=2**20, l2_GBps=9000,
                               loop_limits=dict(clock_MHz=2000, dram_cycles=400, l2_cycles=200, kernels=kernels)))
        # Two full launches of 2048 rows. Each row has two CTAs with 64
        # loops and one short CTA with one iteration.
        stats = index_tiles((32769,), 1, 8, 0, 2048, 512, 64, 32, 32776, 2, 128)
        scans, sorts, ranges = stats[14:]
        large = [(grid, n) for grid, n in scans if grid[1] == 4096]
        self.assertEqual(len(large), 2)
        for grid, copies in large:
            self.assertEqual(grid[2:], (64, 2048, 1, 2048*32769*2))
        # No rounding down to a single launch, no full-wave tail padding.
        expected = 2*(2*258*400 + 516*450)//2
        self.assertEqual(dependent_loop_ns(large, device, 128), expected)
        self.assertEqual(dependent_loop_ns(large, dict(device, l2_bytes=2**30), 128), expected-206400)
        self.assertEqual(dependent_loop_ns(sorts, device, 128), 4097*16)
        self.assertEqual(ranges, 3*512*8)
        op = dict(name="select", bytes=2048*32769*2, flops=0, dtype="fp32", loop_grids=large)
        stage, = stages(0, [op], dict(world_size=1, pp=1), device)
        self.assertEqual(stage["totals"]["g0.hbm"], op["bytes"])
        self.assertEqual(stage["totals"]["g0.hbm"]/stage["effective"]["g0.hbm"], expected)

    def test_masked_mqa_predicates_whole_words_only(self):
        from costmodel.planning.attention import _word_prefix, _live_slots
        for n in (0, 1, 32, 33, 129, 271):
            for ratio in (1, 2, 7):
                expected = sum((min(i//ratio, 63)+31)//32 for i in range(1, n+1))
                self.assertEqual(_word_prefix(n, ratio, 63), expected)
        # Each valid query activates one raw block and at most one
        # compressed block. There is an alignment hole after position 4.
        self.assertEqual(_live_slots((5, 11), 8, 0, 32, 2, 32, 4), 9*32)
        self.assertEqual(_live_slots((5, 11), 8, 3, 32, 2, 32, 4), 0)

    def test_window_pricing_retains_per_rank_cache_and_hbm(self):
        from costmodel.planning.vocabulary import member_costs
        train = dict(framework="titan", world_size=8, sequence_length=2048, global_batch_size=2, cp=4, ep=4)
        model = dict(attention_padding=True, fused_sparse_backward=True, sparse_query_tile_rows=256,
                     sparse_kv_access="window", materialize_rotary=True, recompute="full",
                     index_query_tile_rows=128, index_documents_by_dp=[[2048], [1152, 712]])
        device = dict(gpu="H800", l2_bytes=50*2**20, l2_GBps=5100)
        task, _ = packed_task(dict(training=train, model=model, hardware=device))
        meta = ANALYZER.bind(bundle(freeze(task["model"])), freeze(task), task["load"]).metadata
        for phase in ("forward", "recompute", "backward"):
            price, = [p for _, p in records(meta, 2, phase) if "member_hbm" in p.get("audit", {})]
            at = price["compute_index"]
            op = member_costs(price, 3, 4, True)["ops"][at]
            self.assertEqual(len(op["replica_l2"]), 2)
            self.assertNotEqual(*op["replica_l2"])
            for i in range(2):
                full = member_costs(price, 3+4*i, 1, False)["ops"][at]
                self.assertEqual(op["replica_l2"][i], full["l2_bytes"])
                self.assertEqual(op["replica_work"][i][1], full["bytes"])
                self.assertGreater(full["l2_bytes"], full["bytes"])

    def test_checkpoint_exponent_allocation(self):
        from costmodel.planning.stream_checkpoint import exponent_packet
        # Two complete sign/mantissa tiles, 3 planes, 2 anchors,
        # alignment to a word, 2 end offsets and up to 32 literals.
        self.assertEqual(exponent_packet(256), 356 + 8 + 32)
        self.assertEqual(exponent_packet(9), 18)

    def test_dual_streams_and_host_replay(self):
        model = bundle(freeze(dict(kind="flash", dual_mhc=True)))
        projections = [name for name in model.graph.parameters if name.endswith("_hc.projection")]
        depth = model.graph.metadata["structure"]["num_hidden_layers"]
        self.assertEqual(len(projections), 2*depth)
        for name in projections:
            prefix = name.removesuffix("projection")
            self.assertEqual(model.graph.parameters[prefix+"base"].shape, (24,))
            self.assertEqual(model.graph.parameters[prefix+"scale"].shape, (3,))
        sinks = [param for name, param in model.graph.parameters.items() if name.endswith("attention.sink")]
        self.assertEqual(len(sinks), depth)
        self.assertTrue(all(p.shape == (64,) for p in sinks))
        self.assertEqual(sum(n.op == "AttentionSinkGrad" for n in model.graph.calls), depth)
        nodes = [n for n in model.graph.calls if n.op == "StreamCollapse"]
        self.assertEqual(len(nodes), 2*depth+1)
        previous = model.graph.calls[nodes[2].inputs["mix"].value_id.node.index]
        self.assertEqual((previous.op, previous.module), ("StreamFactors", "layer.0.ffn_hc"))
        meta = workload(dual_mhc=True, recompute="full", index_query_tile_rows=512,
                        sparse_query_tile_rows=1024, fused_sparse_backward=True,
                        attention_padding=True, expert_weight_comm="fp4",
                        expert_packet_host_bytes=8*1024*MIB, expert_prefetch_slots=2,
                        combine_host_bytes=1024*MIB, combine_host_layers=2, halo_all_gather=True,
                        stream_checkpoint_layers=[1, 2], stream_checkpoint_depth=2,
                        stream_factor_cache_bytes=MIB)
        self.assertEqual(meta["stream_checkpoints"]["resident"], MIB)
        for node in model.graph.calls:
            if node.op == "AttentionSinkGrad":
                source = meta["precision"][node.id]["fused_into"]
                price = meta["precision"][source]
                self.assertEqual(price["audit"]["gradient_shapes"]["sink"], (64,))
                main = price["ops"][price["compute_index"]]
                rotary = 3*8192*65*64
                self.assertEqual(main["flops"], 10*512*64*main["issued_slots"]+rotary)
        index, = [v for _, v in records(meta, 2, "forward") if "context_prices" in v]
        self.assertEqual(index["audit"]["storage_dtype"], "int64")
        for lane in index["context_prices"]:
            order, remap = lane["ops"][-2:]
            winners, = order["shape"]
            self.assertEqual(order["bytes"], 62*winners)
            self.assertEqual(remap["bytes"], 58*winners+index["material_bytes"])
        layer = depth-1
        copy = move(meta, layer, "backward", "expert.weights.restore")
        self.assertEqual((copy["direction"],copy["domain"]), ("H2D", "host"))
        self.assertEqual(copy["bytes"], move(meta, layer, "forward", "expert.weights")["bytes"])
        self.assertEqual(move(meta, 0, "forward", "window.halo")["collective"], "all_gather")
        self.assertTrue(any(t.get("checkpoint_restore") for _,t in records(meta, 0, "recompute")))
        self.assertFalse(any(t.get("checkpoint_restore") for _,t in records(meta, 2, "recompute")))
        ops = [op for _, cost in records(meta, layer, "backward") for op in cost.get("ops", ())]
        scatter, = (op for op in ops if "scatter_bytes" in op)
        self.assertEqual(scatter["scatter_bytes"], 8*512*scatter["valid_slots"])
        self.assertEqual(scatter["query_tiles"], 8)

    def test_wrapped_shards_pad_before_packing_and_preserve_registration_order(self):
        units = [dict(forward=2, backward=2, dtype=f, shapes=[[3, 5], [9, 7]])
                 for f in ("bf16", "fp32")]
        meta = workload(fsdp=8, dense_fsdp_units=units, fsdp_copy_buffers=True)
        for phase in ("forward", "backward"):
            gathered = [m for m in moves(meta, 2, phase) if m["name"].startswith("dense.weights")]
            self.assertEqual([m["bytes"] for m in gathered], [304, 608])
            for m in gathered:
                self.assertEqual(m["before"][0]["bytes"], 2*m["bytes"]//8)
                self.assertEqual(m["after"][0]["bytes"], 2*m["bytes"])
        self.assertEqual(move(meta, 3, "forward", "dense.weights")["collective"], "all_gather")

    def test_loss_gradient_precedes_backward_parameter_hook(self):
        unordered = workload(fsdp=8)
        first, state = next(records(unordered, 40, "backward"))
        self.assertTrue(state.get("weights"))
        self.assertFalse(unordered["placement"][first].get("before_unshard"))
        for joint in (False, True):
            model = workload(joint_ce=joint, fsdp=8, ordered_sublayers=True)
            early = []
            for key, record in records(model, 40, "backward"):
                if record.get("weights"):
                    break
                self.assertTrue(model["placement"][key]["before_unshard"])
                early.append(record["audit"]["name"])
            self.assertEqual(early, ["loss.grad"] + ["head.output"] * (2 if joint else 0))
            self.assertEqual(record["audit"]["name"], "head.Segment" if joint else "head.output")

    def test_packet_differences_use_aligned_offsets_and_fall_back_without_reuse(self):
        from costmodel.planning.prefetch import delta_packet

        changes = dict(max_changed=[0, 1, 2, 3, 4, 5])
        for layer, size in enumerate((0, 12, 16, 20, 24, 28)):
            self.assertEqual(delta_packet(28, layer, changes), (layer, size, size == 28))
        self.assertEqual(delta_packet(95, 0, dict(changed=3, sampled=80)), (4, 24, False))
        self.assertRaises(ValueError, delta_packet, 4, 5, changes)
        self.assertRaises(ValueError, workload, expert_packet_changes=changes)

    def test_released_projection_reads_native_packet_and_bf16_gradient_bank(self):
        train = dict(forward_prefetch=True, backward_prefetch=True)
        code = dict(format="fp4", group=32, scale_dtype="ue8m0", fuse=True)
        rules = {name: dict(forward=dict(compute="fp8", inputs=dict(w=code)))
                 for name in ("expert.gate", "expert.up", "expert.down")}
        model = workload(train, expert_packet_layout="mma", expert_prefetch_slots=2, expert_gate_up=True,
                         expert_weight_comm="fp4", precision_policy=dict(operators=rules), recompute="full")
        wire = move(model, 3, "forward", "expert.weights")
        self.assertEqual(wire["encoding"]["group"], 32)
        for phase in ("forward", "recompute", "dx"):
            price = audit(model, 3, "expert.gate_up", phase)
            w = price["inputs"]["w"]
            self.assertEqual(w["target"], "bf16" if phase == "dx" else "fp4")
            self.assertEqual(w["target"], w["source"])

    def test_replay_uses_one_paired_gather_and_no_halo_transfer(self):
        meta = workload(index_projection="latent", recompute="full", index_cache=True,
                        halo_all_gather=True, retain_window_prefix=True, paired_fp4_cache=True)
        stage = moves(meta, 2, "forward")
        pair, = [m for m in stage if m["name"] == "context.paired"]
        self.assertEqual(pair["bytes"], sum(op["shape"][0] * (288 if op["shape"][1] == 512 else 68)
                                               for op in pair["after"]))
        self.assertEqual([op["name"] for op in pair["after"]], ["compressed.kv.decode", "index.keys.decode"])
        replay = [m["name"] for m in moves(meta, 2, "recompute")]
        self.assertIn("compressed.kv.decode", replay)
        self.assertFalse(set(replay).intersection(("window.halo", "context.paired", "index.keys")))

    def test_hybrid_reduction_omits_frozen_parameters(self):
        units = [dict(forward=2, backward=2, dtype="bf16", shapes=[[9, 4], [13, 8]],
                      trainable=[True, False])]
        meta = workload(fsdp=8, dense_fsdp_units=units, ordered_sublayers=True, optimizer_shard=False)
        self.assertEqual(move(meta, 2, "forward", "dense.weights.bf16")["bytes"], 384)
        scatter = move(meta, 2, "backward", "dense.gradients")
        replicas = move(meta, 2, "sync", "dense.replicas")
        self.assertEqual((scatter["collective"], scatter["bytes"]), ("reduce_scatter", 256))
        self.assertEqual((replicas["collective"], replicas["bytes"]), ("all_reduce", 32))

    def test_owner_exchange_charges_full_receive_and_local_reduction(self):
        meta = workload(expert_owner_exchange=True, gradient_dtype="fp32", expert_gradient_comm="bf16")
        exchange = move(meta, 0, "backward", "expert.gradients")
        self.assertEqual(exchange["collective"], "all_to_all")
        amount = exchange["bytes"]
        self.assertEqual(exchange["receive_buffer_bytes"], amount)
        shard = amount // exchange["group_size"]
        reduce, cast = exchange["after"]
        self.assertEqual((reduce["bytes"], reduce["flops"]), (amount+shard, (amount-shard)//2))
        self.assertEqual(cast["bytes"], 3*shard)

    def test_native_owner_send_and_fp32_reduction(self):
        for packing in ("direct", "direct_accumulate"):
            meta = workload(expert_owner_exchange=True, gradient_dtype="fp32",
                            expert_gradient_comm="bf16", expert_owner_packing=packing)
            exchange = move(meta, 0, "backward", "expert.gradients")
            pack, = exchange["before"]
            self.assertEqual(pack["name"], "expert.owner.pack")
            size = exchange["bytes"]
            self.assertEqual(pack["bytes"], 2*size)
            shard = size // exchange["group_size"]
            fused = packing == "direct_accumulate"
            reduce, *tail = exchange["after"]
            self.assertEqual(reduce["bytes"], size + (2 if fused else 1)*shard)
            self.assertEqual(reduce["output"], "fp32" if fused else "bf16")
            self.assertEqual([op["bytes"] for op in tail], [] if fused else [3*shard])

    def test_gradient_stream_requires_ready_owner_shards(self):
        for overlap in (False, True):
            meta = workload(dict(overlap_grad_reduce=overlap), expert_owner_exchange=True)
            buckets = [(key, cost) for key, cost in records(meta, 0, "backward") if "async_reduction" in cost]
            self.assertEqual(len(buckets), int(overlap))
            if overlap:
                key, cost = buckets[0]
                i = cost["async_reduction"]
                self.assertEqual(meta["transfers"][key][i]["name"], "expert.gradients")
                self.assertTrue(cost["buckets"][i])

    def test_resident_dispatch_and_return_survive_replay(self):
        meta = workload(dict(sequence_length=132), hybrid_ep_metadata=True, compact_ep_metadata=True,
                        reuse_dispatch_handle=True, recompute="full", expert_checkpoint_tail=2,
                        moe_output_in_fp32=True, ep_dispatch="fp8")
        self.assertTrue(move(meta, 37, "recompute", "expert.dispatch"))
        for layer in (38, 39):
            self.assertFalse(any(m["name"] in ("expert.combine", "expert.dispatch")
                                 for m in moves(meta, layer, "recompute")))
            bank = {cost["audit"]["name"]: cost for _, cost in records(meta, layer, "forward")
                    if cost.get("audit")}
            self.assertEqual(bank["expert.combine"]["material_bytes"], 33*5120*2)
            self.assertEqual(bank["expert.permute"]["material_bytes"], meta["experts"]["padded"]*(5120*2+4))
            self.assertTrue(move(meta, layer, "backward", "expert.dispatch.grad"))

    def test_checkpointed_return_can_redispatch_without_rebuilding_routes(self):
        meta = workload(dict(sequence_length=132), hybrid_ep_metadata=True, compact_ep_metadata=True,
                        reuse_dispatch_handle=True, recompute="full", expert_checkpoint_tail=3,
                        dispatch_checkpoint_tail=1, moe_output_in_fp32=True, ep_dispatch="fp8")
        for layer in (37, 38, 39):
            replay = [m["name"] for m in moves(meta, layer, "recompute")]
            self.assertNotIn("expert.combine", replay)
            self.assertNotIn("expert.routing_ids", replay)
            self.assertEqual(replay.count("expert.dispatch"), int(layer != 39))
            self.assertTrue(move(meta, layer, "backward", "expert.dispatch.grad"))

    def test_mailbox_return_uses_complete_assignment_payload_and_short_final_tile(self):
        meta = workload(dict(sequence_length=132), hybrid_ep_metadata=True, compact_ep_metadata=True,
                        reuse_dispatch_handle=True, recompute="full", expert_checkpoint_tail=2,
                        combine_host_layers=38, combine_host_bytes=4096*MIB, expert_return_tile_columns=513,
                        moe_output_in_fp32=True, ep_dispatch="fp8")
        self.assertEqual(tuple(meta["return_mailboxes"].values()), ((0, 2*64*6*513),))
        for layer in (0, 39):
            ops = [op for _, cost in records(meta, layer, "forward") for op in cost.get("ops", ())]
            tiles = [op for op in ops if op["name"] == "expert.publish"]
            self.assertEqual(len(tiles), 10)
            self.assertEqual(tiles[-1]["shape"], (33*6, 5120-9*513))
            self.assertEqual(sum(op["bytes"] for op in tiles), 2*33*6*5120)
            self.assertTrue(all(op["hbm_bytes"] > 2*op["bytes"] for op in tiles))
            self.assertFalse(any(op["name"] == "expert.combine" for op in moves(meta, layer, "forward")))

    def test_tiled_stream_projection_bounds_scratch_without_losing_the_last_rows(self):
        rows, width, tile = 33, 4*5120, 16
        meta = workload(dict(sequence_length=4*rows), dual_mhc=True, ordered_sublayers=True,
                        gradient_dtype="fp32", stream_projection_tile_bytes=4*width*tile)
        for stage in ("forward", "backward"):
            for _, cost in records(meta, 0, stage):
                audit = cost.get("audit", {})
                if audit.get("name") != "mhc.projection":
                    continue
                self.assertEqual(audit["chunks"], 3)
                self.assertEqual(audit["flops"], 2*rows*width*24)
                self.assertEqual(cost["workspace_bytes"], 4*tile*width)
                if audit["phase"] == "dx":
                    self.assertIn("correction_from", cost)
                    self.assertEqual(cost["ops"][-1]["bytes"], 6*rows*width+4*rows)
                elif stage == "forward":
                    self.assertEqual(cost["material_bytes"], 4*rows*(24+1))
                elif audit["phase"] == "dw":
                    self.assertEqual(audit["bytes"], 4*(rows*(width+24) + (1+2*3)*width*24))

    def test_streamed_projection_reuses_the_same_tile_until_the_weight_update(self):
        rows, width, columns = 33, 4*5120, 24
        tile = 16
        meta = workload(dict(sequence_length=4*rows), dual_mhc=True, ordered_sublayers=True,
                        recompute="full", gradient_dtype="fp32", stream_projection_tile_bytes=4*width*tile,
                        stream_projection_reuse=True, stream_projection_staged=True,
                        stream_projection_tiles=dict(forward=[64,32,16], dx=[128,64,8], dw=[32,32,16]),
                        stream_projection_threads=dict(forward=64, dx=128, dw=64))
        for phase in ("forward", "recompute", "backward"):
            prices = {k:p for k,p in records(meta, 0, phase)
                      if p.get("audit", {}).get("name") == "mhc.projection"}
            physical = [(k,p) for k,p in prices.items() if p["ops"]]
            self.assertEqual(len(physical), 2)
            for key, price in physical:
                ops = price["ops"]
                self.assertEqual(price["workspace_bytes"], 4*tile*width)
                self.assertEqual([size for _,size,_,_ in price["spans"]], [4*width*n for n in (16,16,1)])
                if phase == "backward":
                    self.assertEqual(len(ops), 10)
                    self.assertTrue(ops[0]["name"].endswith(".zero"))
                    dw, = [p for p in prices.values() if p.get("fused_into") == key]
                    updates = (ops[0], *ops[3::3])
                    self.assertEqual(sum(op["bytes"] for op in updates), dw["audit"]["bytes"])
                    self.assertEqual(sum(op["flops"] for op in updates), dw["audit"]["flops"])
                    self.assertEqual(sum(op.get("l2_bytes", op["bytes"]) for op in updates), dw["audit"]["l2_bytes"])
                    self.assertEqual(price["weight_reads"]["dense"], (1,4,7))
                    for n, (_,size,first,last) in zip((16,16,1), price["spans"]):
                        direct, correction, update = ops[first:last+1]
                        self.assertEqual(direct["output_encoding"]["format"], "fp32")
                        self.assertEqual(correction["bytes"], 3*size + 4*n)
                        self.assertEqual(update["simt_direction"], "dw")
                        self.assertEqual(update["bytes"], 4*(n*(width+columns)+2*width*columns))
                else:
                    self.assertEqual(len(ops), 6)
                    self.assertEqual([a["instructions"]["cast"] for a in ops[::2]], [n*width for n in (16,16,1)])
                    self.assertEqual(sum(op["bytes"] for op in ops[1::2]), price["audit"]["bytes"])
                    self.assertEqual(sum(op["flops"] for op in ops[1::2]), price["audit"]["flops"])
                    self.assertEqual(price["weight_reads"]["dense"], (1,3,5))

    def test_checkpointed_router_keeps_only_selected_logits_for_replay(self):
        meta = workload(recompute="full", router_precision="fp32", selected_router=True)
        saved, = [p for _, p in records(meta, 0, "recompute") if "selection_from" in p]
        self.assertEqual(saved["material_bytes"], 8192*6*16)
        self.assertEqual(saved["ops"][0]["flops"], 0)
        self.assertEqual(audit(meta, 0, "router")["flops"], 2*8192*384*5120)
        for phase in ("dx", "dw"):
            self.assertEqual(audit(meta, 0, "router", phase)["flops"], 2*8192*6*5120)

    def test_rotary_copy_charges_prefix_once_per_pass(self):
        meta = workload(recompute="full", attention_padding=True, fused_sparse_backward=True,
                        sparse_query_tile_rows=1024, materialize_rotary=True)
        for phase, prefix in (("forward", ""), ("recompute", ""), ("backward", "d")):
            ops = {op["name"]: op for _, cost in records(meta, 2, phase) for op in cost.get("ops", ())}
            for name, heads in (("q", 64), ("kv", 1), ("out", 64)):
                op = ops["rotary." + prefix + name]
                self.assertEqual(op["bytes"], 4*8192*(512*heads+64))
                self.assertEqual(op["flops"], 3*8192*heads*64)

    def test_local_shapes_are_bound_only_on_the_execution_graph(self):
        from costmodel.model.graph import ExecutionGraph, TrainingGraph
        train = dict(framework="titan", world_size=8, sequence_length=1024, global_batch_size=4, cp=2, ep=2)
        task, _ = packed_task(dict(training=train, model={}, hardware={"gpu": "H200"}))
        model = bundle(freeze(task["model"]))
        logical = ANALYZER.trace(model)
        self.assertIsInstance(logical, TrainingGraph)
        execution = ANALYZER.bind(model, freeze(task), task["load"])
        self.assertIsInstance(execution, ExecutionGraph)
        self.assertEqual(execution.metadata["tokens"], 512)
        self.assertFalse(hasattr(logical, "metadata"))
        self.assertTrue(all(not hasattr(layer, "work") for layer in logical.calls))
        self.assertEqual(logical, ANALYZER.trace(task["model"]))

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
        dual = workload(dict(sequence_length=1024), engram_projection="concat", dual_mhc=True)
        gate = audit(dual, 1, "engram.MemoryGate")
        self.assertEqual(gate["inputs"]["kv"]["shape"], (256, 5*5120))
        for name in ("q_weight", "k_weight"):
            self.assertEqual(gate["inputs"][name]["shape"], (4, 5120))
        grads = [price for _, price in records(dual, 1, "backward")
                 if price.get("audit", {}).get("name") == "engram.MemoryGate"]
        self.assertEqual(len(grads), 4)
        for phase in ("forward", "recompute", "dx"):
            self.assertEqual(audit(meta, 1, "engram.gate", phase)["flops"], 2*256*6144*25600)

    def test_dispatch_source_quantization_and_receiver_have_distinct_extents(self):
        rule = {"forward": {"compute": "fp8"}}
        opts = dict(ep_protocol="rank", expert_gate_up=True, expert_alignment=16, ep_dispatch="fp8",
                    recompute="full", precision_policy={"operators": {"expert.gate": rule, "expert.up": rule}})
        train = dict(sequence_length=1028)
        old = workload(train, **opts)
        meta = workload(train, **opts, reuse_dispatch_fp8=True)
        packet = move(meta, 0, "forward", "expert.dispatch")
        self.assertEqual(packet["bytes"], move(old, 0, "forward", "expert.dispatch")["bytes"])
        self.assertEqual(packet["before"][0]["shape"][0], 257)
        self.assertEqual(packet["after"][0]["shape"][0], meta["experts"]["padded"])
        self.assertEqual(packet["before"][0]["temporary_bytes"], 257*(5120+160))
        for phase in ("forward", "recompute"):
            projected = audit(meta, 0, "expert.gate_up", phase)
            self.assertEqual(projected["inputs"]["x"]["source"], "fp8")
            self.assertFalse(any(op["name"].endswith(".x.Quantize") for op in projected["conversions"]))
            layout, = [c["scale_layout"] for _,c in records(meta, 0, phase) if c.get("scale_layout")]
            self.assertEqual(layout[1]["temporary_bytes"], meta["experts"]["padded"]*4)
        self.assertEqual(audit(meta, 0, "expert.gate_up", "dw")["inputs"]["x"]["source"], "bf16")

    def test_weighted_swiglu_has_one_forward_and_two_gradient_kernels(self):
        with self.assertRaisesRegex(ValueError, "weighting before down"):
            workload(expert_gate_up=True, fused_weighted_swiglu=True)
        model = workload(dict(sequence_length=4096), dual_mhc=True, recompute="full", expert_gate_up=True,
                         fused_weighted_swiglu=True, expert_alignment=16)
        for phase in ("forward", "recompute", "backward"):
            calls = [x for _, x in records(model, 0, phase) if x.get("audit", {}).get("name")
                     in ("expert.swiglu", "expert.swiglu.grad", "expert.scale")]
            kernels = [op for call in calls for op in call["ops"]]
            self.assertEqual(sum(bool(c.get("alias")) for c in calls), 1)
            self.assertTrue(all(c["material_bytes"] == 0 for c in calls if c.get("alias")))
            names = [op["kernel_variant"].split(".")[-1] for op in kernels]
            self.assertEqual(names, ["scores", "pair"] if phase == "backward" else ["forward"])
            rows = 1024*6
            n = rows*2304
            self.assertEqual(kernels[0]["bytes"], 6*n+4*rows)
            if phase == "backward":
                self.assertEqual(kernels[1]["bytes"], 10*n+4*rows)
                self.assertEqual(kernels[1]["l2_bytes"], 24*n)

    def test_batched_projection_strides_and_shared_mask_gradient(self):
        from costmodel.planning.elementwise import grouped_transpose

        chunks = list(grouped_transpose((32768, 16, 4096), "bf16", 2))
        self.assertEqual([op["shape"] for op in chunks], [(16384, 8, 4096)]*4)
        self.assertEqual(sum(op["bytes"] for op in chunks), 4*32768*16*4096)
        self.assertEqual(chunks[0]["source_strides"], (4096, 32768*4096, 1))
        self.assertEqual(chunks[0]["target_strides"], (65536, 4096, 1))
        self.assertEqual(list(grouped_transpose((8, 1, 128), "bf16", 2)), [])

        model = workload(dict(sequence_length=4096), recompute="full",
                         attention_group_bmm=True, attention_output_mask=True)
        for phase in ("forward", "recompute", "backward"):
            prices = [x for _, x in records(model, 0, phase) if "ops" in x]
            ops = [op for x in prices for op in x["ops"]]
            # Both matrix adjoints consume one clone/fill; only dX and dW
            # need distinct transpositions.
            self.assertEqual(sum(x["name"] == "layout.transpose" for x in ops), 2 if phase == "backward" else 1)
            for name in ("layout.clone", "layout.masked_fill"):
                self.assertEqual(sum(x["name"] == name for x in ops), 1)
            price, = [x for x in prices if x["ops"] and x["ops"][-1]["name"] == "layout.masked_fill"]
            self.assertEqual(price["ops"][price["write_index"]]["name"], "layout.clone")
            self.assertEqual(price["ops"][-1]["bytes"], 2*price["material_bytes"]+1024)
            self.assertGreaterEqual(price["workspace_bytes"], price["material_bytes"])

    def test_fused_ep_peer_staging_preserves_vectors_probabilities_and_local_adds(self):
        rule = {"forward": {"compute": "fp8"}}
        options = dict(ep_protocol="rank", dual_mhc=True, expert_gate_up=True, expert_alignment=16, ep_dispatch="fp8",
                       recompute="full", precision_policy={"operators": {"expert.gate": rule, "expert.up": rule}},
                       reuse_dispatch_fp8=True, hybrid_ep_metadata=True, compact_ep_metadata=True,
                       reuse_dispatch_handle=True, expert_checkpoint_tail=2, dispatch_checkpoint_tail=0,
                       combine_host_layers=38,
                       combine_host_bytes=4096*MIB, expert_return_tile_columns=256, moe_output_in_fp32=True)
        from math import ceil, comb
        rows, hidden, experts, ep = 257, 5120, 384, 4
        vectors = ceil(rows*ep*(1-comb(288, 6)/comb(384, 6)))
        for layout, probs in (("rank", 96), ("group", 384)):
            meta = workload(dict(sequence_length=4*rows), ep_permute_buffer=layout, **options)
            self.assertEqual(dict(meta["ep_staging"]), {0: (0, 260*ep*(2*hidden+4*experts+160))})
            fwd = move(meta, 0, "forward", "expert.dispatch")
            self.assertEqual(fwd["bytes"], vectors*(hidden+160+4*probs))
            self.assertEqual(fwd["l2_bytes"]-fwd["hbm_bytes"], vectors*(hidden+160+4*experts))
            gather = move(meta, 0, "backward", "expert.combine.grad")
            scatter = move(meta, 0, "backward", "expert.dispatch.grad")
            for item in (gather, scatter):
                self.assertTrue(item["fused_permute"])
                self.assertEqual(item["bytes"], 2*hidden*vectors)
                self.assertEqual(item["l2_bytes"] - item["hbm_bytes"], item["bytes"])
            self.assertEqual(gather["vector_flops"], 0)
            self.assertEqual(scatter["vector_flops"], (rows*6+vectors)*hidden)
            self.assertEqual(gather["hbm_bytes"]-scatter["hbm_bytes"],
                             2*hidden*(meta["experts"]["padded"]-6*rows))

    def test_shared_gate_up_charges_one_input_and_one_dx(self):
        train = dict(sequence_length=1024)
        opts = dict(recompute="full", dual_mhc=True, precision_policy={"operators": {
            "shared.gate": {"forward": {"compute": "fp8"}},
            "shared.up": {"forward": {"compute": "fp8"}}}})
        plain = workload(train, **opts)
        packed = workload(train, **opts, shared_gate_up=True)
        self.assertEqual(plain["effective_flops"], packed["effective_flops"])
        for phase in ("forward", "recompute", "dx", "dw"):
            logical = audit(plain, 0, "shared.gate", phase)
            actual = audit(packed, 0, "shared.gate_up", phase)
            self.assertEqual(actual["flops"], 2*logical["flops"])
            self.assertEqual(actual["output_shape"][-1], 5120 if phase == "dx" else 4608)
            if phase in ("forward", "recompute"):
                self.assertEqual(sum(x["name"].endswith(".x.Quantize") for x in actual["conversions"]), 1)
                weights = [x["pack_weights"] for _, x in records(packed, 0, phase) if "pack_weights" in x]
                self.assertEqual([x["bytes"] for x in weights], [4*5120*4608])
        self.assertEqual(audit(plain, 0, "ffn_norm.GradSum", "backward")["flops"]
                         - audit(packed, 0, "ffn_norm.GradSum", "backward")["flops"], 256*5120)

    def test_expert_gate_up_combines_gemms_but_preserves_muon_partitions(self):
        opts = dict(recompute="full", optimizer="muon", expert_alignment=64, dual_mhc=True,
                    ordered_sublayers=True, stream_projection_tile_bytes=2**28)
        plain, fused = workload(**opts), workload(**opts, expert_gate_up=True)
        self.assertEqual(plain["effective_flops"], fused["effective_flops"])
        for phase in ("forward", "recompute", "dx", "dw"):
            pair = sum(audit(plain, 0, "expert."+name, phase)["flops"] for name in ("gate", "up"))
            self.assertEqual(audit(fused, 0, "expert.gate_up", phase)["flops"], pair)
        dx = audit(fused, 0, "expert.gate_up", "dx")
        self.assertEqual(dx["output_shape"], audit(plain, 0, "expert.gate", "dx")["output_shape"])
        backward = [op["name"] for _, price in records(fused, 0, "backward") for op in price["ops"]]
        self.assertNotIn("expert.GradSum", backward)
        self.assertEqual(backward.count("expert.swiglu.grad"), 1)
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

    def test_chunked_head_short_tail_and_reduction(self):
        options = dict(head_rows=5000, joint_ce=True, output_precision="fp32")
        full = workload(**options)
        tiled = workload(**options, head_chunk_rows=2048)
        for phase in ("forward", "dx", "dw"):
            whole = audit(full, 40, "head.output", phase)
            chunk = audit(tiled, 40, "head.output", phase)
            self.assertEqual(chunk["flops"], whole["flops"])
            self.assertEqual(chunk["chunks"], 3)
            if phase != "dw":
                self.assertGreater(chunk["bytes"], whole["bytes"])
        self.assertEqual(chunk["chunk_reduction"]["flops"], 2*5120*129280)
        for name, phase in (("head.output", "forward"), ("loss.grad", "backward")):
            row = audit(tiled, 40, name, phase)
            self.assertEqual(row["resident_bytes"], 4*2048*129280)
            self.assertEqual(row["output_shape"], (5000,129280))
        self.assertRaises(ValueError, workload, head_chunk_rows=2)
        self.assertRaises(ValueError, workload, head_chunk_rows=-1, joint_ce=True)

    def test_fused_sparse_backward_charges_one_rebuild_and_preserves_outputs(self):
        plain = workload(attention_padding=True)
        fused = workload(attention_padding=True, fused_sparse_backward=True)
        for layer, width in ((0,128), (2,640)):
            def prices(model):
                return [cost for _,cost in records(model,layer,"backward")
                        if cost.get("audit",{}).get("name","").startswith("attention.sparse")]
            separate = prices(plain)
            combined, = prices(fused)
            record = combined["audit"]
            rebuild = 2*512*64*8192*width
            self.assertEqual(record["score_rebuild_flops"], rebuild)
            self.assertEqual(record["flops"], sum(p["audit"]["flops"] for p in separate)
                             + rebuild + 2*8192*32768)
            self.assertEqual(len(record["gradient_shapes"]), len(separate))
            self.assertEqual(combined["material_bytes"] + sum(combined["auxiliary"].values()),
                             sum(p["material_bytes"] for p in separate))

    def test_window_halo_stops_at_document_boundary(self):
        for lengths in ([256]*4, [255,257,256,256], [1024]):
            ends = list(accumulate(lengths, initial=0))
            documents = zip(ends, ends[1:])
            rows = window_exchange(documents, [i//256 for i in range(1024)], 128, 1024).inverse
            meta = workload(dict(sequence_length=1024), document_lengths=lengths, recompute="full")
            for phase in ("forward", "recompute", "backward"):
                self.assertEqual(sum(c["bytes"] for c in moves(meta,0,phase) if c["name"].startswith("window.halo")),
                                 max(map(len, rows.values()), default=0)*1024)

    def test_tiled_requests_cover_partial_panels_and_split_k(self):
        from costmodel.planning.matrix import tiled_gemm

        shape = (9, 11, 13)
        tile = (4, 4, 8)
        op = tiled_gemm(shape, tile, 2, split_k=2, accumulate=True, capacity=128, panel_rows=2,
                        multicast=(2, 1))
        self.assertEqual(op.blocks, 18)
        self.assertEqual(op.issued, 2*12*12*16)
        self.assertEqual(op.working_set, 2*9*11*4)
        self.assertEqual(op.request_bytes, 2*(9*13*3 + 13*11*2 + 9*11*2) + 2*op.working_set)
        self.assertEqual(op.compulsory_bytes, 2*(9*13 + 13*11 + 9*11*2) + 2*13*11-128)
        plain = tiled_gemm(shape, tile, 2)
        self.assertEqual(plain.issued, op.issued)
        self.assertEqual(plain.compulsory_bytes, 2*(9*13 + 13*11 + 9*11))
        self.assertEqual(plain.request_bytes, 2*(9*13*3 + 13*11*3 + 9*11))
        serial = tiled_gemm(shape, tile, 2, split_k=2, serial_split=True)
        self.assertEqual(serial.request_bytes, plain.request_bytes + 2*2*9*11)
        self.assertEqual(serial.issued, plain.issued)
        self.assertEqual(serial.working_set, 0)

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

    def test_channelwise_compressor_is_gated_only_for_pooled_rows(self):
        meta = workload(dual_mhc=True, index_projection="latent", recompute="full")
        for phase in ("forward", "recompute", "dx", "dw"):
            for port in ("pool_value", "pool_gate"):
                self.assertEqual(audit(meta, 2, "attention." + port, phase)["flops"], 2*8192*5120*512)
            self.assertRaises(AssertionError, audit, meta, 20, "attention.pool_gate", phase)
        self.assertEqual(audit(meta, 2, "attention.ChannelPool")["output_shape"], (4096, 512))
        self.assertEqual(audit(meta, 20, "attention.compressed")["output_shape"], (8192, 512))

    def test_decoder_normalizes_before_branches_and_distributed_banks(self):
        meta = workload(dual_mhc=True, index_projection="latent", recompute="full")
        for name, rows, width in (("attn_norm.RMSNorm", 8192, 5120), ("ffn_norm.RMSNorm", 8192, 5120),
                                  ("attention.kv_norm", 8192, 512), ("attention.compressed_norm", 4096, 512),
                                  ("attention.key_norm", 4096, 128)):
            self.assertEqual(audit(meta, 2, name)["output_shape"], (rows, width))
        self.assertEqual(audit(meta, 40, "final_norm.RMSNorm")["output_shape"], (8192, 5120))
        self.assertEqual(audit(meta, 2, "attn_norm.RMSNorm", "recompute")["bytes"],
                         8192*(4*5120 + 4) + 2*5120)

    def test_host_input_lanes_follow_named_sources(self):
        payload = [list(range(64))]
        meta = workload(host_inputs={"tokens": payload})
        (source, (name, sizes)), = meta["host_inputs"].items()
        self.assertEqual(name, "tokens")
        self.assertEqual(tuple(sizes[0]), tuple(payload[0]))
        self.assertTrue(any(source in c.get("input_reads", {}) for _, c in records(meta, -1, "forward")))
        self.assertRaises(ValueError, workload, host_inputs={"tokens": [[1]]})
        self.assertRaises(ValueError, workload, host_inputs={"tokens": [[-1] * 64]})
        self.assertRaises(ValueError, workload, host_inputs={"unknown": payload})

    def test_packed_vision_uses_independent_images_and_joint_qkv(self):
        for frozen in (True, False):
            meta = workload(dual_mhc=True, vision_grids=[[6, 6], [3, 3]], vision_frozen=frozen)
            item = audit(meta, -1, "vision.0.attention")
            self.assertEqual(item["compute"], "bf16")
            self.assertEqual(item["flops"], 4*1024*(36**2 + 9**2))
            self.assertEqual(item["bytes"], 45*(4*1024*2 + 16*4))
            self.assertEqual(item["rotation"]["bytes"], 45*64*(8*16+4))
            self.assertEqual(audit(meta, -1, "vision.0.qkv")["output_shape"], (45, 3*1024))
            self.assertEqual(audit(meta, -1, "vision.align")["flops"], 2*5*9*1024*5120)
            tower = 589*1024 + 32*(4*1024**2 + 6*1024 + 3*1024*2816) + 1024
            aligner = (9*1024 + 5120 + 2)*5120
            self.assertEqual(meta["storage"][-1]["parameter_groups"]["dense"]["elements"],
                             tower + aligner + (3 + 129280)*5120)
            if not frozen:
                backward = audit(meta, -1, "vision.0.attention", "backward")
                self.assertEqual(backward["flops"], 10*1024*(36**2 + 9**2))

    def test_variable_image_grids_share_the_tower_but_charge_each_owner(self):
        from costmodel.planning.vision import image_price, launch_order

        grid = [[6, 7], [7, 6], [3, 3], [3, 3], [6, 7], [7, 6]]
        packs = [grid, [[8, 8]], [[6, 6]], [[9, 9]]]
        cfg = dict(world_size=8, cp=2, global_batch_size=4, sequence_length=2048)
        params = dict(dual_mhc=True, vision_grids_by_dp=packs, vision_batch=dict(patches=84, images=2))
        meta = workload(cfg, **params)
        batches = meta["vision_batches"]
        self.assertEqual(batches["owners"][0], ((42, (6, 6)), (9, (1,))))
        self.assertEqual(batches["owners"][3], ())
        self.assertEqual(batches["totals"], (26, 26, 9, 9, 4, 4, 9, 9))
        self.assertEqual(batches["bytes"], tuple(10240*n for n in batches["totals"]))
        keys = [k for k, p in meta["placement"].items() if p.get("visual")]
        graph = bundle(freeze(dict(kind="flash", dual_mhc=True, vision_enabled=True))).graph
        charges = [0] * 8
        launches = [0] * 8
        for key, slots in launch_order(keys, batches):
            if meta["placement"][key]["role"] == "vision.0.attention":
                price = image_price(meta["precision"][key], graph.calls[key.index], meta, slots)
                for rank, (flops, size, _) in enumerate(price["ops"][1]["member_work"]):
                    charges[rank] += flops
                    launches[rank] += int(size > 0)
        self.assertEqual(charges[0], 4*1024*(2*42**2 + 9**2))
        self.assertEqual(charges[2], 4*1024*64**2)
        self.assertEqual(charges[3], 0)
        self.assertEqual(launches, [2, 2, 1, 0, 1, 0, 1, 0])
        self.assertEqual(move(meta, -1, "forward", "vision.features")["timing"], "before")
        self.assertRaises(ValueError, workload, cfg, **params, vision_local=dict(patches=9, merged_rows=1))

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

    def test_compact_expert_metadata_and_replay(self):
        meta = workload(dict(sequence_length=132), hybrid_ep_metadata=True, compact_ep_metadata=True,
                        cache_ep_extent=True, reuse_dispatch_handle=True, recompute="full")
        n = 36 * 6 * 4  # 33 local rows, padded to four, across 4 EP participants
        first = moves(meta, 0, "forward")
        self.assertEqual(sum(x["name"] == "expert.token_max" for x in first), 1)
        self.assertFalse(any(x["name"] == "expert.token_max" for x in moves(meta, 1, "forward")))
        for name in ("expert.routing_ids", "expert.return_ids"):
            self.assertEqual(move(meta, 1, "forward", name)["bytes"], 2*n)
            self.assertFalse(any(x["name"] == name for x in moves(meta, 1, "recompute")))
        self.assertTrue(move(meta, 1, "recompute", "expert.dispatch"))
        side = [x for x in moves(meta, 1, "backward") if x["timing"] == "parallel"]
        self.assertEqual([(x["collective"], x["bytes"]) for x in side],
                         [("all_gather", 2*n), ("reduce_scatter", 4*n)])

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
