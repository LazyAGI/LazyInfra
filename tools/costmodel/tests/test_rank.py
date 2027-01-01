"""Cross-check the real compiler against local formulas and original dependencies."""

import gc
import os
import unittest

from costmodel import native as n
from costmodel.dsl import expand
from costmodel.ir import GradientTargets, Mesh, trace
from tests.modules.scenarios import GEMM, Kind, devices, tp_inputs


def compile_graph(source, inputs, mesh, replicas=(0,), *, goals=None, policy=None, cache=True):
    size = mesh.groups()["world_size"]
    hw = devices(("a",) * size, [1 << 20] * size)
    extra = {
        "CUDA.i32": 4,
        "Special.Exp.fp32": 4,
        "Special.Compare.fp32": 4,
        "TensorCore.bf16xfp4.fp32": 8,
        "TensorCore.fp32xbf16.fp32": 8,
    }
    hw = n.HardwareModel(
        [n.Device(d.device_id, "a", d.available_bytes, 1, {**d.ops_per_ns, **extra}, 4)
         for d in hw.devices], hw.links
    )
    batches = []
    for i in range(len(replicas)):
        specs = inputs if isinstance(inputs, dict) else inputs[i]
        dims = next(iter(specs.values()))["shape"]
        lengths = [dims[0]] if len(dims) == 2 else [dims[1]] * dims[0]
        batches.append(n.Microbatch(lengths, sum(lengths), specs))
    workload = n.Workload("rank", batches)
    request = n.PredictRequest(
        expand(source, {}), {}, goals or GradientTargets(inputs=["x"]), [],
        workload, hw, [], [], cache=cache
    )
    candidate = n.ParallelCandidate(
        "compiled", mesh, [d.device_id for d in hw.devices],
        replica_by_microbatch=replicas, policy=policy or {}
    )
    return n._rank().compile(n.build_many(request), workload, hw, candidate)


def demand(graph, phase, kind):
    return sum(d.amount for d in graph.profiles[phase.profile].demands if d.kind == kind)


def payload(graph, rank):
    return sum(demand(graph, p, Kind.LINK) for p in graph.phases if p.rank == rank)


def snapshot(graph):
    def kind(value):
        # Keep the enum's exact type and value without retaining native wrappers
        # in the reference snapshot across worker allocation measurements.
        return type(value), int(value)

    def accesses(rows):
        return [(a.value, a.allocation, a.version, a.offset, a.bytes) for a in rows]

    return (
        [graph.partitions[i].summary for i in graph.by_microbatch],
        [(r.device, r.capacity_bytes) for r in graph.ranks],
        [(a.rank, a.bytes, a.persistent) for a in graph.allocations],
        [(r.key, kind(r.kind), r.capacity) for r in graph.resources],
        [(p.launch_ns, p.workspace_bytes, [(kind(d.kind), d.amount) for d in p.demands]) for p in graph.profiles],
        [(p.rank, p.logical_id, p.profile, list(p.resources), list(p.predecessors),
          accesses(p.reads), accesses(p.writes)) for p in graph.phases],
        [(e.kind, e.communicator, list(e.endpoints)) for e in graph.exchanges],
    )


class RankTraining(unittest.TestCase):
    def test_released_graph_refunds_worker_allocations(self):
        machine = devices(capacities=[1 << 20] * 2)
        rows = [2, 3] * 12
        models, work = tp_inputs(machine, lengths=rows)
        candidate = n.ParallelCandidate(
            "budget", Mesh(tp=2), ["gpu0", "gpu1"], replica_by_microbatch=[0] * len(rows)
        )
        compiler = n._rank()

        def run(workers):
            os.environ["COSTMODEL_WORKERS"] = str(workers)
            graph = compiler.compile(models, work, machine, candidate)
            self.assertEqual(graph.phase_count, 2 + 6 * len(rows))
            self.assertEqual(demand(graph, graph.phases[74], Kind.COMPUTE), 256)
            self.assertEqual(demand(graph, graph.phases[74], Kind.HBM), 192)
            contents = snapshot(graph)
            del graph
            gc.collect()
            return n._host_usage()[1:3], contents

        previous = os.environ.get("COSTMODEL_WORKERS")
        try:
            gc.collect()
            baseline = run(1)
            for workers in (1, 2, 2, 1):
                self.assertEqual(run(workers), baseline)
        finally:
            if previous is None:
                os.environ.pop("COSTMODEL_WORKERS")
            else:
                os.environ["COSTMODEL_WORKERS"] = previous

    def test_cut_and_frozen_branches_retain_only_live_gradients(self):
        source = """flow Net [x] -> [a,b] {
            [x] -> Linear<out:4> -> [hidden]
            [hidden] -> SiLU -> [a]
            [hidden] -> Linear<out:4> -> [b]
        }"""
        inputs = {"x": {"shape": [2, 4], "batch": False}}
        hidden = trace(source, inputs).nodes[0].outputs["Y"]
        cases = [
            (GradientTargets(inputs=["x"], targets=["b"], stop=[hidden]), 0, 1, 288),
            (GradientTargets(inputs=["x"], targets=["b"]), 2, 2, 496),
            (GradientTargets(targets=["b"], freeze=["p1"]), 1, 1, 288),
            (GradientTargets(targets=[]), 0, 0, 96),
        ]
        for goals, data, params, live in cases:
            with self.subTest(data=data, params=params):
                g = compile_graph(source, inputs, Mesh(), goals=goals)
                self.assertEqual(sum("Dgrad" in p.logical_id for p in g.phases), data)
                self.assertEqual(sum("Wgrad" in p.logical_id for p in g.phases), params)
                self.assertEqual(sum(a.bytes for a in g.allocations if a.persistent), live)
                if data == 2:
                    (dx,) = [p.writes[0] for p in g.phases
                             if "Linear#0" in p.logical_id and "Dgrad" in p.logical_id]
                    self.assertTrue(g.allocations[dx.allocation].persistent)

    def test_packed_weights_and_aligned_weight_restore(self):
        x = {"x": {"shape": [1, 3], "batch": False}}
        packed = "flow Net [x] -> [y] { [x] -> Linear<out:5,weight_dtype:fp4> -> [y] }"
        g = compile_graph(packed, x, Mesh())
        self.assertEqual([g.allocations[a.allocation].bytes for a in g.phases[0].reads], [8, 60, 120])
        self.assertEqual([demand(g, p, Kind.HBM) for p in g.phases[1:]], [24, 24, 76])
        restore = """comm weight:AllGather on gtp_remat
        comm grad:ReduceScatter on gtp_remat
        flow Net [x] -> [y] { [x] -> Linear<out:6> -> [y] }"""
        mesh = Mesh(gtp=4, gtp_alignment=2)
        g = compile_graph(restore, x, mesh, [0, 1, 2, 3])
        for r in range(4):
            (forward,) = [p for p in g.phases if p.rank == r and "Linear" in p.logical_id
                          and "Forward" in p.logical_id]
            self.assertEqual(demand(g, forward, Kind.COMPUTE), 36)
            self.assertEqual([a.bytes for a in forward.reads], [6, 36])
            self.assertEqual(g.allocations[forward.reads[1].allocation].bytes, 48)
            self.assertEqual(payload(g, r), 144)

    def test_zero_state_and_nonuniform_ring(self):
        source = """comm grad:AllReduce on dp
        comm grad:ReduceScatter on dp
        comm weight:AllGather on dp
        flow Net [x] -> [y] { [x] -> Linear<out:5> -> [y] }"""
        x = {"x": {"shape": [1, 3], "batch": False}}
        for level, storage in enumerate(((30, 60, 120), (30, 60, 32), (30, 16, 32), (8, 16, 32))):
            with self.subTest(level=level):
                mesh = Mesh(dp=4, zero=level)
                g = compile_graph(source, x, mesh, [0, 1, 2, 3])
                for r in range(4):
                    state = g.phases[r]
                    self.assertEqual([g.allocations[a.allocation].bytes for a in state.reads], list(storage))
                    self.assertTrue(all(a.bytes == 0 for a in state.reads))
                    self.assertTrue(all(r in p.predecessors for p in g.phases[4:] if p.rank == r))
                sent = [payload(g, r) for r in range(4)]
                if level < 2:
                    self.assertEqual(sent, [88, 88, 92, 92])
                    self.assertEqual(len(g.exchanges), 6)
                    self.assertEqual(
                        [[demand(g, g.phases[i], Kind.LINK) for i in row.endpoints] for row in g.exchanges],
                        [[12, 16, 16, 16], [16, 12, 16, 16], [16, 16, 12, 16],
                         [16, 16, 16, 12], [12, 16, 16, 16], [16, 12, 16, 16]],
                    )
                    sums = [sum(demand(g, p, Kind.COMPUTE) for p in g.phases
                                if p.rank == r and "Sync.dp" in p.logical_id) for r in range(4)]
                    self.assertEqual(sums, [12, 11, 11, 11])
                    for r in range(4):
                        origin, = [p.writes[0] for p in g.phases if p.rank == r
                                   and "#Wgrad" in p.logical_id and p.logical_id.endswith("#local")]
                        first = g.phases[g.exchanges[0].endpoints[r]]
                        reductions = [p for p in g.phases if p.rank == r and p.logical_id.endswith("#reduce")]
                        self.assertEqual(len(reductions), 3)
                        for j, step in enumerate([first, *reductions]):
                            block = (r - 1 - j) % 4
                            read, = [a for a in step.reads if a.bytes]
                            self.assertEqual((read.allocation, read.version, read.value, read.offset, read.bytes),
                                             (origin.allocation, origin.version, origin.value, 16 * block,
                                              12 if block == 3 else 16))
                    for t, row in enumerate(g.exchanges):
                        self.assertEqual([g.phases[i].rank for i in row.endpoints], list(range(4)))
                        for r, i in enumerate(row.endpoints):
                            (link,) = [g.resources[j] for j in g.phases[i].resources
                                       if g.resources[j].kind == Kind.LINK]
                            self.assertIn(f"link{r}->{(r + 1) % 4}", link.key)
                            ready = {i, row.endpoints[r - 1]}
                            if t < 3:
                                (reduce,) = [j for j, p in enumerate(g.phases)
                                             if p.rank == r and p.logical_id.endswith("#reduce")
                                             and ready.issubset(p.predecessors)]
                                ready = {reduce}
                            if t == 5:
                                (consumer,) = [p for p in g.phases
                                               if p.rank == r and p.logical_id.endswith("#writeback")]
                            else:
                                consumer = g.phases[g.exchanges[t + 1].endpoints[r]]
                            self.assertTrue(ready.issubset(consumer.predecessors))
                else:
                    self.assertEqual(sent, [48 if level == 2 else 96] * 4)
                    for r in range(4):
                        reads = [a for p in g.phases if p.rank == r and "Sync.dp" in p.logical_id
                                 for a in p.reads if a.bytes]
                        self.assertEqual(sum(a.bytes for a in reads), 64)
                        self.assertEqual(sum(g.allocations[a.allocation].bytes == 4 for a in reads), 1)

    def test_intersecting_restore_and_replica_groups(self):
        source = """comm weight:AllGather on fsdp
        comm grad:ReduceScatter on fsdp
        comm grad:AllReduce on replica
        flow Net [x] -> [y] { [x] -> Linear<out:4> -> [y] }"""
        g = compile_graph(source, {"x": {"shape": [1, 2], "batch": False}}, Mesh(dp=4, fsdp=2))
        rows = [row for row in g.exchanges if row.kind != "AllGather"]
        self.assertEqual(len(rows), 5)
        peers = [[g.phases[i].rank for i in row.endpoints] for row in rows]
        self.assertEqual(peers, [[0, 1], [0, 2], [1, 3], [0, 2], [1, 3]])
        self.assertEqual(sum(demand(g, g.phases[i], Kind.LINK) for row in rows for i in row.endpoints), 96)
        self.assertEqual(sum(a.bytes for p in g.phases if p.logical_id.endswith("#zero") for a in p.writes), 64)
        self.assertFalse(any("Linear" in p.logical_id for p in g.phases if p.rank > 0))

    def test_step_accumulation_and_independent_results(self):
        projection = "flow Net [x] -> [y] { [x] -> Linear<out:4> -> [y] }"
        batches = [{"x": {"shape": [length, 8], "batch": False}} for length in (2, 3, 2)]
        mesh = Mesh(dp=2)
        plain = compile_graph(projection, batches, mesh, [1, 0, 1])
        self.assertEqual(sum(a.persistent and a.bytes == 128 for a in plain.allocations), 3)
        source = "comm grad:AllReduce on dp\n" + projection
        a, b = (compile_graph(source, batches, mesh, [1, 0, 1], cache=cache) for cache in (False, True))
        self.assertEqual(list(a.by_microbatch), [0, 1, 2])
        self.assertEqual(list(b.by_microbatch), [0, 1, 0])
        self.assertEqual(snapshot(a), snapshot(b))
        (addition,) = [p for p in a.phases if p.logical_id.endswith("#accumulate")]
        self.assertEqual((addition.rank, demand(a, addition, Kind.COMPUTE), demand(a, addition, Kind.HBM)),
                         (1, 32, 384))
        self.assertEqual(addition.writes[0].version, addition.reads[0].version + 1)
        self.assertEqual(payload(a, 0) + payload(a, 1), 256)
        with self.assertRaisesRegex(n.CandidateRejected, "split again on dp"):
            compile_graph(source, {"x": {"shape": [2, 3, 8]}}, mesh)

    def test_retained_seed_and_exported_aliases(self):
        source = "flow Net [x,z] -> [x,y] { [z] -> SiLU -> [y] }"
        inputs = {"x": {"shape": [1, 2, 8]}, "z": {"shape": [1, 2, 8]}}
        g = compile_graph(source, inputs, Mesh(), goals=GradientTargets(targets=["x"], inputs=["x"]))
        self.assertEqual(sum(a.bytes for a in g.allocations if a.persistent), 96)
        self.assertEqual([a.bytes for a in g.phases[0].writes], [0, 0])
        views = """flow Net [x] -> [a,b,c] {
            [x] -> Split<left:2> -> [a,rest]
            [rest] -> Split<left:3> -> [b,c]
        }"""
        g = compile_graph(views, {"x": {"shape": [2, 3, 8]}}, Mesh(), goals=GradientTargets(targets=[]))
        self.assertEqual([(a.bytes, a.persistent) for a in g.allocations], [(96, True)])
        self.assertEqual(sum(a.bytes for p in g.phases for a in (*p.reads, *p.writes)), 0)


class RankPositions(unittest.TestCase):
    def test_dispatch_splits_scores_but_reuses_the_token(self):
        source = """flow MoE [x] -> [t,p,route] {
            [x] -> Router<experts:4,top:2> -> [weights,ids]
            [x,weights,ids] -> Dispatch<experts:4> -> [t,p,route]
        }"""
        g = compile_graph(source, {"x": {"shape": [2, 1, 8]}}, Mesh(ep=2), goals=GradientTargets(targets=[]))
        for r in (0, 1):
            prepare, send, finish = [p for p in g.phases if p.rank == r and "Dispatch" in p.logical_id]
            self.assertEqual([a.bytes for a in prepare.reads], [8])
            self.assertEqual(demand(g, send, Kind.LINK), 28)
            self.assertEqual([(a.offset, a.bytes) for a in send.reads if a.bytes], [(0, 16), (4, 4)])
            self.assertEqual([a.bytes for a in finish.reads], [0, 4])
            self.assertEqual(finish.reads[0].value, send.reads[-2].value)
            self.assertEqual([a.bytes for a in finish.writes], [32, 8, 16])

        g = compile_graph(source.replace("top:2", "top:4"), {"x": {"shape": [4, 1, 8]}},
                          Mesh(ep=4), goals=GradientTargets(targets=[]))
        for r in range(4):
            stages = [(i, p) for i, p in enumerate(g.phases) if p.rank == r and "Dispatch" in p.logical_id]
            self.assertEqual([demand(g, p, Kind.LINK) for _, p in stages], [0, 28, 28, 28, 0])
            self.assertEqual([sum(a.bytes for a in p.reads) for _, p in stages], [16, 20, 4, 4, 4])
            for _, use in stages[2:]:
                self.assertIn(stages[1][0], use.predecessors)

    def test_padded_vocabulary_balances_whole_rows(self):
        cases = [(5, 4, 10, [48, 32]), (5, 3, 7, [30, 12]), (1, 4, 3, [24, 0])]
        for vocab, dim, length, reads in cases:
            with self.subTest(vocab=vocab, dim=dim):
                source = f"""flow Net [x] -> [y] {{
                    [x] -> HashEmbedding<rows:{vocab},dim:{dim},tp:vocab,pad:true> -> f -> [y]
                }}"""
                inputs = {"x": {"shape": [1, length, 1], "dtype": "i32"}}
                g = compile_graph(source, inputs, Mesh(tp=2), goals=GradientTargets())
                for r, read in enumerate(reads):
                    fwd, grad = [p for p in g.phases if p.rank == r and "HashEmbedding" in p.logical_id]
                    self.assertEqual(sum(a.bytes for a in fwd.reads) - length * 4, read)
                    self.assertEqual(demand(g, grad, Kind.COMPUTE), read // 2)
                    self.assertEqual(sum(a.bytes for a in grad.writes), (vocab + 1) // 2 * dim * 4)

    def test_native_causal_query_positions(self):
        if "RankCausal" not in n.operators():
            n.register_op("RankCausal", n.Op("SparseAttention"), n.Schema(
                "RankCausal", {"head": None, "causal": True}, ["Q", "KV", "Index"], ["Y"], ["Index"]
            ))
        inputs = {"q": {"shape": [1, 4, 4], "sequence_parallel": True},
                  "kv": {"shape": [1, 4, 4]},
                  "i": {"shape": [1, 4, 4], "sequence_parallel": True, "dtype": "i32"}}
        source = "flow Net [q,kv,i] -> [y] { [q,kv,i] -> RankCausal<head:4> -> [y] }"
        g = compile_graph(source, inputs, Mesh(tp=2, sp=True), goals=GradientTargets(targets=[]))
        self.assertEqual(len(g.phases), 4)
        for p, pairs in zip(g.phases[2:], (3, 7)):
            work = {g.resources[i].key: d.amount for i, d in zip(p.resources, g.profiles[p.profile].demands)}
            self.assertEqual(next(amount for key, amount in work.items() if GEMM in key), 16 * pairs)
            self.assertEqual(demand(g, p, Kind.COMPUTE), 22 * pairs)

    def test_independent_write_costs_and_one_definition(self):
        class Repeat(n.Op):
            def workload(self, context):
                result = context.phase
                result.writes = [n.Access("Y", count=2)]
                return result

        if "RankRepeat" not in n.operators():
            n.register_op("RankRepeat", Repeat())
        g = compile_graph("flow Net [x] -> [y] { [x] -> RankRepeat -> SiLU -> [y] }",
                          {"x": {"shape": [1, 1, 8]}}, Mesh(), goals=GradientTargets(targets=[]))
        producer, consumer = g.phases
        self.assertEqual([a.bytes for a in producer.writes], [16, 16])
        first, second = producer.writes
        self.assertEqual((first.value, first.allocation, first.version, first.offset),
                         (second.value, second.allocation, second.version, second.offset))
        self.assertEqual(demand(g, producer, Kind.HBM), 48)
        self.assertEqual(list(consumer.predecessors), [0])

    def test_repeated_allgather_republishes_new_versions(self):
        class RepeatedGather(n.Op):
            def __init__(self):
                super().__init__("AllGather")

            def workload(self, context):
                result = super().workload(context)
                result.reads = [n.Access("X", count=2)]
                result.writes = [n.Access("Y", count=2)]
                result.comm = n.Transfer("AllGather", "tp", result.comm.bytes, 2)
                return result

        if "RankGather" not in n.operators():
            n.register_op("RankGather", RepeatedGather())
        source = """flow Net [x] -> [y] {
            [x] -> Linear<out:4,tp:column> -> RankGather<axis:feature> -> SiLU -> [y]
        }"""
        g = compile_graph(source, {"x": {"shape": [1, 2, 8]}}, Mesh(tp=2), goals=GradientTargets(targets=[]))
        self.assertEqual(len(g.exchanges), 2)
        for r in (0, 1):
            self.assertEqual(payload(g, r), 16)
            writes = [(i, p) for i, p in enumerate(g.phases)
                      if p.rank == r and p.logical_id.endswith("#writeback")]
            (a, first), (b, second) = writes
            self.assertIn(a, second.predecessors)
            self.assertEqual(first.writes[0].allocation, second.writes[0].allocation)
            self.assertEqual((first.writes[0].version, second.writes[0].version), (0, 1))
            self.assertIn(b, g.phases[-2 + r].predecessors)

    def test_segmented_allgather_publishes_one_version(self):
        class SegmentedGather(n.Op):
            def __init__(self):
                super().__init__("AllGather")

            def workload(self, context):
                result = super().workload(context)
                result.comm = n.Transfer("AllGather", "tp", result.comm.bytes // 2, 2)
                return result

        if "RankSegment" not in n.operators():
            n.register_op("RankSegment", SegmentedGather())
        source = """flow Net [x] -> [y] {
            [x] -> Linear<out:4,tp:column> -> RankSegment<axis:feature> -> SiLU -> [y]
        }"""
        g = compile_graph(source, {"x": {"shape": [1, 4, 8]}}, Mesh(tp=2), goals=GradientTargets(targets=[]))
        for r in (0, 1):
            writes = {i: p.writes[0] for i, p in enumerate(g.phases)
                      if p.rank == r and p.logical_id.endswith("#writeback")}
            self.assertEqual([(a.version, a.offset, a.bytes) for a in writes.values()],
                             [(0, 0, 16), (0, 16, 16)])
            self.assertEqual(len({a.value for a in writes.values()}), 1)
            self.assertTrue(set(writes).issubset(g.phases[-2 + r].predecessors))
