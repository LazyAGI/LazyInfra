"""Check physical communication slots, views and lifetimes through the rank compiler."""

import unittest

from costmodel import native as n
from costmodel.ir import GradientTargets, Mesh
from tests.test_rank import Kind, compile_graph, demand, payload, snapshot


class BiasView(n.Op):
    def infer(self, ctx):
        return n.LogicalResult({"Y": ctx.x}, {"Bias": n.TensorSpec([1, 4], "fp32")},
                               routes={"Y": ["Bias"]})

    def backward(self, ctx):
        result = n.Phase("Backward")
        result.aliases = {"dBias": n.View("dY", (ctx.op.x.shape[0] - 1) * 4, [4, 1])}
        return [result]


class PairedViews(n.Op):
    def infer(self, ctx):
        spec = n.TensorSpec([2, 2], "fp32")
        return n.LogicalResult({"Y": ctx.x}, {"A": spec, "B": spec}, routes={"Y": ["A", "B"]})

    def backward(self, ctx):
        result = n.Phase("Backward")
        result.aliases = {"dA": n.View("dY", 0, [4, 1]), "dB": n.View("dY", 2, [4, 1])}
        return [result]


class TwoTransfers(n.Op):
    def __init__(self, name, repeat=False):
        super().__init__(name)
        self.repeat = repeat

    def workload(self, ctx):
        result = super().workload(ctx)
        comm = result.comm
        if self.repeat:
            result.reads = [n.Access("X", count=2)]
            result.writes = [n.Access("Y", count=2)]
        result.comm = n.Transfer(comm.kind, comm.group, comm.bytes if self.repeat else comm.bytes // 2, 2)
        return result


class CustomDispatch(n.Op):
    def workload(self, ctx):
        return super().workload(ctx)


class ExplicitGradGroups(n.Op):
    def partition(self, ctx):
        result = super().partition(ctx)
        result.grad_groups = {"W": ["dp", "tp"]}
        return result


class RankCommunication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "RankBiasView" not in n.operators():
            n.register_op("RankBiasView", BiasView())
        if "RankPairedViews" not in n.operators():
            n.register_op("RankPairedViews", PairedViews())
        for name, op in (("GatherTwice", "AllGather"), ("SumParts", "f"), ("SumTwice", "f"),
                         ("ScatterParts", "ReduceScatter"), ("ScatterTwice", "ReduceScatter")):
            if name not in n.operators():
                n.register_op(name, TwoTransfers(op, repeat=name in ("SumTwice", "ScatterTwice")))
        for op in ("Dispatch", "Combine"):
            if "Token" + op not in n.operators():
                n.register_op("Token" + op, n.Op(op))
        if "CustomDispatch" not in n.operators():
            n.register_op("CustomDispatch", CustomDispatch("Dispatch"))
        if "ExplicitGradGroups" not in n.operators():
            n.register_op("ExplicitGradGroups", ExplicitGradGroups("Linear"))

    def checked(self, *args, **kwargs):
        a, b = (compile_graph(*args, cache=cache, **kwargs) for cache in (False, True))
        self.assertEqual(snapshot(a), snapshot(b))
        return a

    def test_first_publication_of_exported_storage(self):
        inputs = {name: {"shape": [1, 2, 8]} for name in ("x", "z")}
        for outputs in ("a,x,b,y", "x,a,b,y", "b,a,y,x"):
            source = f"""flow Net [x,z] -> [{outputs}] {{
                [z] -> SiLU -> [y]
                [x] -> Split<left:4> -> [a,b]
            }}"""
            g = self.checked(source, inputs, Mesh(), goals=GradientTargets(targets=[]))
            first, compute, view = g.phases
            self.assertTrue(first.logical_id.endswith("#publish"))
            self.assertEqual([a.bytes for a in first.writes], [0])
            self.assertEqual(len(view.writes), 0)
            self.assertEqual(demand(g, compute, Kind.HBM), 64)
            self.assertEqual(sum(a.bytes for a in g.allocations if a.persistent), 64)

    def test_round_gradient_propagates_across_groups(self):
        source = """comm grad:AllReduce on dp
        comm grad:AllReduce on tp
        flow Net [x] -> [y] { [x] -> Linear<out:4> -> [y] }"""
        mesh = Mesh(tp=2, dp=2, sp=True)
        x = {"x": {"shape": [4, 4], "batch": False, "sequence_parallel": True}}
        for replicas in ([0], [1], [0, 1, 0], [1, 0, 1]):
            rounds = max(replicas.count(r) for r in (0, 1))
            g = self.checked(source, x, mesh, replicas, goals=GradientTargets())
            self.assertEqual(len(g.exchanges), 8 * rounds)
            for r in range(4):
                self.assertEqual(payload(g, r), 128 * rounds)
                stages = [(i, p) for i, p in enumerate(g.phases) if p.rank == r]
                dp = [(i, p.writes[0]) for i, p in stages
                      if "Sync.dp" in p.logical_id and p.logical_id.endswith("#writeback")]
                tp = [p for _, p in stages if "Sync.tp" in p.logical_id]
                self.assertEqual(len(dp), rounds)
                self.assertEqual(sum(demand(g, p, Kind.COMPUTE) for p in tp), 8 * rounds)
                self.assertEqual(sum(demand(g, p, Kind.HBM) for p in tp), 128 * rounds)
                for i, source_access in dp:
                    reads = [a for p in tp if i in p.predecessors for a in p.reads if a.bytes]
                    self.assertEqual(sorted((a.value, a.offset, a.bytes) for a in reads),
                                     [(source_access.value, 0, 32), (source_access.value, 32, 32)])
                finals = [p.writes[0].allocation for p in tp if p.logical_id.endswith("#writeback")]
                self.assertEqual(len(set(finals)), rounds)
                self.assertEqual(finals[0], g.phases[r].reads[1].allocation)
                self.assertTrue(all(g.allocations[i].persistent for i in finals))

        flat = {"x": {"shape": [3, 4], "batch": False}}
        for inputs in ([flat, x], [x, flat]):
            with self.assertRaisesRegex(n.CandidateRejected, "compiled.*p0.*microbatch"):
                compile_graph(source, inputs, mesh, [0, 1], goals=GradientTargets())

    def test_single_member_stage_after_replica_reduction(self):
        source = """comm grad:AllReduce on dp
        comm grad:AllReduce on tp
        flow Net [x] -> [y] { [x] -> ExplicitGradGroups<out:8> -> [y] }"""
        for replicas in ([0, 1], [0], [1]):
            g = self.checked(source, {"x": {"shape": [2, 8], "batch": False}}, Mesh(dp=2), replicas,
                             goals=GradientTargets())
            self.assertEqual(len(g.exchanges), 2)
            for r in (0, 1):
                phases = [(i, p) for i, p in enumerate(g.phases) if p.rank == r]
                writer, = [(i, p.writes[0]) for i, p in phases if p.logical_id.endswith("#writeback")]
                local, = [p for _, p in phases if "Sync.tp" in p.logical_id]
                self.assertTrue(local.logical_id.endswith("#local"))
                self.assertIn(writer[0], local.predecessors)
                self.assertEqual([(a.value, a.bytes) for a in local.reads], [(writer[1].value, 256)])
                self.assertEqual([a.bytes for a in local.writes], [256])
                self.assertEqual(demand(g, local, Kind.HBM), 512)
                self.assertEqual(payload(g, r), 256)

    def test_gradient_views_have_independent_roots_and_offsets(self):
        source = "flow Net [x] -> [y] { [x] -> RankBiasView -> [y] }"
        inputs = [{"x": {"shape": [t, 4], "dtype": "fp32", "batch": False}} for t in (1, 2, 3)]
        g = self.checked(source, inputs[1:], Mesh(), [0, 0], goals=GradientTargets())
        self.assertEqual(sorted(g.allocations[a.allocation].bytes for a in g.phases[0].reads),
                         [16, 32, 32])
        self.assertEqual(sorted(a.bytes for a in g.allocations if a.persistent), [16, 32, 32, 32, 48, 48])

        synced = "comm grad:AllReduce on dp\n" + source
        for lengths in ((1, 2), (2, 1), (1, 2, 3), (3, 2, 1)):
            order = [i % 2 for i in range(len(lengths))]
            g = self.checked(synced, [inputs[i - 1] for i in lengths], Mesh(dp=2), order,
                             goals=GradientTargets())
            if len(order) == 3:
                addition, = [p for p in g.phases if p.logical_id.endswith("#accumulate")]
                self.assertEqual([(a.offset, a.bytes) for a in addition.reads],
                                 [((t - 1) * 16, 16) for t in lengths[::2]])
                self.assertEqual(g.allocations[addition.writes[0].allocation].bytes, 16)
            for r in (0, 1):
                base = 0 if r == 0 and len(order) == 3 else (lengths[r] - 1) * 16
                reads = [a for p in g.phases if p.rank == r and "Sync.dp" in p.logical_id
                         and not p.logical_id.endswith("#accumulate") for a in p.reads if a.bytes]
                self.assertEqual(sorted((a.offset, a.bytes) for a in reads), [(base, 8), (base + 8, 8)])
        g = self.checked(synced, inputs[2], Mesh(dp=2), goals=GradientTargets())
        zero, = [p for p in g.phases if p.logical_id.endswith("#zero")]
        self.assertEqual((zero.rank, zero.writes[0].bytes), (1, 16))
        self.assertEqual(g.allocations[zero.writes[0].allocation].bytes, 16)

    def test_shared_gradient_root_and_strided_reduction(self):
        source = "flow Net [x] -> [y] { [x] -> RankPairedViews -> [y] }"
        inputs = {"x": {"shape": [2, 4], "dtype": "fp32", "batch": False}}
        g = self.checked(source, inputs, Mesh(), goals=GradientTargets())
        state = g.phases[0].reads
        self.assertEqual(sorted(g.allocations[a.allocation].bytes for a in state), [16, 16, 32, 32, 32])
        for level, kind in ((0, "AllReduce"), (2, "ReduceScatter")):
            g = self.checked(f"comm grad:{kind} on dp\n" + source, inputs, Mesh(dp=2, zero=level),
                             [0, 1], goals=GradientTargets())
            for r in (0, 1):
                reads = [a for p in g.phases if p.rank == r and "Sync.dp" in p.logical_id
                         for a in p.reads if a.bytes]
                self.assertEqual(len({a.allocation for a in reads}), 1)
                self.assertEqual(sorted((a.offset, a.bytes) for a in reads),
                                 [(0, 8), (8, 8), (16, 8), (24, 8)])

    def test_empty_scatter_keeps_rendezvous_and_producers(self):
        source = """flow Net [x] -> [e,y] {
            [x] -> PopToken -> [e,h]
            [h] -> Linear<out:8,tp:column> -> Linear<out:4,tp:row> -> ReduceScatter -> [y]
        }"""
        for length in (1, 3):
            g = self.checked(source, {"x": {"shape": [1, length, 4]}}, Mesh(tp=2),
                             goals=GradientTargets(targets=[]))
            row, = g.exchanges
            self.assertEqual(row.kind, "ReduceScatter")
            for r, endpoint in enumerate(row.endpoints):
                expected = (length - 1) * 4
                self.assertEqual(payload(g, r), expected)
                phases = [(i, p) for i, p in enumerate(g.phases) if p.rank == r]
                linear = [i for i, p in phases if "Linear" in p.logical_id]
                self.assertIn(linear[-1], g.phases[endpoint].predecessors)
                reduce, = [(i, p) for i, p in phases if p.logical_id.endswith("#reduce")]
                self.assertTrue(set(row.endpoints).issubset(reduce[1].predecessors))
                self.assertEqual(demand(g, reduce[1], Kind.COMPUTE), expected // 2)
                write, = [p for _, p in phases if p.logical_id.endswith("#writeback")]
                self.assertIn(reduce[0], write.predecessors)
                self.assertEqual([a.bytes for a in write.writes], [expected])
                if not expected:
                    self.assertEqual(sum(demand(g, p, Kind.HBM) for _, p in phases), 64)

    def test_subdivided_gather_writes_originating_features(self):
        for rows in (1, 3, 4):
            for segments in ("", ',segments:"4,4"'):
                source = f"""flow Net [x] -> [y,z] {{
                    [x] -> Linear<out:8,tp:column{segments}> -> GatherTwice<axis:feature> -> [t]
                    [t] -> Split<left:4> -> [a,z]
                    [a] -> SiLU -> [y]
                }}"""
                g = self.checked(source, {"x": {"shape": [1, rows, 8]}}, Mesh(tp=2),
                                 goals=GradientTargets(targets=[]))
                # Enumerate source columns independently of the physical interval packing.
                columns = ((0, 1, 4, 5), (2, 3, 6, 7)) if segments else ((0, 1, 2, 3), (4, 5, 6, 7))
                for r in (0, 1):
                    phases = [(i, p) for i, p in enumerate(g.phases) if p.rank == r]
                    pieces = [(i, p) for i, p in phases if p.logical_id.endswith("#writeback")]
                    self.assertEqual(len(pieces), 2)
                    consumer, = [p for _, p in phases if "SiLU" in p.logical_id]
                    for part, (i, producer) in enumerate(pieces):
                        expected = sorted(8 * (j // 4) + col[j % 4] for col in columns
                                          for j in range(part * rows * 2, (part + 1) * rows * 2))
                        actual = [j for a in producer.writes
                                  for j in range(a.offset // 2, (a.offset + a.bytes) // 2)]
                        self.assertEqual(actual, expected)
                        self.assertEqual(i in consumer.predecessors, any(j % 8 < 4 for j in expected))
                        self.assertEqual(demand(g, producer, Kind.HBM), rows * 8)

    def test_fused_backward_slice_tracks_each_segment(self):
        for segments in ("12", "4,8", "4,4,4"):
            source = f"""flow Net [x] -> [y] {{
                [x] -> CopyTP -> Linear<out:12,tp:column,segments:"{segments}">
                    -> AllGather<axis:feature> -> [y]
            }}"""
            g = self.checked(source, {"x": {"shape": [1, 2, 4]}}, Mesh(tp=2))
            for r in (0, 1):
                expected = []
                for row in (0, 24):
                    base = row
                    for width in map(int, segments.split(",")):
                        expected.append((base + r * width, width))
                        base += 2 * width
                grads = [p for p in g.phases if p.rank == r and "Linear" in p.logical_id
                         and ("Dgrad" in p.logical_id or "Wgrad" in p.logical_id)]
                self.assertEqual(len(grads), 2)
                dy, = {a.value for a in grads[0].reads} & {a.value for a in grads[1].reads}
                for grad in grads:
                    self.assertEqual(demand(g, grad, Kind.COMPUTE), 96)
                    self.assertEqual([(a.offset, a.bytes) for a in grad.reads if a.value == dy], expected)

        source = """flow Net [x] -> [y] {
            [x] -> Linear<out:8,tp:column,segments:"4,4"> -> AllGather<axis:feature> -> SiLU -> [y]
        }"""
        g = self.checked(source, {"x": {"shape": [1, 1, 8]}}, Mesh(tp=2), goals=GradientTargets())
        for r in (0, 1):
            phases = [(i, p) for i, p in enumerate(g.phases) if p.rank == r]
            origin, = [(i, p.writes[0].allocation) for i, p in phases
                       if "SiLU" in p.logical_id and "Backward" in p.logical_id]
            grad, = [p for _, p in phases if "Linear" in p.logical_id and "Wgrad" in p.logical_id]
            self.assertIn(origin[0], grad.predecessors)
            self.assertEqual([(a.offset, a.bytes) for a in grad.reads if a.allocation == origin[1]],
                             [(4 * r, 4), (8 + 4 * r, 4)])

    def test_partitioned_and_repeated_reduction(self):
        for op, count in (("f", 1), ("SumParts", 1), ("SumTwice", 2)):
            source = f"""flow Net [x] -> [y] {{
                [x] -> Linear<out:8,tp:column> -> Linear<out:8,tp:row> -> {op} -> [y]
            }}"""
            g = self.checked(source, {"x": {"shape": [1, 4, 8]}}, Mesh(tp=2),
                             goals=GradientTargets(targets=[]))
            self.assertEqual(g.static_ir.phases[-1].compute["CUDA.fp32"], 16 * count)
            for r in (0, 1):
                self.assertEqual(payload(g, r), 64 * count)
                phases = [p for p in g.phases if p.rank == r]
                self.assertEqual(sum(demand(g, p, Kind.COMPUTE) for p in phases
                                     if p.logical_id.endswith("#reduce")), 16 * count)
                writes = [(a.offset, a.bytes, a.version) for p in phases
                          if p.logical_id.endswith("#writeback") for a in p.writes]
                expected = [(0, 32, 0), (32, 32, 0)] if op == "SumParts" else [(0, 64, j) for j in range(count)]
                self.assertEqual(writes, expected)

    def test_scatter_subdivides_each_destination_shard(self):
        for axis, length in (("sequence", 4), ("feature", 3)):
            for op in ("ReduceScatter", "ScatterParts", "ScatterTwice"):
                source = f"""flow Net [x] -> [y] {{
                    [x] -> Linear<out:8,tp:column> -> Linear<out:8,tp:row> -> {op}<axis:{axis}> -> SiLU -> [y]
                }}"""
                g = self.checked(source, {"x": {"shape": [1, length, 8]}}, Mesh(tp=2),
                                 goals=GradientTargets(targets=[]))
                copies = 2 if op == "ScatterTwice" else 1
                parts = 2 if op == "ScatterParts" else 1
                piece = length * 8 // parts
                self.assertEqual(g.static_ir.phases[-2].compute["CUDA.fp32"], length * 4 * copies)
                for r in (0, 1):
                    phases = [(i, p) for i, p in enumerate(g.phases) if p.rank == r]
                    self.assertEqual(payload(g, r), length * 8 * copies)
                    for role, member in (("endpoint", 1 - r), ("reduce", r)):
                        reads = [[(a.offset, a.bytes) for a in p.reads if a.bytes]
                                 for _, p in phases if p.logical_id.endswith("#" + role)]
                        if axis == "sequence":
                            expected = [[(member * 32 + j * piece, piece)] for j in range(parts)]
                        elif parts == 1:
                            expected = [[(member * 8 + 16 * row, 8) for row in range(3)]]
                        else:
                            base = member * 8
                            expected = [[(base, 8), (base + 16, 4)], [(base + 20, 4), (base + 32, 8)]]
                        self.assertEqual(reads, expected * copies)
                    writes = [(i, p.writes[0]) for i, p in phases if p.logical_id.endswith("#writeback")]
                    self.assertEqual([(a.offset, a.bytes, a.version) for _, a in writes],
                                     [(j * piece, piece, k) for k in range(copies) for j in range(parts)])
                    consumer, = [p for _, p in phases if "SiLU" in p.logical_id]
                    self.assertTrue(all(i in consumer.predecessors for i, _ in writes[-parts:]))

    def test_dispatch_bills_each_packed_byte_at_first_use(self):
        source = """flow MoE [x,w,i] -> [t,p,route] {
            [x,w,i] -> Dispatch<experts:4> -> [t,p,route]
        }"""
        for width in (1, 3, 4):
            for top in (1, 2):
                inputs = {"x": {"shape": [2, 4, width], "dtype": "fp4"},
                          "w": {"shape": [2, 4, top], "dtype": "fp32"},
                          "i": {"shape": [2, 4, top], "dtype": "i32"}}
                g = self.checked(source, inputs, Mesh(ep=2), goals=GradientTargets(targets=[]))
                for r in (0, 1):
                    phases = [p for p in g.phases if p.rank == r and "Dispatch" in p.logical_id]
                    _, send, finish = phases
                    reads = sum(a.bytes for p in phases for a in p.reads)
                    writes = sum(a.bytes for p in phases for a in p.writes)
                    self.assertEqual((reads, writes), (2 * width + 32 * top, (2 * width + 48) * top))
                    self.assertEqual(demand(g, send, Kind.LINK), writes // 2)
                    token = next(a.value for a in send.reads if a.bytes)
                    steps = [[(a.offset, a.bytes) for a in p.reads if a.value == token and a.bytes]
                             for p in (send, finish)]
                    if top == 2:
                        self.assertEqual(steps, [[(0, 2 * width)], []])
                    elif width == 1:
                        self.assertEqual(steps, [[(0, 1), (1, 1)], []])
                        self.assertIn(token, [a.value for a in finish.reads if not a.bytes])
                    elif width == 3:
                        self.assertEqual(steps, [[(1, 2), (4, 2)], [(0, 1), (3, 1)]])
                    else:
                        self.assertEqual(steps, [[(2, 2), (6, 2)], [(0, 2), (4, 2)]])

    def test_dispatch_respects_offsets_and_row_strides(self):
        source = """flow MoE [x] -> [t,p,route] {
            [x] -> Split<left:4> -> [a,b]
            [b] -> Router<experts:4,top:2> -> [w,i]
            [b,w,i] -> Dispatch<experts:4> -> [t,p,route]
        }"""
        for length in (1, 2):
            g = self.checked(source, {"x": {"shape": [2, length, 12]}}, Mesh(ep=2),
                             goals=GradientTargets(targets=[]))
            for r in (0, 1):
                phases = [p for p in g.phases if p.rank == r and "Dispatch" in p.logical_id]
                _, send, finish = phases
                token = next(a.value for a in send.reads if a.bytes)
                rows = [a for a in send.reads if a.value == token and a.bytes]
                self.assertEqual([(a.offset, a.bytes) for a in rows], [(8 + 24 * i, 16) for i in range(length)])
                self.assertEqual(g.allocations[rows[0].allocation].bytes, 24 * length)
                self.assertIn(token, [a.value for a in finish.reads if not a.bytes])
                self.assertEqual(sum(a.bytes for p in phases for a in p.reads), 32 * length)
                self.assertEqual(sum(a.bytes for a in finish.writes), 56 * length)
                self.assertEqual(demand(g, send, Kind.LINK), 28 * length)

    def test_renamed_native_exchanges_keep_identity_and_routes(self):
        source = """flow MoE [x] -> [p,y] {
            [x] -> Router<experts:4,top:2> -> [weights,ids]
            [x,weights,ids] -> Dispatch<experts:4> -> [t,p,route]
            [t,route] -> Combine<top:2> -> [y]
        }"""
        args = ({"x": {"shape": [2, 1, 8]}}, Mesh(ep=2))
        goals = GradientTargets(targets=[])
        for name in ("", "Token"):
            renamed = source.replace("Dispatch", name + "Dispatch").replace("Combine", name + "Combine")
            g = self.checked(renamed, *args, goals=goals)
            for r in (0, 1):
                for op, amount in (("Dispatch", 28), ("Combine", 16)):
                    self.assertEqual(sum(demand(g, p, Kind.LINK) for p in g.phases
                                         if p.rank == r and name + op in p.logical_id), amount)
        with self.assertRaisesRegex(n.CandidateRejected, "unknown mixed exchange"):
            compile_graph(source.replace("Dispatch", "CustomDispatch"), *args, goals=goals)

    def test_row_projection_rotates_each_four_rank_block(self):
        source = """flow Net [x] -> [y] {
            [x] -> Linear<out:8,tp:column> -> Linear<out:4,tp:row> -> f -> [y]
        }"""
        g = self.checked(source, {"x": {"shape": [1, 2, 8]}}, Mesh(tp=4),
                         goals=GradientTargets(targets=[]))
        self.assertEqual(len(g.exchanges), 6)
        for r in range(4):
            source_access = [p.writes[0] for p in g.phases if p.rank == r and "Linear" in p.logical_id][-1]
            for t, row in enumerate(g.exchanges):
                phase = g.phases[row.endpoints[r]]
                self.assertEqual(demand(g, phase, Kind.LINK), 4)
                reads = [a for a in phase.reads if a.bytes]
                if t == 0:
                    self.assertEqual([(a.value, a.offset, a.bytes) for a in reads],
                                     [(source_access.value, 4 * ((r - 1) % 4), 4)])
                else:
                    self.assertFalse(reads)
                if t < 3:
                    reduce, = [p for p in g.phases if p.rank == r and p.logical_id.endswith("#reduce")
                               and row.endpoints[r] in p.predecessors]
                    read, = reduce.reads
                    self.assertEqual((read.value, read.allocation, read.version, read.offset, read.bytes),
                                     (source_access.value, source_access.allocation, source_access.version,
                                      4 * ((r - t - 2) % 4), 4))
