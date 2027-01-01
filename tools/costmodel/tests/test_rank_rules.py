"""Keep delegated rules, positional work and gradient collectives consistent."""

import gc
import unittest

from costmodel import native as n
from costmodel.dsl import expand
from costmodel.ir import GradientTargets, Mesh

from tests.modules.scenarios import devices
from tests.test_rank import Kind, compile_graph, demand, payload


class Infer(n.Op):
    def infer(self, ctx):
        return super().infer(ctx)


class Partition(n.Op):
    def partition(self, ctx):
        return super().partition(ctx)


class Workload(n.Op):
    def workload(self, ctx):
        return super().workload(ctx)


class BrokenPartition(n.Op):
    def partition(self, ctx):
        raise n.ShapeError("intentional callback failure")


class RankRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for label, rule in (("RankLinear", Partition), ("RankBroken", BrokenPartition)):
            if label not in n.operators():
                n.register_op(label, rule("Linear"))
        for rule in (Infer, Partition, Workload):
            for op in ("HashEmbedding", "SparseAttention"):
                name = "Rank" + rule.__name__ + op
                if name in n.operators():
                    continue
                schema = None
                if op == "SparseAttention":
                    schema = n.Schema(name, {"head": None, "causal": True},
                                      ["Q", "KV", "Index"], ["Y"], ["Index"])
                n.register_op(name, rule(op), schema)

    def test_callback_paths_and_errors_release_storage(self):
        source = "flow Net [x] -> [y] { [x] -> RankBroken<out:8> -> [y] }"
        hardware = devices()
        workload = n.Workload("local", [n.Microbatch([2], 2, {"x": {"shape": [1, 2, 8]}})])
        models = self.models(source, workload, hardware, True, GradientTargets(targets=[]))
        candidate = n.ParallelCandidate("a", Mesh(), ["gpu0"], replica_by_microbatch=[0])

        def exercise():
            with self.assertRaisesRegex(n.CostModelError, "intentional callback failure"):
                n._rank().compile(models, workload, hardware, candidate)
            graph = compile_graph(
                "flow Net [x] -> [y] { [x] -> RankWorkloadHashEmbedding<rows:5,dim:4,tp:vocab,pad:true> -> f -> [y] }",
                {"x": {"shape": [1, 10, 1], "dtype": "i32"}},
                Mesh(tp=2),
                goals=GradientTargets(),
            )
            self.assertTrue(graph.phase_count)

        exercise()
        gc.collect()
        baseline = n._host_usage()[1:3]
        exercise()
        gc.collect()
        self.assertEqual(n._host_usage()[1:3], baseline)

    def test_delegated_partition_failure_is_local_to_one_candidate(self):
        source = "flow Net [x] -> [y] { [x] -> RankLinear<out:8,tp:column> -> AllGather<axis:feature> -> [y] }"
        hw = devices(("a",) * 3)
        w = n.Workload("project", [n.Microbatch([2], 2, {"x": {"shape": [1, 2, 8]}})])
        for cache in (False, True):
            models = self.models(source, w, hw, cache, GradientTargets(targets=[]))
            invalid = n.ParallelCandidate("bad", Mesh(tp=3), ["gpu0", "gpu1", "gpu2"], replica_by_microbatch=[0])
            valid = n.ParallelCandidate("good", Mesh(tp=2), ["gpu0", "gpu1"], replica_by_microbatch=[0])
            with self.assertRaises(n.CandidateRejected):
                n._rank().compile(models, w, hw, invalid)
            self.assertTrue(n._rank().compile(models, w, hw, valid).phase_count)
            broken = self.models(source.replace("RankLinear", "RankBroken"), w, hw, cache, GradientTargets(targets=[]))
            with self.assertRaisesRegex(n.CostModelError, "intentional callback failure"):
                n._rank().compile(broken, w, hw, valid)
            if hasattr(n, "_search"):
                for space in ([invalid, valid], [valid, invalid]):
                    decisions = n._search().search(models, w, hw, space)
                    self.assertEqual([(c.candidate_id, bool(c.rejection)) for c in decisions],
                                     [(c.candidate_id, c is invalid) for c in space])
                with self.assertRaisesRegex(n.CostModelError, "intentional callback failure"):
                    n._search().search(broken, w, hw, [invalid, valid])

    def test_delegated_position_corrections(self):
        attention = {"q": {"shape": [1, 4, 4], "sequence_parallel": True},
                     "kv": {"shape": [1, 4, 4]},
                     "i": {"shape": [1, 4, 4], "sequence_parallel": True, "dtype": "i32"}}
        for rule in (Infer, Partition, Workload):
            for cache in (False, True):
                name = "Rank" + rule.__name__
                with self.subTest(rule=name, cache=cache):
                    source = f"flow Net [q,kv,i] -> [y] {{ [q,kv,i] -> {name}SparseAttention<head:4> -> [y] }}"
                    g = compile_graph(source, attention, Mesh(tp=2, sp=True), goals=GradientTargets(targets=[]),
                                      cache=cache)
                    self.assertEqual([demand(g, p, Kind.COMPUTE) for p in g.phases[2:]], [66, 154])
                for rows, dim, nidx, reads in ((5, 4, 10, [48, 32]), (5, 3, 7, [30, 12]),
                                               (1, 4, 3, [24, 0]), (4, 4, 8, [32, 32])):
                    with self.subTest(rule=name, cache=cache, rows=rows, dim=dim):
                        op = f"{name}HashEmbedding"
                        source = f"""flow Net [x] -> [y] {{
                            [x] -> {op}<rows:{rows},dim:{dim},tp:vocab,pad:true> -> f -> [y]
                        }}"""
                        inputs = {"x": {"shape": [1, nidx, 1], "dtype": "i32"}}
                        g = compile_graph(source, inputs, Mesh(tp=2), goals=GradientTargets(), cache=cache)
                        for rank in (0, 1):
                            fwd, grad = [p for p in g.phases if p.rank == rank and op in p.logical_id]
                            self.assertEqual(sum(a.bytes for a in fwd.reads), reads[rank] + 4 * nidx)
                            self.assertEqual(demand(g, grad, Kind.COMPUTE), reads[rank] // 2)

    def test_replicated_gradients_follow_the_owner_policy(self):
        inputs = [{"x": {"shape": [rows, 4], "batch": False}} for rows in (2, 3)]
        for op, mesh, axis in (("Linear", Mesh(fsdp=2), "fsdp"), ("Linear", Mesh(gtp=2), "gtp_remat"),
                               ("PatchConv", Mesh(gtp=2), "gtp_remat")):
            policy = {} if op == "PatchConv" else {"unsharded": ["p0"]}
            source = f"""comm grad:AllReduce on {axis}
            flow Net [x] -> [y] {{ [x] -> {op}<out:4> -> [y] }}"""
            for cache in (False, True):
                for reps in ([0, 1], [0]):
                    with self.subTest(op=op, axis=axis, cache=cache, replicas=reps):
                        g = compile_graph(source, inputs, mesh, reps, policy=policy, cache=cache)
                        self.assertEqual([payload(g, r) for r in (0, 1)], [64, 64])
                        self.assertEqual(len(g.exchanges), 2)
                        if len(reps) == 2:
                            for kind, totals in ((Kind.COMPUTE, [200, 296]), (Kind.HBM, [352, 400])):
                                self.assertEqual([sum(demand(g, p, kind) for p in g.phases if p.rank == r)
                                                  for r in (0, 1)], totals)
                        else:
                            self.assertTrue(any(p.rank == 1 and p.logical_id.endswith("#zero")
                                                for p in g.phases))
                        hw = devices()
                        for drop in ("gpu0", "gpu1"):
                            broken = n.HardwareModel(hw.devices, [l for l in hw.links if l.source != drop])
                            c = n.ParallelCandidate("lost", mesh, ["gpu0", "gpu1"],
                                                    replica_by_microbatch=reps, policy=policy)
                            with self.assertRaisesRegex(n.CandidateRejected, "missing route"):
                                n._rank().compile(self.models(source, g.workload, broken, cache),
                                                  g.workload, broken, c)

    @staticmethod
    def models(source, workload, hardware, cache, goals=None):
        return n.build_many(n.PredictRequest(expand(source, {}), {}, goals or GradientTargets(inputs=["x"]), [],
                                             workload, hardware, [], [], cache=cache))

    def test_same_projection_with_different_owners(self):
        source = """comm grad:AllReduce on fsdp
        comm grad:ReduceScatter on fsdp
        comm weight:AllGather on fsdp
        flow Net [x] -> [a,b] {
            [x] -> Linear<out:4> -> [a]
            [x] -> Linear<out:4> -> [b]
        }"""
        inputs = {"x": {"shape": [2, 4], "batch": False}}
        for cache in (False, True):
            for owner in ("p0", "p1"):
                g = compile_graph(source, inputs, Mesh(fsdp=2), [0, 1], policy={"unsharded": [owner]},
                                  goals=GradientTargets(), cache=cache)
                self.assertCountEqual([e.kind for e in g.exchanges],
                                      ["AllGather", "AllReduce", "AllReduce", "ReduceScatter"])
                for exchange in g.exchanges:
                    for i in exchange.endpoints:
                        self.assertEqual(g.phases[i].logical_id.startswith("2#" + owner),
                                         exchange.kind == "AllReduce")
                scatter_only = source.split("\n", 1)[1]
                g = compile_graph(scatter_only, inputs, Mesh(fsdp=2), [0, 1], policy={"unsharded": [owner]},
                                  goals=GradientTargets(), cache=cache)
                self.assertCountEqual([e.kind for e in g.exchanges], ["AllGather", "ReduceScatter"])
