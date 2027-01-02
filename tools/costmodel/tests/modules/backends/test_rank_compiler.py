"""Per-rank expansion, physical resource binding and microbatch ownership."""

import unittest
from collections import Counter
from graphlib import TopologicalSorter

from costmodel import native as n
from costmodel.compiler import partition
from costmodel.ir import Mesh
from tests.modules.backends import backend
from tests.modules.scenarios import GEMM, devices, tp_inputs


def candidate(machine, *, placement=None, replicas=(0,)):
    if placement is None:
        placement = [card.device_id for card in machine.devices]
    tp = len(machine.devices)
    return n.ParallelCandidate(
        f"tp{tp}", Mesh(tp=tp), placement, replica_by_microbatch=replicas
    )


def rank_work(graph, rank):
    totals = Counter()
    for phase in graph.phases:
        if phase.rank == rank:
            for demand in graph.profiles[phase.profile].demands:
                totals[demand.kind] += demand.amount
    return totals


class RankCompilerInputInterface(unittest.TestCase):
    def test_projection_shapes_and_work_for_each_tp_degree(self):
        for tp, flops, send in ((1, 128, 0), (2, 64, 8), (4, 32, 12)):
            with self.subTest(tp=tp):
                models, _ = tp_inputs(devices(("a",) * tp), (2,), width=4)
                ir = partition(models.models[0], Mesh(tp=tp))
                linear, gather = ir.phases
                self.assertEqual(ir.model.nodes[0].op, "Linear")
                self.assertEqual(tuple(ir.values["p0"].local), (8, 4 // tp))
                self.assertEqual(linear.compute, {GEMM: flops})
                self.assertEqual(gather.send_bytes, send)


class RankCompilerReferenceBehavior(unittest.TestCase):
    def test_four_way_row_reduction_has_a_16_byte_result(self):
        models, _ = tp_inputs(devices(("a",) * 4), (2,), width=4, row_parallel=True)
        ir = partition(models.models[0], Mesh(tp=4))
        reduction = ir.phases[-1]
        self.assertEqual(reduction.communication.kind, "AllReduce")
        self.assertEqual((reduction.read_bytes, reduction.write_bytes), (16, 16))
        self.assertEqual(reduction.send_bytes, 24)


class RankCompilerReferenceBoundary(unittest.TestCase):
    def test_mixed_microbatch_shapes_keep_their_individual_costs_after_deduplication(
        self,
    ):
        models, workload = tp_inputs(devices(), (2, 3, 2), replica_local=True, width=4)
        self.assertEqual(list(models.by_microbatch), [0, 1, 0])
        costs = [
            partition(g, Mesh(dp=2)).summary["compute"][GEMM] for g in models.models
        ]
        work = [costs[i] for i in models.by_microbatch]
        self.assertEqual(work, [128, 192, 128])
        self.assertEqual(sum(work), 2 * workload.tokens_per_step * 8 * 4)


class RankCompilerCase(unittest.TestCase):
    def setUp(self):
        self.backend = backend("RANK_COMPILER")
        self.machine = devices()
        self.models, self.workload = tp_inputs(self.machine)

    def compile_default(self, **placement):
        return self.backend.compile(
            self.models,
            self.workload,
            self.machine,
            candidate(self.machine, **placement),
        )


class RankCompilerInterface(RankCompilerCase):
    def test_graph_preserves_request_and_partition_identity(self):
        graph = self.compile_default()
        self.assertIsInstance(graph, n.DistributedIR)
        self.assertIs(graph.workload, self.workload)
        self.assertIs(graph.hardware, self.machine)
        self.assertEqual(graph.candidate, candidate(self.machine))
        self.assertEqual(graph.candidate_id, graph.candidate.candidate_id)
        self.assertEqual(graph.workload_id, self.workload.workload_id)
        self.assertEqual(list(graph.by_microbatch), [0])
        self.assertEqual(len(graph.partitions), 1)
        self.assertIs(graph.static_ir, graph.partitions[0])
        self.assertIs(graph.static_ir.model, self.models.models[0])
        self.assertEqual(graph.static_ir.mesh, graph.candidate.mesh)
        self.assertEqual([r.capacity_bytes for r in graph.ranks], [4096, 4096])

    def test_resources_predecessors_and_accesses_are_in_scope(self):
        graph = self.compile_default()
        self.assertGreater(graph.phase_count, 0)
        self.assertEqual(graph.rank_count, 2)
        self.assertGreater(len(graph.allocations), 0)
        identities = set()
        for index, phase in enumerate(graph.phases):
            self.assertLess(phase.rank, graph.rank_count)
            self.assertTrue(phase.logical_id)
            identities.add((phase.rank, phase.logical_id))
            self.assertNotIn(index, phase.predecessors)
            for predecessor in phase.predecessors:
                self.assertLess(predecessor, graph.phase_count)
            self.assertLess(phase.profile, len(graph.profiles))
            profile = graph.profiles[phase.profile]
            self.assertEqual(len(profile.demands), len(phase.resources))
            for demand, resource in zip(profile.demands, phase.resources):
                self.assertLess(resource, len(graph.resources))
                self.assertEqual(graph.resources[resource].kind, demand.kind)
                self.assertGreater(graph.resources[resource].capacity, 0)
            for access in (*phase.reads, *phase.writes):
                self.assertLess(access.allocation, len(graph.allocations))
                allocation = graph.allocations[access.allocation]
                self.assertEqual(allocation.rank, phase.rank)
                self.assertLessEqual(access.offset + access.bytes, allocation.bytes)
        self.assertEqual(len(identities), graph.phase_count)

        # The gather on each rank consumes the local projection. Follow hard
        # edges through any intermediate phases, independently of table order.
        dependencies = {i: set(p.predecessors) for i, p in enumerate(graph.phases)}
        ancestors = {}
        for index in TopologicalSorter(dependencies).static_order():
            parents = dependencies[index]
            ancestors[index] = parents.union(*(ancestors[p] for p in parents))
        (gather,) = [e for e in graph.exchanges if e.kind == "AllGather"]
        self.assertCountEqual([graph.phases[i].rank for i in gather.endpoints], [0, 1])
        for endpoint in gather.endpoints:
            rank = graph.phases[endpoint].rank
            producers = [
                graph.phases[i]
                for i in ancestors[endpoint]
                if graph.phases[i].rank == rank
            ]
            upstream_compute = sum(
                demand.amount
                for phase in producers
                for demand in graph.profiles[phase.profile].demands
                if demand.kind == n.ResourceKind.COMPUTE
            )
            self.assertGreater(
                upstream_compute, 0, f"rank {rank} gather has no projection input"
            )


class RankCompilerBehavior(RankCompilerCase):
    def test_tp2_local_work_and_directed_exchange(self):
        placement = ["gpu1", "gpu0"]
        graph = self.compile_default(placement=placement)
        self.assertEqual([r.device for r in graph.ranks], placement)
        (gather,) = [e for e in graph.exchanges if e.kind == "AllGather"]
        self.assertCountEqual([graph.phases[i].rank for i in gather.endpoints], [0, 1])
        # Reversing device order also reverses the 4 and 5 B/ns links.
        for rank, rate in enumerate((5, 4)):
            work = rank_work(graph, rank)
            self.assertEqual(work[n.ResourceKind.COMPUTE], 2 * 4 * 8 * 8)
            self.assertEqual(work[n.ResourceKind.LINK], 4 * 8 * 2)
            self.assertEqual(work[n.ResourceKind.HBM], 64 + 128 + 64 + 64 + 128)
            local = [p for p in graph.phases if p.rank == rank]
            accesses = [a for p in local for a in (*p.reads, *p.writes)]
            self.assertTrue(
                all(graph.allocations[a.allocation].rank == rank for a in accesses)
            )
            self.assertEqual(sum(a.bytes for a in accesses), work[n.ResourceKind.HBM])
            links = [
                graph.resources[i]
                for p in local
                for i in p.resources
                if graph.resources[i].kind == n.ResourceKind.LINK
            ]
            self.assertEqual({link.capacity for link in links}, {rate})

    def test_column_shards_conserve_full_gemm_and_bind_distinct_device_resources(self):
        for tp, work, send in ((1, 128, 0), (2, 64, 8), (4, 32, 12)):
            with self.subTest(tp=tp):
                machine = devices(("a",) * tp)
                models, workload = tp_inputs(machine, (2,), width=4)
                graph = self.backend.compile(
                    models, workload, machine, candidate(machine)
                )
                self.assertEqual(graph.rank_count, tp)
                resources = set()
                for rank in range(tp):
                    totals = rank_work(graph, rank)
                    self.assertEqual(totals[n.ResourceKind.COMPUTE], work)
                    self.assertEqual(totals[n.ResourceKind.LINK], send)
                    local = {
                        index
                        for p in graph.phases
                        if p.rank == rank
                        for index in p.resources
                        if graph.resources[index].kind == n.ResourceKind.HBM
                    }
                    self.assertTrue(local)
                    self.assertTrue(resources.isdisjoint(local))
                    resources.update(local)

    def test_four_rank_ring_reduction_charges_each_directed_send_once(self):
        machine = devices(("a",) * 4)
        models, workload = tp_inputs(machine, (2,), width=4, row_parallel=True)
        graph = self.backend.compile(models, workload, machine, candidate(machine))
        self.assertEqual(graph.rank_count, 4)
        # Two ring passes, three 4 B chunks per pass on each rank.
        sent = [rank_work(graph, i)[n.ResourceKind.LINK] for i in range(4)]
        self.assertEqual(sent, [24] * 4)
        self.assertEqual(sum(sent), 96)

    def test_repeated_shapes_reuse_templates_but_charge_every_microbatch(self):
        models, workload = tp_inputs(self.machine, (2, 4, 2), width=4)
        plan = candidate(self.machine, replicas=(0, 0, 0))
        graph = self.backend.compile(models, workload, self.machine, plan)
        self.assertEqual(list(graph.by_microbatch), [0, 1, 0])
        self.assertEqual(len(graph.partitions), 2)
        self.assertIsNone(graph.static_ir)
        self.assertEqual(len([e for e in graph.exchanges if e.kind == "AllGather"]), 3)
        for rank in (0, 1):
            totals = rank_work(graph, rank)
            self.assertEqual(totals[n.ResourceKind.COMPUTE], 64 + 128 + 64)
            self.assertEqual(totals[n.ResourceKind.LINK], 8 + 16 + 8)

    def test_unequal_dp_work_follows_the_explicit_replica_assignments(self):
        models, workload = tp_inputs(
            self.machine, (2, 3, 2), replica_local=True, width=4
        )
        for replicas, expected in (((1, 0, 1), [192, 256]), ((0, 1, 0), [256, 192])):
            with self.subTest(replicas=replicas):
                placement = n.ParallelCandidate(
                    "dp2", Mesh(dp=2), ["gpu0", "gpu1"], replica_by_microbatch=replicas
                )
                graph = self.backend.compile(models, workload, self.machine, placement)
                self.assertEqual(graph.rank_count, 2)
                work = [rank_work(graph, i)[n.ResourceKind.COMPUTE] for i in range(2)]
                self.assertEqual(work, expected)
                self.assertEqual(sum(work), 2 * workload.tokens_per_step * 8 * 4)


class RankCompilerBoundary(RankCompilerCase):
    def test_incomplete_unknown_and_duplicate_placements_are_rejected(self):
        for placement in (["gpu0"], ["gpu0", "other"], ["gpu0", "gpu0"]):
            invalid = candidate(self.machine, placement=placement)
            with self.subTest(placement=placement), self.assertRaises(ValueError):
                self.backend.compile(self.models, self.workload, self.machine, invalid)

    def test_each_microbatch_must_have_one_existing_replica(self):
        for replicas in ((), (1,), (0, 0)):
            invalid = candidate(self.machine, replicas=replicas)
            with self.subTest(replicas=replicas), self.assertRaises(ValueError):
                self.backend.compile(self.models, self.workload, self.machine, invalid)

    def test_changed_workload_cannot_reuse_an_incompatible_model(self):
        _, longer = tp_inputs(self.machine, (5,))
        placement = candidate(self.machine)
        with self.assertRaises(ValueError):
            self.backend.compile(self.models, longer, self.machine, placement)
        self.assertEqual(self.compile_default().rank_count, 2)

    def test_missing_reverse_route_rejects_an_allgather(self):
        machine = n.HardwareModel(self.machine.devices, [self.machine.links[0]])
        placement = candidate(machine)
        with self.assertRaises(n.CandidateRejected):
            self.backend.compile(self.models, self.workload, machine, placement)

    def test_non_divisible_feature_shard_rejects_only_that_candidate(self):
        models, workload = tp_inputs(self.machine, width=7)
        placement = candidate(self.machine)
        with self.assertRaises(n.CandidateRejected):
            self.backend.compile(models, workload, self.machine, placement)
        self.assertEqual(self.compile_default().rank_count, 2)
