"""Drain one complete step with exact rates and a full event timeline."""

import unittest
from fractions import Fraction

from costmodel import native as n
from tests.modules.backends import backend
from tests.modules.scenarios import Kind, bandwidth_pair, two_rank_step


def memory_turnover(capacity, *, overlap=False):
    # Two ranges in one old allocation. Its last read and the new allocation
    # touch the same instant on one stream, or overlap on separate streams.
    source = [n.RankAccess(0, 0, 0, offset, 8) for offset in (0, 8)]
    destination = n.RankAccess(1, 1, 0, 0, 16)
    graph = n.DistributedIR(
        "local",
        "memory",
        [n.Rank("gpu0", capacity)],
        [n.Resource("hbm", Kind.HBM, 8)],
        [n.RankWorkProfile(0, 0, [n.Demand(Kind.HBM, 16)])],
        [n.Allocation(0, 16, False), n.Allocation(0, 16, False)],
        [
            n.RankPhase(0, "read", 0, [0], reads=source),
            n.RankPhase(0, "write", 0, [0], writes=[destination]),
        ],
    )
    return n.ExecutablePlan(
        graph,
        f"memory-{capacity}-{overlap}",
        "overlap" if overlap else "fifo",
        [n.Submission(0, 0), n.Submission(1, int(overlap))],
    )


def workspace_plan(capacity):
    graph = n.DistributedIR(
        "local",
        "roofline",
        [n.Rank("gpu0", capacity)],
        [n.Resource("tensor", Kind.COMPUTE, 4), n.Resource("hbm", Kind.HBM, 8)],
        [
            n.RankWorkProfile(
                Fraction(1, 3), 12, [n.Demand(Kind.COMPUTE, 12), n.Demand(Kind.HBM, 40)]
            )
        ],
        phases=[n.RankPhase(0, "kernel", 0, [0, 1])],
    )
    return n.ExecutablePlan(
        graph, f"workspace-{capacity}", "fifo", [n.Submission(0, 0)]
    )


class SimulatorInputInterface(unittest.TestCase):
    def test_shared_cost_does_not_share_progress_or_last_reader_counts(self):
        plan = memory_turnover(16)
        state = n.RunState(plan)
        state.ranks[0].remaining_uses = [2, 1]
        state.ranks[0].remaining_work = [16, 16]
        state.ranks[0].set_remaining_uses(0, 1)
        state.ranks[0].set_remaining_work(0, Fraction(3, 7))
        self.assertEqual(state.ranks[0].remaining_uses, (1, 1))
        self.assertEqual(state.ranks[0].remaining_work, (Fraction(3, 7), 16))
        self.assertEqual(plan.graph.profiles[0].demands[0].amount, 16)
        self.assertEqual(n.RunState(plan).ranks[0].remaining_uses, ())


class SimulatorReferenceBehavior(unittest.TestCase):
    def test_memory_slices_share_one_physical_block_until_the_last_read(self):
        graph = memory_turnover(16).graph
        read, write = graph.phases
        self.assertEqual([(a.offset, a.bytes) for a in read.reads], [(0, 8), (8, 8)])
        source = {a.allocation for a in read.reads}
        target = {a.allocation for a in write.writes}
        self.assertTrue(source.isdisjoint(target))
        self.assertEqual(sum(graph.allocations[i].bytes for i in source), 16)
        self.assertEqual(sum(graph.allocations[i].bytes for i in source | target), 32)


class SimulatorInputBoundary(unittest.TestCase):
    def test_invalid_exchange_index_cannot_modify_another_queue(self):
        state = n.RunState(two_rank_step())
        state.set_ready_endpoints(0, [5])
        with self.assertRaises(IndexError):
            state.set_ready_endpoints(1, [13])
        self.assertEqual(state.ready_endpoints, ((5,),))


class SimulatorCase(unittest.TestCase):
    def setUp(self):
        self.backend = backend("SIMULATOR")

    def feasible(self, plan):
        (result,) = self.backend.run_batch([plan])
        self.assertIs(result.plan, plan)
        self.assertEqual(result.status, n.Status.FEASIBLE, result.diagnostic)
        return result

    def check_intervals(self, result, expected):
        # This profile requests a full timeline. Extra resource, allocation
        # and queue events may coexist with the phase boundaries.
        self.assertEqual(len(expected), result.plan.graph.phase_count)
        times = [set() for _ in expected]
        for event in result.timeline:
            self.assertLess(event.phase, len(times))
            times[event.phase].add(event.at_ns)
        for phase, (start, end) in enumerate(expected):
            name = result.plan.graph.phases[phase].logical_id
            self.assertIn(start, times[phase], name)
            self.assertIn(end, times[phase], name)


class SimulatorInterface(SimulatorCase):
    def test_results_correspond_to_plans_even_when_the_same_plan_repeats(self):
        slow = two_rank_step()
        fast = bandwidth_pair(shared=False)
        expected = (slow, fast, slow)
        plans = list(expected)
        results = self.backend.run_batch(plans)
        self.assertEqual(tuple(plans), expected)
        self.assertEqual(len(results), len(expected))
        for plan, result in zip(expected, results):
            self.assertIsInstance(result, n.SimulationResult)
            self.assertIs(result.plan, plan)
            self.assertEqual(result.status, n.Status.FEASIBLE)
            self.assertGreater(result.step_ns, 0)
            self.assertEqual(len(result.peak_bytes), plan.graph.rank_count)

    def test_timeline_is_ordered_and_refers_to_the_correct_rank_and_phase(self):
        plan = two_rank_step()
        result = self.feasible(plan)
        self.assertEqual(result.step_ns, 77)
        # Both exchanges wait for the slower rank to finish dW at 45 ns.
        tail = [(45, 53), (53, 65), (65, 77)]
        self.check_intervals(
            result,
            [(0, 8), (8, 11), (11, 13), (13, 21), (21, 29)]
            + tail
            + [(0, 12), (12, 17), (17, 21), (21, 33), (33, 45)]
            + tail,
        )
        previous = 0
        for event in result.timeline:
            self.assertLessEqual(previous, event.at_ns)
            self.assertLessEqual(event.at_ns, result.step_ns)
            self.assertEqual(plan.graph.phases[event.phase].rank, event.rank)
            if event.resource is not None:
                self.assertLess(event.resource, len(plan.graph.resources))
            if event.allocation is not None:
                self.assertEqual(
                    plan.graph.allocations[event.allocation].rank, event.rank
                )
            previous = event.at_ns
        self.assertEqual(previous, result.step_ns)


class SimulatorBehavior(SimulatorCase):
    def test_overlap_charges_only_shared_physical_bandwidth(self):
        shared = bandwidth_pair(shared=True)
        independent = bandwidth_pair(shared=False)
        results = self.backend.run_batch([shared, independent])
        # Shared: first has 8 B left at 1 ns, both progress at 4 B/ns until 3 ns.
        self.assertEqual([r.step_ns for r in results], [4, 3])
        self.assertEqual([r.plan for r in results], [shared, independent])
        # Serializing both 16 B copies would also take 4 ns on the shared bus.
        self.check_intervals(results[0], [(0, 3), (0, 1), (1, 4)])
        self.check_intervals(results[1], [(0, 2), (0, 1), (1, 3)])
        for plan, batched in zip((shared, independent), results):
            self.assertEqual(batched.status, n.Status.FEASIBLE)
            single = self.feasible(plan)
            self.assertEqual(single.step_ns, batched.step_ns)
            self.assertEqual(list(single.peak_bytes), list(batched.peak_bytes))

    def test_launch_is_added_once_to_the_slowest_resource_service(self):
        result = self.feasible(workspace_plan(12))
        # 1/3 ns launch + max(12/4, 40/8) ns.
        self.assertEqual(result.step_ns, Fraction(16, 3))
        self.assertEqual(list(result.peak_bytes), [12])

    def test_sm_slots_gate_otherwise_independent_compute_pipes(self):
        for slots, duration in ((1, 5), (2, 3)):
            with self.subTest(slots=slots):
                graph = n.DistributedIR(
                    "local",
                    "slots",
                    [n.Rank("gpu0", 128)],
                    [
                        n.Resource("slots", Kind.SM_SLOTS, slots),
                        n.Resource("pipe0", Kind.COMPUTE, 4),
                        n.Resource("pipe1", Kind.COMPUTE, 4),
                    ],
                    [
                        n.RankWorkProfile(
                            0,
                            0,
                            [n.Demand(Kind.SM_SLOTS, 1), n.Demand(Kind.COMPUTE, work)],
                        )
                        for work in (8, 12)
                    ],
                    phases=[
                        n.RankPhase(0, "a", 0, [0, 1]),
                        n.RankPhase(0, "b", 1, [0, 2]),
                    ],
                )
                plan = n.ExecutablePlan(
                    graph,
                    f"slots-{slots}",
                    "two-stream",
                    [n.Submission(0, 0), n.Submission(1, 1)],
                )
                self.assertEqual(self.feasible(plan).step_ns, duration)

    def test_two_ranks_contend_only_when_their_routes_share_a_link(self):
        for links, duration in ((1, 8), (2, 4)):
            with self.subTest(links=links):
                graph = n.DistributedIR(
                    "dp2",
                    "fabric",
                    [n.Rank("gpu0", 128), n.Rank("gpu1", 128)],
                    [n.Resource(f"link{i}", Kind.LINK, 4) for i in range(links)],
                    [n.RankWorkProfile(0, 0, [n.Demand(Kind.LINK, 16)])],
                    phases=[
                        n.RankPhase(0, "to1", 0, [0]),
                        n.RankPhase(1, "to0", 0, [links - 1]),
                    ],
                    exchanges=[n.Exchange("dp", "SendRecv", [0, 1])],
                )
                plan = n.ExecutablePlan(
                    graph,
                    f"fabric-{links}",
                    "exchange",
                    [n.Submission(0, 0), n.Submission(1, 0)],
                )
                self.assertEqual(self.feasible(plan).step_ns, duration)

    def test_last_reader_releases_storage_before_the_next_fifo_allocation(self):
        serial = self.feasible(memory_turnover(16))
        parallel = self.feasible(memory_turnover(32, overlap=True))
        self.assertEqual((serial.step_ns, parallel.step_ns), (4, 4))
        self.assertEqual(list(serial.peak_bytes), [16])
        self.assertEqual(list(parallel.peak_bytes), [32])


class SimulatorBoundary(SimulatorCase):
    def test_cross_rank_chain_and_blocked_stream_order(self):
        # A -> B -> C crosses ranks twice. Queuing C ahead of A closes a cycle.
        compute = n.ResourceKind.COMPUTE
        graph = n.DistributedIR(
            "pp2",
            "chain",
            [n.Rank("gpu0", 128), n.Rank("gpu1", 128)],
            [n.Resource("core0", compute, 2), n.Resource("core1", compute, 3)],
            [n.RankWorkProfile(0, 0, [n.Demand(compute, 5)])],
            phases=[
                n.RankPhase(0, "A", 0, [0]),
                n.RankPhase(1, "B", 0, [1], [0]),
                n.RankPhase(0, "C", 0, [0], [1]),
            ],
        )
        ordered = [n.Submission(i, 0) for i in range(3)]
        good = n.ExecutablePlan(graph, "abc", "ordered", ordered)
        cycle = n.ExecutablePlan(graph, "cba", "blocked", ordered[::-1])
        failed, result = self.backend.run_batch([cycle, good])
        self.assertIs(failed.plan, cycle)
        self.assertIs(result.plan, good)
        self.assertEqual(failed.status, n.Status.BLOCKED)
        self.assertIsNone(failed.step_ns)
        self.assertTrue(failed.diagnostic)
        self.assertEqual(result.status, n.Status.FEASIBLE)
        self.assertEqual(result.step_ns, Fraction(20, 3))  # 5/2 + 5/3 + 5/2

    def test_uneven_replicas_capacity_boundary_and_batch_isolation(self):
        good = two_rank_step(80)
        tight = two_rank_step(79)
        first, failed, last = self.backend.run_batch([good, tight, good])
        # Arrival at E: 8+3+2+8+8=29 vs 12+5+4+12+12=45. E+A+U takes 32 ns.
        for result in (first, last):
            self.assertIs(result.plan, good)
            self.assertEqual(result.status, n.Status.FEASIBLE)
            self.assertEqual(result.step_ns, 77)
            self.assertEqual(list(result.peak_bytes), [56, 80])
        self.assertIs(failed.plan, tight)
        self.assertEqual(failed.status, n.Status.OUT_OF_MEMORY)
        self.assertIsNone(failed.step_ns)
        self.assertTrue(failed.diagnostic)

    def test_one_byte_short_workspace_and_live_buffers_cause_oom(self):
        for plan in (workspace_plan(11), memory_turnover(31, overlap=True)):
            with self.subTest(plan=plan.plan_id):
                (result,) = self.backend.run_batch([plan])
                self.assertIs(result.plan, plan)
                self.assertEqual(result.status, n.Status.OUT_OF_MEMORY)
                self.assertIsNone(result.step_ns)
                self.assertTrue(result.diagnostic)

    def test_zero_work_dependency_publishes_at_the_same_instant(self):
        graph = n.DistributedIR(
            "local",
            "zero",
            [n.Rank("gpu0", 32)],
            [n.Resource("core", Kind.COMPUTE, 3)],
            [
                n.RankWorkProfile(0, 0, []),
                n.RankWorkProfile(0, 0, [n.Demand(Kind.COMPUTE, 1)]),
            ],
            phases=[
                n.RankPhase(0, "publish", 0, []),
                n.RankPhase(0, "read", 1, [0], [0]),
            ],
        )
        plan = n.ExecutablePlan(
            graph, "zero", "fifo", [n.Submission(0, 0), n.Submission(1, 0)]
        )
        self.assertEqual(self.feasible(plan).step_ns, Fraction(1, 3))

    def test_empty_batch_returns_no_synthetic_results(self):
        self.assertEqual(list(self.backend.run_batch([])), [])
