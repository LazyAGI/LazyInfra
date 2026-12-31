"""Opt-in unittest cases for implementations delivered independently.

Bind ONE suite in a test module when its backend is available. For example:

    class TestSimulator(SimulatorBehavior, unittest.TestCase):
        def setUp(self):
            self.backend = RealSimulator()

Each case supplies the input to its own stage. No upstream predictor, hardware
measurements from a training run, or other backend is needed. The mixins do not
inherit TestCase, so unbound contracts cannot count as passing tests.
"""

from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from costmodel import native as n
from costmodel.ir import Mesh, trace
from tests.modules.scenarios import (
    GEMM,
    bandwidth_pair,
    devices,
    tp_inputs,
    two_rank_step,
)


class ExtractionBehavior:
    """Metadata extraction profile for an nn.Module with a configurable projection."""

    def test_projection_uses_structure_and_preserves_shared_ownership(self):
        source = """from torch import nn

class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.proj(self.proj(x))
"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "net.py"
            path.write_text(source, encoding="utf-8")
            for width in (4, 16):
                flow = self.backend.extract(path, {"width": width})
                graph = trace(flow, {"x": {"shape": [2, width]}})
                projections = [node for node in graph.nodes if node.op == "Linear"]
                self.assertEqual(len(projections), 2)
                self.assertEqual(len(graph.parameters), 1)
                self.assertEqual(tuple(graph.parameters[0].spec.shape), (width, width))
                self.assertEqual(projections[0].params["W"], projections[1].params["W"])
                self.assertEqual(
                    projections[1].inputs["X"], projections[0].outputs["Y"]
                )


class CalibrationBehavior:
    """Direct sustained-rate calibration with exact, zero-intercept samples."""

    def test_only_measured_device_and_pipe_change(self):
        spec = devices()
        samples = [
            n.Measurement("gpu1", GEMM, size, duration)
            for size, duration in ((128, 15), (256, 30))
        ]
        calibrated = self.backend.calibrate(spec, samples)
        self.assertEqual(calibrated.devices[1].ops_per_ns[GEMM], Fraction(128, 15))
        self.assertEqual(calibrated.devices[0], spec.devices[0])
        self.assertEqual(calibrated.devices[1].hbm_bytes_per_ns, 4)
        self.assertEqual(list(calibrated.links), list(spec.links))
        self.assertEqual(spec.devices[1].ops_per_ns[GEMM], 16)


class SearchBehavior:
    """Searcher.screen with a fixed TP degree and domain-local placement."""

    def test_topology_and_one_small_device_can_each_eliminate_tp2(self):
        constraints = n.SearchConstraints({"tp": [2], "dp": [1]}, ["tp"], 0, 64)
        for machine, allowed in (
            (devices(), True),
            (devices(domains=("a", "b")), False),
            (
                devices(capacities=(4096, 128)),
                False,
            ),  # 128 B sharded weight + 64 B reserve
        ):
            with self.subTest(devices=list(machine.devices)):
                models, workload = tp_inputs(machine)
                candidates = self.backend.screen(
                    models.models[0], workload, machine, constraints
                )
                feasible = [row for row in candidates if not row.rejection]
                self.assertEqual(bool(feasible), allowed)
                for row in feasible:
                    self.assertEqual(row.mesh.tp, 2)
                    self.assertCountEqual(row.device_by_rank, ["gpu0", "gpu1"])
                    self.assertEqual(list(row.replica_by_microbatch), [0])


class RankCompilerBehavior:
    def test_tp2_local_work_and_directed_exchange(self):
        machine = devices()
        models, workload = tp_inputs(machine)
        placement = ["gpu1", "gpu0"]
        candidate = n.ParallelCandidate(
            "tp2", Mesh(tp=2), placement, replica_by_microbatch=[0]
        )
        graph = self.backend.compile(models, workload, machine, candidate)
        self.assertEqual([r.device for r in graph.ranks], placement)
        self.assertEqual(graph.candidate_id, candidate.candidate_id)
        self.assertEqual(graph.workload_id, workload.workload_id)
        (gather,) = [e for e in graph.exchanges if e.kind == "AllGather"]
        self.assertCountEqual([graph.phases[i].rank for i in gather.endpoints], [0, 1])
        # Reversing device order also reverses the 4 and 5 B/ns links.
        for rank, rate in enumerate((5, 4)):
            work = Counter()
            accessed = 0
            for phase in graph.phases:
                if phase.rank != rank:
                    continue
                demands = graph.profiles[phase.profile].demands
                self.assertEqual(len(demands), len(phase.resources))
                for demand, resource in zip(demands, phase.resources):
                    self.assertEqual(graph.resources[resource].kind, demand.kind)
                    if demand.kind == n.ResourceKind.LINK:
                        self.assertEqual(graph.resources[resource].capacity, rate)
                    work[demand.kind] += demand.amount
                for access in (*phase.reads, *phase.writes):
                    self.assertEqual(graph.allocations[access.allocation].rank, rank)
                    accessed += access.bytes
            self.assertEqual(work[n.ResourceKind.COMPUTE], 2 * 4 * 8 * 8)
            self.assertEqual(work[n.ResourceKind.LINK], 4 * 8 * 2)
            self.assertEqual(work[n.ResourceKind.HBM], 64 + 128 + 64 + 64 + 128)
            self.assertEqual(accessed, work[n.ResourceKind.HBM])


class ScheduleBehavior:
    """ScheduleStrategy.schedule for a stable compute/communication split."""

    def test_two_stream_handoffs_preserve_each_rank_order(self):
        graph = two_rank_step().graph
        plan = self.backend.schedule(graph)
        self.assertIs(plan.graph, graph)
        self.assertCountEqual(
            [s.phase for s in plan.submissions], range(graph.phase_count)
        )
        for rank in (0, 1):
            local = [s for s in plan.submissions if graph.phases[s.phase].rank == rank]
            slots = {graph.phases[s.phase].logical_id.split("/")[-1]: s for s in local}
            self.assertNotEqual(slots["F"].stream, slots["E"].stream)
            for stream, names in (
                (slots["F"].stream, ["F", "L", "G", "dX", "dW", "U"]),
                (slots["E"].stream, ["E", "A"]),
            ):
                self.assertEqual(
                    [s.phase for s in local if s.stream == stream],
                    [slots[name].phase for name in names],
                )
            self.assertIn(slots["dW"].phase, slots["E"].waits)
            self.assertIn(slots["A"].phase, slots["U"].waits)


class SimulatorBehavior:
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

    def test_overlap_charges_only_shared_physical_bandwidth(self):
        shared = bandwidth_pair(shared=True)
        independent = bandwidth_pair(shared=False)
        results = self.backend.run_batch([shared, independent])
        # Shared: first has 8 B left at 1 ns, both progress at 4 B/ns until 3 ns.
        self.assertEqual([r.step_ns for r in results], [4, 3])
        self.assertEqual([r.plan for r in results], [shared, independent])
        for plan, batched in zip((shared, independent), results):
            (single,) = self.backend.run_batch([plan])
            self.assertEqual(single.status, n.Status.FEASIBLE)
            self.assertEqual(single.step_ns, batched.step_ns)
            self.assertEqual(list(single.peak_bytes), list(batched.peak_bytes))


class EvaluationBehavior:
    """Evaluator.rank on hand-computed durations, independent of simulation."""

    def test_best_per_candidate_uses_effective_tokens_and_keeps_failures(self):
        workload = n.Workload("uneven", [n.Microbatch([1], 1), n.Microbatch([2], 1)])
        plan = two_rank_step()
        serial = [n.Submission(s.phase, 0) for s in plan.submissions]
        alt = n.ExecutablePlan(plan.graph, "alternate", "single-stream", serial)
        # A float comparison would collapse the two durations and keep the slower plan.
        slow = n.SimulationResult(
            alt, n.Status.FEASIBLE, 77 + Fraction(1, 2**60), [56, 80]
        )
        fast = n.SimulationResult(plan, n.Status.FEASIBLE, 77, [56, 80])
        failed = n.SimulationResult(
            two_rank_step(79), n.Status.OUT_OF_MEMORY, diagnostic="rank 1"
        )
        ranking = self.backend.rank(workload, [slow, failed, fast])
        self.assertEqual([e.result for e in ranking.feasible], [fast, slow])
        self.assertEqual(ranking.feasible[0].tokens_per_second, Fraction(2 * 10**9, 77))
        self.assertIs(ranking.best_by_candidate["dp2"].result, fast)
        self.assertEqual(list(ranking.rejected), [failed])

    def test_failed_steps_have_no_throughput_or_best_plan(self):
        workload = n.Workload("uneven", [n.Microbatch([1], 1), n.Microbatch([2], 1)])
        failures = [
            n.SimulationResult(
                two_rank_step(79), n.Status.OUT_OF_MEMORY, diagnostic="rank 1"
            ),
            n.SimulationResult(
                two_rank_step(), n.Status.INCOMPLETE, diagnostic="budget"
            ),
        ]
        ranking = self.backend.rank(workload, failures)
        self.assertFalse(ranking.feasible)
        self.assertFalse(ranking.best_by_candidate)
        self.assertEqual(list(ranking.rejected), failures)
