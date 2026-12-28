"""D08 host checkpoints and state retained across frame boundaries."""
from dataclasses import replace
from fractions import Fraction
from unittest import TestCase

from costmodel.common.contracts import NodeId, StorageId
from costmodel.hardware.performance import stages
from costmodel.planning.ir import DependencyBuilder
from costmodel.planning.storage_plan import StorageObject
from costmodel.simulation.run_record import Limits, ReplaySequence
from costmodel.simulation.simulator import Simulator
from tests.test_traffic import PROBE_HW, THEORY, bind_probe, emit, machine


class OrdinaryReplayTests(TestCase):
    def test_tied_timer_and_slot_names(self):
        graph = DependencyBuilder()
        emit(graph, "wait", 0, 1, timers=((65,),), host_slot=(65,))
        plan = bind_probe(graph)
        sim = Simulator(slots={b"A": 0, (65,): 1})
        sequence = dict(updates=[dict(timers={b"A": 2, (65,): 4})], cycles=2)
        for detail in (False, True):
            run = sim.run(plan, sequence, recording=dict(detail=detail))
            self.assertEqual((run.status, run.endpoints), ("COMPLETE", (5, 10)))
            self.assertEqual(dict(run.signals), {k: t for b in run.boundaries for k, t in b.terminals.items()})

    def test_exclusive_grid_and_invalid_replay_share_a_batch(self):
        graph = DependencyBuilder()
        grid = dict(blocks=4, sm=2, threads=32, registers=0, exclusive_sm=True)
        key = emit(graph, "job", 0, 5, discrete=grid)
        bad_wait = dict(bindings={key: {"wait": (1,)}})
        sequences = (dict(cycles=0), dict(updates=({"overflow": "false"},)), dict(updates=(bad_wait,)), None)
        *invalid, valid = Simulator(machine=machine()).run_many(bind_probe(graph), sequences)
        self.assertEqual([r.status for r in invalid], ["INVALID_INPUT"] * 3)
        self.assertEqual([e.detail["ctas"] for e in valid.select("residency")], [2, 2])
        self.assertEqual(valid.time_ns, 10)

    def test_collective_identity_uses_a_composite_serial(self):
        graph = DependencyBuilder()
        for occurrence in range(2):
            serial = (NodeId(0), 0, "original", 0, "collective", occurrence)
            attrs = dict(group=("region", (0, 1)), serial=serial,
                         runtime=dict(joint=True, duration_ns=3))
            for rank in range(2):
                graph._add(rank, "join", "original", ("forward", 0, (0, 0)), "control", attrs=attrs)
        record = Simulator().run(bind_probe(graph))
        self.assertEqual((record.status, record.time_ns), ("COMPLETE", 6))
        starts = [(event.time_ns, event.instance.instruction.rank) for event in record.select("start")]
        self.assertEqual(starts, [(0, 0), (0, 1), (3, 0), (3, 1)])

    def test_settlements_precede_all_notices_in_a_repricing_batch(self):
        graph = DependencyBuilder()
        delay = emit(graph, "delay", 0, 2)
        work = dict(name="shared", flops=0, bytes=43200, dtype="bf16")
        service = stages(0, (work,), dict(pp=2, world_size=2), PROBE_HW)
        # Both ranks use the same resource. The new entrant sorts first.
        emit(graph, "early", 0, None, 1, services=service)
        emit(graph, "late", 0, None, 0, services=service, after=(delay,))
        sim = Simulator(machine=machine(), performance=THEORY, compact=True)
        record = sim.run(bind_probe(graph), ReplaySequence(drain=True))
        self.assertEqual(record.status, "COMPLETE")
        events = [(change.kind, change.instance.instruction.operation if change.instance else None,
                   change.detail.get("speed"))
                  for change in record.changes if change.time_ns == 2
                  and change.kind in ("interval", "estimate", "stale")]
        self.assertEqual(events, [
            ("interval", "delay", None),
            ("interval", "early", None),
            ("estimate", "late", Fraction(5, 9)),
            ("estimate", "early", Fraction(5, 9)),
            ("stale", None, None),
        ])

    def test_logical_budget_stops_before_later_boundaries(self):
        graph = DependencyBuilder()
        emit(graph, "请求", 0, 3)
        plan = bind_probe(graph)
        sim = Simulator()
        unlimited = ReplaySequence(cycles=6, limits=Limits(host_bytes=2**30))
        complete = sim.run(plan, unlimited)
        self.assertEqual(complete.endpoints, (3, 6, 9, 12, 15, 18))
        cap = complete.stats["host_bytes"] // 2
        limited = replace(unlimited, limits=Limits(host_bytes=cap))
        visited = []
        failed, fresh = sim.run_many(plan, (limited, unlimited), stop_at=(visited.append, None))
        self.assertEqual((failed.status, failed.failure.reason), ("INCOMPLETE", "host_bytes"))
        self.assertLess(failed.stats["host_bytes"], failed.failure.actual)
        self.assertLessEqual(failed.stats["host_bytes"], cap)
        self.assertGreater(failed.failure.actual, cap)
        self.assertGreater(len(visited), 0)
        self.assertLess(len(visited), len(complete.boundaries))
        self.assertEqual(tuple(visited), failed.boundaries)
        self.assertEqual(fresh.fingerprint, complete.fingerprint)
        self.assertEqual(sim.native_stats["calls"], 1)
        self.assertEqual([job["callbacks"] for job in sim.native_stats["jobs"]], [len(visited), 0])

    def test_captured_memory_lives_through_last_reader(self):
        graph = DependencyBuilder()
        key = emit(graph, "allocate", 0, 1, capture=("timer", 0, "release"))
        emit(graph, "tail", 1, 5)
        sid = StorageId(0, "device", 0)
        obj = StorageObject(sid, "data", 4, key, (key,))
        timers = dict(release=3, trim=dict(ns=4, trim=(0, "device", "default")))
        plan = bind_probe(graph, objects={sid: obj})
        sequence = ReplaySequence((dict(timers=timers),), limits=Limits(host_bytes=2**30))
        record = Simulator().run(plan, sequence)
        self.assertEqual(record.status, "COMPLETE")
        snapshots = [(item.time_ns, item.detail["snapshot"]) for item in record.select("memory")]
        self.assertTrue(any(t == 1 and view.delayed for t, view in snapshots))
        self.assertTrue(any(t == 3 and not view.blocks for t, view in snapshots))
        self.assertEqual(tuple(event.time_ns for event in record.select("trim")), (4,))
        self.assertEqual(record.endpoints, (5,))
