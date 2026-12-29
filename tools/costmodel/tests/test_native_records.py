"""Independent D01 and JournalSummary checks across page and mmap boundaries."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from struct import pack
from unittest import TestCase

from costmodel.common.contracts import (ExecutionId, InstructionId, SignalId, _compact_json,
                                        _encode, digest)
from costmodel.planning.columns import MemoryLimit, memory_budget, native
from costmodel.simulation.event_kernel import IntervalProgress
from costmodel.simulation.native_records import run_record, restore
from costmodel.simulation.run_record import Boundary
from tests.native import probes
from tests.trace_fixture import TraceRecorder


def sample(n, mapped=True, detail=True):
    return run_record(probes.record_sample(n, mapped, detail)[0])


class RecordTests(TestCase):
    def test_invalid_sequence_does_not_abort_batch(self):
        from costmodel.planning.ir import DependencyBuilder
        from costmodel.simulation.simulator import Simulator
        from tests.test_traffic import bind_probe, emit

        graph = DependencyBuilder()
        emit(graph, "clock", 0, 5)
        plan = bind_probe(graph)
        sim = Simulator()
        batch = (dict(updates=[3]), dict(index=2**70), dict(limits={"time": 1}), {})
        runs = sim.run_many(plan, batch, stop_at=[None] * len(batch))
        self.assertEqual([r.status for r in runs], ["INVALID_INPUT", "INVALID_INPUT", "INCOMPLETE", "COMPLETE"])
        self.assertEqual(runs[-1].time_ns, 5)
        for config in ([], {"detail": 2}, {"destination": "other"}, {"journal": "bad"}):
            self.assertEqual(sim.run(plan, recording=config).status, "INVALID_INPUT")

    def test_recording_preserves_runtime_cycle_and_latest_waiters(self):
        from costmodel.planning.ir import DependencyBuilder
        from costmodel.simulation.run_record import Limits, ReplaySequence
        from costmodel.simulation.simulator import Simulator
        from tests.test_traffic import bind_probe, emit

        def record(simulator, plan, request, detail):
            policy = dict(detail=detail, journal="extended", destination="memory")
            result = simulator.run(plan, request, recording=policy)
            failure, = [event for event in result.changes if event.kind == "failure"]
            return result.failure, failure.detail["waiting"]

        graph = DependencyBuilder()
        left = emit(graph, "left", 0, 1)
        right = emit(graph, "right", 1, 1)
        plan = bind_probe(graph, policy={"fixed_submit": True})
        bindings = {left: {"wait": (right,)}, right: {"wait": (left,)}}
        for host in (None, 100_000_000):
            request = ReplaySequence((dict(bindings=bindings),), limits=Limits(host_bytes=host))
            full = record(Simulator(), plan, request, True)
            self.assertEqual((full[0].status, full[0].reason, len(full[1])), ("REJECTED", "deadlock", 2))
            self.assertEqual(record(Simulator(), plan, request, False), full)

        graph = DependencyBuilder()
        queue = [emit(graph, f"row{i}", i, duration, slots={"lane": 1})
                 for i, duration in enumerate((4, 3, 2))]
        plan = bind_probe(graph, queue=queue, policy={"fixed_submit": True})
        request = ReplaySequence(cancel_ns=5)
        full = record(Simulator(slots={"lane": 1}), plan, request, True)
        self.assertEqual(record(Simulator(slots={"lane": 1}), plan, request, False), full)
        holders, = [peers for node, peers in full[1].items() if isinstance(node, tuple)]
        self.assertEqual([peer.instruction for peer in holders], [queue[1]])

    def test_compact_batch_owns_elapsed_time_and_pre_failure_events(self):
        from unittest.mock import patch
        from costmodel.planning.ir import DependencyBuilder
        from costmodel.simulation import simulator
        from costmodel.simulation.run_record import ReplaySequence
        from tests.test_traffic import bind_probe, emit

        graph = DependencyBuilder()
        emit(graph, "clock", 0, 5)
        plan = bind_probe(graph)
        request = tuple(ReplaySequence(index=i) for i in range(2))
        runner = simulator.Simulator(compact=True)
        now = 0

        def advance(seconds):
            def stop(boundary):
                nonlocal now
                now += seconds
                return True
            return stop

        with patch.object(simulator, "monotonic", lambda: now):
            limit = simulator.RunBudget.wall_seconds
            self.assertEqual(limit, 600)
            for delay in (limit // 2, limit):
                both = (advance(delay), advance(delay))
                results = runner.run_many(plan, request, stop_at=both)
                self.assertEqual([item.failure for item in results], [None, None])
                self.assertEqual(runner.native_stats["calls"], 1)
            mixed = (advance(limit + 1), advance(1))
            rejected, complete = runner.run_many(plan, request, stop_at=mixed)
        self.assertEqual((rejected.time_ns, rejected.failure.reason), (5, "simulation_budget"))
        self.assertEqual([event.kind for event in rejected.changes][-2:], ["failure", "rollback"])
        self.assertIsNone(complete.failure)
        self.assertEqual(runner.native_stats["calls"], 1)

    def _initial_blocks(self):
        from costmodel.planning.exchange import ExchangePlans
        from costmodel.planning.ir import BasePlan, Blocks, RankIR
        from costmodel.planning.storage_plan import StoragePlan
        from tests import config

        raw = config("row-block")
        train = dict(raw["training"], cp=1, world_size=2, dp=2)
        blocks = Blocks(raw["hardware"])
        blocks.training = train
        terminals = []
        ranks = {r: RankIR(r, ()) for r in range(2)}
        for rank in ranks:
            blocks.origin = "source", "original"
            a = blocks.emit("W", rank, "control", 4, keep=True)
            b = blocks.emit("W", rank, "control", 8, keep=True)
            blocks.origin = "update", "control"
            row = blocks.emit("publish", rank, "control", 0, after=(a, b))
            key = InstructionId(rank, "update", None, "publish", row, None, "control")
            terminals.append(SignalId(key, "publish", None, "complete"))
        empty = StoragePlan.indexed({}, {}, {}, (), {})
        packed = replace(blocks.pack(terminals, ()), templates=empty)
        work = dict(sent=blocks.sent, received=blocks.received, static_execution=blocks.executed)
        base = BasePlan("initial", digest(train), ranks, blocks.messages, packed,
                        ExchangePlans((), {}), train, work, (), packed=packed)
        return base

    def test_packed_initial_reservation_observes_committed_generation(self):
        from costmodel.planning.executable import StreamBinder
        from costmodel.planning.schedule import Device, Domain, StreamSpec
        from costmodel.simulation.memory import PoolPolicy
        from costmodel.simulation.run_record import ReplaySequence
        from costmodel.simulation.simulator import Simulator

        base = self._initial_blocks()
        ranks = base.ranks
        devices = {r: Device((StreamSpec(),), 32) for r in ranks}
        schedule = Domain(base, devices, {}).make(range(6), bytes(6))
        plan = StreamBinder().bind(base, schedule)

        def simulate(limit, policy):
            pools = {(r, "device"): dict(capacity=limit, pools={"default": policy}) for r in ranks}
            return Simulator(compact=True, pools=pools).run(plan, ReplaySequence(drain=True))

        ideal = PoolPolicy(ideal=True)
        partial = simulate(4, ideal).failure.actual.actual
        self.assertEqual((partial.in_use, partial.pools["default"]["reserved"], len(partial.segments)),
                         (4, 0, 0))
        blocked = simulate(4, replace(ideal, blocking=True))
        self.assertEqual(blocked.failure.status, "REJECTED")
        self.assertEqual(len(blocked.failure.actual.actual.segments), 1)
        record = simulate(12, ideal)
        self.assertIsNone(record.failure)
        for rank in ranks:
            snap = record.peaks[rank, "device"]["snapshot"]
            self.assertEqual((snap.generation, snap.total), (2, 12))

    def test_grid_observation_uses_machine_order_and_explicit_names(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from costmodel.common.contracts import dumps
        from costmodel.planning.ir import DependencyBuilder
        from costmodel.simulation.simulator import Simulator
        from tests.test_traffic import THEORY, bind_probe, emit, machine

        for names, expected in (
            (("g0", "g1"), {1: 1}),
            (("b", "a"), {1: 1}),
            # In machine order b,g0,g2,z, ranks 0 and 1 both launch on g0.
            (("g2", "b", "z", "g0"), {0: 1, 1: 1, 2: 2, 3: 3}),
        ):
            hardware = machine(len(names))
            devices = {key: dict(spec, id=key) for key, spec in zip(names, hardware.devices.values())}
            runner = Simulator(machine=replace(hardware, devices=devices), performance=THEORY)
            builder = DependencyBuilder()
            for rank in range(len(names)):
                grid = dict(blocks=1, threads=32, registers=8) if rank in expected else {}
                emit(builder, "task", 0, 10, rank, discrete=grid)
            plan = bind_probe(builder)
            with self.subTest(names=names), TemporaryDirectory() as folder, patch.dict(os.environ):
                os.environ.pop("COSTMODEL_OBSERVE", None)
                original = runner.run(plan)
                self.assertEqual(original.status, "COMPLETE")
                path = Path(folder) / "events"
                os.environ["COSTMODEL_OBSERVE"] = str(path)
                self.assertEqual(dumps(original), dumps(runner.run(plan)))
                actual = {}
                for line in path.read_text().splitlines():
                    fields, _, placement = line.partition(" |")
                    if fields.split()[1] == "acquire" and placement:
                        actual[int(fields.split()[3])] = int(placement.split()[0])
                self.assertEqual(actual, expected)

    def test_multiqueue_stall_preserves_host_owners_without_logging(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from costmodel.common.contracts import dumps
        from costmodel.planning.executable import StreamBinder
        from costmodel.planning.schedule import Domain, HostDevice, StreamSpec
        from costmodel.simulation.memory import PoolPolicy
        from costmodel.simulation.run_record import ReplaySequence
        from costmodel.simulation.simulator import Simulator

        base = self._initial_blocks()
        devices = {r: HostDevice((StreamSpec(), StreamSpec()), 1, threads=(2*r, 2*r+1))
                   for r in base.ranks}
        schedule = Domain(base, devices, {}).make(range(6), bytes([0, 0, 1]*2),
                                                   owners=[0, 0, 1, 2, 2, 3])
        plan = StreamBinder().bind(base, schedule)
        pools = {(r, "device"): dict(capacity=12, pools={"default": PoolPolicy(ideal=True)})
                 for r in base.ranks}
        runner = Simulator(compact=True, pools=pools)
        request = ReplaySequence(drain=True)
        with TemporaryDirectory() as folder, patch.dict(os.environ):
            os.environ.pop("COSTMODEL_OBSERVE", None)
            record = runner.run(plan, request)
            self.assertEqual((record.status, record.failure.reason), ("REJECTED", "deadlock"))
            self.assertEqual(record.failure.causes, (1, 2, 1))
            stall, = [change for change in record.changes if change.kind == "stall"]
            self.assertEqual(tuple(stall.detail["waiting"][1]), (2,))
            self.assertEqual(tuple(stall.detail["waiting"][4]), (5,))
            self.assertEqual(tuple(stall.detail["holders"]), (("submit", 2), ("submit", 5)))
            os.environ["COSTMODEL_OBSERVE"] = str(Path(folder) / "observed.log")
            self.assertEqual(dumps(runner.run(plan, request)), dumps(record))

    def test_legacy_and_page_cuts(self):
        rows = [(0, 0, "register"), (5, 2**32 - 1, "finish")]
        counts, value = probes.record_journal(rows)
        self.assertEqual(value, sha256(pack("<QIBQIB", 0, 0, 0, 5, 2**32 - 1, 6)).hexdigest())
        self.assertEqual((counts[0], counts[6], sum(counts)), (1, 1, 2))
        with self.assertRaises(ValueError):
            probes.record_journal([(0, 2**32, "ready")])
        for n in (0, 255, 256, 257, 65535, 65536, 65537):
            full, summary = sample(n), sample(n, False, False)
            expected = sha256(b"".join(pack("<QIB", i, i, 3) for i in range(n))).hexdigest()
            self.assertEqual(full.stats["event_digest"], expected)
            self.assertEqual(full.stats, summary.stats)
            self.assertFalse(summary.changes)
            self.assertEqual(len(full.changes), n)
            self.assertEqual(full.changes.handle.pages, (n+255)//256)
            if n:
                self.assertEqual(full.changes[-1].detail["value"], n-1)
                for i in (0, 4, n-1):
                    change = full.changes[i]
                    self.assertEqual(full.changes.view(i), _compact_json(_encode(change)).encode())
        first = full.changes[0]
        events = tuple(replace(first, ordinal=i, time_ns=i, detail={"value": i})
                       for i in range(n))
        self.assertEqual(full.fingerprint, replace(full, changes=events).fingerprint)
        self.assertEqual(tuple(e.ordinal for e in full.changes[255:257]), (255, 256))

    def test_empty_archive_and_page_bounds(self):
        for mapped in (True, False):
            handle = sample(0, mapped).changes.handle
            with self.assertRaises(MemoryError):
                native.archive_result(handle, limit=1, pending=0, reserve=0)
            with self.assertRaises(IndexError):
                handle.wire_page(2**64-1)

    def test_distinct_keys_sharing_sort_order(self):
        trace = TraceRecorder("test", 0, "synthetic")
        keys = (("k", (65,)), ("k", b"A"), 5e-324, 0, 1e-307)
        for i, key in enumerate(keys):
            trace.record(i, "publish", key, signal=key)
        original = trace.seal(len(keys), {}, {})
        run = run_record(probes.record_replay(original, True, True)[0])
        self.assertEqual(run.fingerprint, original.fingerprint)
        for i, key in enumerate(keys):
            self.assertEqual(run.index[key], (i,))
            self.assertEqual(run.signals[key], i)
        self.assertEqual(run.signals[False], run.signals[0])

    def test_mapping_lifetime_reopen_and_damage(self):
        for mapped in (True, False):
            run = sample(770, mapped)
            changes = run.changes
            blocks = tuple(changes.blocks())
            column = memoryview(changes.handle.column(2, "time_ns"))
            view = changes.view(256)
            self.assertTrue(view.readonly and column.readonly and all(b.readonly for b in blocks))
            with self.assertRaises(TypeError):
                column[0] = 0
            changes.handle.evict()
            with ThreadPoolExecutor(3) as pool:
                seen = list(pool.map(changes.view, (768, 256, 1, 512, 769)))
            self.assertEqual(seen[1], view)
            for bad in (blocks[:-1], (*blocks[:-1], blocks[-1][:-1]),
                        (blocks[0], blocks[2], blocks[1], *blocks[3:])):
                with self.assertRaises(ValueError):
                    restore(bad)
            broken = bytearray(blocks[2])
            broken[-34] ^= 1
            with self.assertRaises(ValueError):
                restore((*blocks[:2], broken, *blocks[3:]))
            with memory_budget(1), self.assertRaises(MemoryLimit) as error:
                restore(blocks)
            self.assertEqual(error.exception.failure.reason, 'host_memory')
            self.assertEqual(restore(blocks, mapped=not mapped), run)
            del run, changes, blocks
            self.assertEqual(list(column), list(range(256, 512)))
            self.assertTrue(bytes(view).startswith(b'["record"'))

    def test_nested_tables_public_aliases_and_quota(self):
        trace = TraceRecorder("µ", 0, "synthetic")
        key = InstructionId(0, "fwd", None, "µ", 0, 0, "core")
        eid = ExecutionId("µ", 0, 0, 0, None, key)
        signal = SignalId(key, "publish", None, "done", eid)
        values = {i: i for i in range(128)}
        for i in range(270):
            values[64] = -i
            trace.record(i, "ready", eid, aliases=values, ratio=Fraction(i, 7),
                         test=(2**80, b"\0\xfe", None, -0., False, "\n🌊"))
        trace.record(270, "publish", eid, signal=signal)
        trace.boundaries.append(Boundary(270, 0, 0, {signal: 270}, {}))
        old = trace.seal(270, {}, {})
        handle, _ = probes.record_replay(old, True, True)
        self.assertTrue(memoryview(handle.column(1, "fragments")))
        run = restore(run_record(handle).changes.blocks())
        self.assertEqual(run.changes.handle.signature(), digest(old))
        self.assertEqual(run.fingerprint, old.fingerprint)
        self.assertEqual(run.select("ready", eid), old.select("ready", eid))
        self.assertIs(run.changes[-1].detail["signal"], next(iter(run.boundaries[0].terminals)))

    def test_memory_content_references_are_local_to_one_page(self):
        from costmodel.common.contracts import AllocationId
        from costmodel.simulation.memory import Block, MemorySnapshot

        trace = TraceRecorder("test", 0, "synthetic")
        keys = [AllocationId(0, "device", "default", i, 0, 1) for i in range(19)]
        table = {k: Block(k, 1, 1, None, "workspace", (), True, None, False) for k in keys}
        for i in range(257):
            k = keys[i % len(keys)]
            table[k] = replace(table[k], requested=i + 1, size=i + 1)
            total = sum(b.size for b in table.values())
            snap = MemorySnapshot(i, 0, "device", total, total, total, 0, total, 0, 0,
                                  {}, {}, table, (), (), i)
            trace.record(i, "memory", snapshot=snap)
        expected = trace.seal(256, {}, {})
        handle, _ = probes.record_replay(expected, True)
        self.assertEqual(handle.signature(), digest(expected))
        self.assertEqual(handle.fingerprint, expected.fingerprint)
        self.assertEqual(run_record(handle).changes[255:], expected.changes[255:])

    def test_snapshot_splices_preserve_wire_order_and_aliases(self):
        from costmodel.common.contracts import AllocationId
        from costmodel.simulation.memory import Block, MemorySnapshot, Segment

        trace = TraceRecorder("splice", 0, "synthetic")
        for i in range(265):
            device = int(i in (12, 259))
            domain = "host" if i in (8, 260) else "device"
            omit = (0, 3, 41, None, 0, 0, 17, 41, 1)[i % 9]
            active = [AllocationId(device, domain, "default", k, 0, 1)
                      for k in range(42) if k != omit]
            blocks = {k: Block(k, 1, 1, None, "tmp", (k.segment,), False, None, False)
                      for k in active}
            segments = {k.segment: Segment(k.pool, 1, ()) for k in active}
            delayed = tuple(active if i % 4 else reversed(active))
            n = len(active)
            snap = MemorySnapshot(i, device, domain, n, n, n, 0, n, 0, 0,
                                  {}, segments, blocks, delayed, (), i)
            trace.record(i, "memory", snapshot=snap)
        expected = trace.seal(264, {}, {})
        for mapped in (False, True):
            handle, _ = probes.record_replay(expected, mapped)
            self.assertEqual(handle.fingerprint, expected.fingerprint)
            self.assertEqual(handle.signature(), digest(expected))
            self.assertEqual(run_record(handle).changes[::-1], expected.changes[::-1])

    def test_activity_intersections(self):
        trace = TraceRecorder("a", 0, "synthetic")
        key = InstructionId(0, "fwd", None, "op", 0, None, "core")
        eid = ExecutionId("a", 0, 0, 0, None, key)
        trace.record(0, "register", eid)
        for a, b, speed, phase in ((0, 4, 1, "body"), (4, 7, 0, "body"), (7, 10, 1, "save")):
            part = IntervalProgress(eid, a, b, speed, {}, {}, 0, {})
            trace.record(b, "interval", eid, phase=phase, part=part)
        handle, _ = probes.record_replay(trace.seal(10, {}, {}), True)
        self.assertEqual(handle.overlap(2, 9), {0: ({("compute",): 2, ("save",): 2}, 0, 0)})
        self.assertEqual(handle.timeline(5, 10, 0), [2, 3])
        self.assertEqual(handle.timeline(4, 4, 0), [])
        self.assertEqual(handle.timeline(0, 0, 0), [0])
        self.assertEqual(handle.timeline(0, 10, 1), [])
        with self.assertRaises(ValueError):
            handle.overlap(9, 8)
