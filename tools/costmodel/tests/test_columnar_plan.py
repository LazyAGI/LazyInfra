"""Cross-check logical keys, raw operand order, and physical dispatch projections."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from costmodel.common.contracts import (
    InstructionId, MaterializationId, NodeId, ShardId, SignalId, StorageId, ValueId, ValueVersion,
    dumps, loads,
)
from costmodel.planning.exchange import ExchangePlans
from costmodel.planning.executable import PlanVerifier, StreamBinder
from costmodel.planning.ir import DependencyBuilder, RankIR, complete
from costmodel.planning.schedule import Device, Domain, StreamSpec
from costmodel.planning.storage_plan import StorageObject, StoragePlan
from tests.native import probes


def material(n):
    version = ValueVersion(ValueId(NodeId(n), "x"), (), 0, 0, "", "", "float32")
    return MaterializationId(ShardId(version, (), "", 0, (), ""), "device", "original")


def graph(*, allocate=True):
    builder = DependencyBuilder()
    meta = ("forward", None, (0, 0))
    m, n = material(0), material(1)
    a, b = (builder._add(0, "input", "original", meta, "compute", writes={"x": v}) for v in (m, n))
    c = builder._add(0, "consumer", "original", ("forward", 0, (0, 0)), "compute",
                     layer=0, block=0, reads={"a": m, "b": m, "c": n},
                     attrs=dict(runtime={"once": True}, schedule={"fixed": 66, "submit_ns": 8}))
    builder.edges[c].update({b: "data", a: "data"})
    sid = StorageId(0, "device", 0)
    storage = StoragePlan.indexed({sid: StorageObject(sid, "input", 40, a, (a, c))},
                                  {m: sid}, {}, (), {})
    if not allocate:
        storage = StoragePlan.indexed({}, {}, {}, (), {})
    return builder.finish("test", dict(terminals=(complete(c),)), storage, ExchangePlans((), {}),
                          SimpleNamespace(work={}), "synthetic", (a, b, c))


def bind(base):
    devices = {0: Device((StreamSpec(priorities=(-1,)),)*67, 4)}
    domain = Domain(base, devices, {})
    return StreamBinder().bind(base, domain.make(range(3), (0, 0, 66)))


class ColumnarPlanTests(TestCase):
    def test_explicit_rows_and_dispatch(self):
        base = graph()
        a, b, c = base.order
        rows = base.columns.handle
        self.assertEqual([rows.field(i, "id") for i in range(3)], [a, b, c])
        self.assertEqual(tuple(memoryview(rows.column("key_wave_valid"))), (0, 0, 1))
        self.assertEqual(probes.parents(rows, 2), (0, 0, 1))
        self.assertEqual(probes.readers(rows, 0), (2, 2))
        self.assertEqual(tuple(base.columns.deps(2)), (1, 0))
        self.assertEqual(probes.root(rows, "storage"), base.storage)
        self.assertEqual(memoryview(rows.column("high_masks"))[2], 4)
        self.assertEqual(base.columns.allowed[2], 1 << 66)
        self.assertEqual(base.columns.released[2], 40)
        self.assertEqual(probes.service(rows, 2)["attrs"]["runtime"], {"once": True})
        plan = bind(base)
        self.assertEqual(plan.native.predecessors(2), (1, 0))
        self.assertEqual(probes.successors(plan.native, 0), (1, 2))
        self.assertEqual(plan.native.priority(2), -1)
        self.assertEqual(probes.issuer(plan.native, 2), 0)
        self.assertEqual(plan.native.submit(2), 8)
        self.assertEqual(plan.ranks[0].launches[c].priority, -1)
        self.assertEqual(tuple(e.signal.instruction for e in plan.ranks[0].waits), (b, a))
        restored = PlanVerifier().checkExecutable(loads(dumps(plan)))
        self.assertEqual(restored, plan)
        self.assertEqual(restored.fingerprint, plan.fingerprint)
        self.assertEqual(dumps(restored), dumps(plan))

    def test_shared_profiles_and_distinct_signals(self):
        base = graph(allocate=False)
        first, second, user = base.ranks[0].instructions
        extra = SignalId(first.id, "other", 0, "complete")
        first = replace(first, provides=(*first.provides, extra))
        user = replace(user, requires=(*user.requires, extra))
        modified = replace(base, ranks={0: RankIR(0, (first, second, user))})
        plan = bind(modified)
        rows = plan.base.columns.handle
        self.assertEqual(rows.profiles, 2)
        self.assertEqual(tuple(memoryview(rows.representatives()).cast("I")), (0, 2))
        self.assertEqual(tuple(memoryview(rows.select_profiles([0])).cast("I")), (0, 1))
        self.assertEqual(probes.parents(rows, 2), (0, 0, 1, 0))
        self.assertEqual(probes.readers(rows, 0), (2, 2))
        ports = memoryview(rows.column("key_input"))
        self.assertEqual(ports[0], ports[1])
        self.assertNotEqual(ports[0], ports[3])
        self.assertEqual(rows.field(2, "requires"), user.requires)
        self.assertEqual(plan.native.predecessors(2), (1, 0))
        invalid = replace(first.id, operation="forged")
        self.assertNotIn(invalid, plan.base.instructions)
        self.assertIsInstance(plan.base.order[0], InstructionId)
        with self.assertRaises(KeyError):
            plan.ranks[0].launches[invalid]
