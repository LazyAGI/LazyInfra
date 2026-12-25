"""Submission progress must follow dependencies even with one slot per rank."""
import unittest

from costmodel.common.contracts import StorageId
from costmodel.planning.ir import DependencyBuilder
from costmodel.planning.storage_plan import StorageObject
from costmodel.prediction import CostModel, predict
from costmodel.simulation.memory import PoolPolicy
from costmodel.simulation.simulator import Simulator
from tests.test_traffic import bind_probe, f5


def pair(depths=(1, 1), *, ordered=False, joint=False):
    builder = DependencyBuilder()
    attrs = dict(group=(0, 1), serial=0, runtime={"joint": True}) if joint else {}
    meta = "forward", 0, (0, 0)
    heads = [builder._add(r, "head", "submit" if joint else "original", meta, "control", attrs=attrs)
             for r in range(2)]
    for rank in range(2):
        source = builder._add(rank, "source", "original", ("forward", 1, (0, 0)), "control",
                              attrs=dict(lane=0 if ordered else 1))
        if not joint:
            builder.edges[heads[1-rank]][source] = "data"
    if joint:
        builder.edges[heads[0]][heads[1]] = "data"
    return bind_probe(builder, queue=builder.templates, terminals=heads, depths=depths)


def materialize(extra=0, staging=10**12):
    gib = 2**30
    builder = DependencyBuilder()
    queue, terminals, objects = [], [], {}
    for rank in range(2):
        def compute(name, ns):
            return builder._add(rank, name, "original", ("forward", 0, (0, 0)), "compute", attrs=dict(estimate_ns=ns))

        work, a, b = compute("work", 5), compute("a", 1), compute("b", 1)
        attrs = dict(lane=1, estimate_ns=3, schedule=dict(fetch_for=a), group=(0, 1), serial=0)
        fetch = builder._add(rank, "fetch", "submit", ("forward", 0, (0, 0)), "copy", attrs=attrs)
        queue.extend((work, fetch, a, b))
        terminals.append(b)
        builder.edges[a].update({work: "data", fetch: "data"})
        builder.edges[b].update({a: "data", fetch: "data"})
        for i, (key, size) in enumerate(((work, 70*gib), (fetch, 6*gib + rank*extra), (a, 4*gib))):
            sid = StorageId(rank, "device", i)
            uses = (fetch, a, b) if key == fetch else (key,)
            objects[sid] = StorageObject(sid, "buffer", size, key, uses)
    plan = bind_probe(builder, queue=queue, terminals=terminals, objects=objects, depths=(1, 1),
                      policy=dict(distance=1, staging_bytes=staging))
    pools = {(r, "device"):dict(capacity=80*gib, pools={"default":PoolPolicy(ideal=True)}) for r in range(2)}
    return Simulator(pools=pools).run(plan, dict(cycles=2))


class SubmissionTests(unittest.TestCase):
    def test_joint_prefetch_and_two_readers(self):
        for args, ns, expected in (((), 14, "trial"), ((1,), 20, "demand"), ((0, 1), 20, "demand")):
            record = materialize(*args)
            self.assertEqual((record.status, record.time_ns), ("COMPLETE", ns))
            fetches = [e for e in record.select("start") if e.instance.instruction.purpose == "submit"]
            self.assertEqual([e.detail["mode"] for e in fetches], [expected]*4)
            self.assertEqual(len(record.select("fallback")), 2 if args else 0)
            for e in record.select("register"):
                for s in e.detail["ports"].values():
                    if hasattr(s, "execution"):
                        self.assertEqual(s.execution.cycle, e.instance.cycle)
            for boundary in record.boundaries:
                self.assertFalse(any(p.blocks for p in boundary.state["pools"].values()))

    def test_cross_rank_bypass(self):
        for depths in ((1, 1), (2, 1), (1, 2)):
            plan = pair(depths)
            trace = Simulator().run(plan)
            self.assertEqual(trace.status, "COMPLETE", trace.failure)
            issued = [e.instance.instruction for e in trace.select("submit")]
            self.assertCountEqual(issued, plan.base.order)
            if depths == (1, 1):
                self.assertEqual(issued[:2], [plan.threads[0][0], plan.threads[1][1]])

    def test_hard_cycles_and_no_capacity(self):
        self.assertEqual(pair(ordered=True).reason, "cycle")
        self.assertEqual(pair(joint=True).reason, "joint_dependency")
        plan = pair()
        failure = Simulator(slots={("host", 0): 0}).run(plan).failure
        self.assertEqual(failure.reason, "unplaceable")
        source = plan.threads[1][1]
        trace = Simulator().run(plan, {"updates": ({"bindings": {source: {"signals": ("missing",)}}},)})
        self.assertEqual(trace.failure.reason, "unresolved")
        self.assertTrue(trace.select("stall"))

    def test_delayed_backward(self):
        result = predict(dict(f5(), training=dict(schedule=dict(delay_dw=True))), allow_static=True)
        record, = result.evaluation.records
        self.assertEqual(record.status, "COMPLETE")
        self.assertEqual(result.evaluation.step_ns, 7)
        self.assertTrue(record.select("dispatch"))
        backward = [e.instance.instruction.operation for e in record.select("start")
                    if e.instance.instruction.stage == "backward"]
        self.assertLess(backward.index("LinearDX"), backward.index("LinearDW"))

    def test_forward_delay_uses_declared_capability(self):
        raw = f5()
        kernels = {k["op"]: k for k in raw["catalogs"]["kernels"]}
        kernels["LinearDW"]["schedule"] = dict(delayable=False)
        kernels["Linear"]["schedule"] = dict(delayable=True)
        direct = predict(raw, allow_static=True)
        options = dict(training={}, streams=dict(movement="auto"))
        search = CostModel().optimize(direct.prepared, options, dict(candidates=3))
        self.assertEqual({p.schedule.policy["max_delay"] for p in search.plans.values()}, {0, 1, 2})
        self.assertTrue(all(ev.step_ns == 7 for ev in search.evaluations.values()))
        kernels["Linear"]["schedule"] = dict(unit=("W", 0, 0), splittable=False)
        self.assertEqual(predict(raw, allow_static=True).reason, "unit")

    def test_automatic_offload_and_baseline(self):
        raw = f5()
        raw.update(window="drain", training=dict(policy=dict(values=[dict(node=0, mode="offload")])))
        raw["hardware"]["devices"][0]["capabilities"].update(streams=dict(compute=1, copy=1), queue_depth=8)
        raw["catalogs"]["performance"]["mode"] = "mixed"
        for direction, traffic in (("H2D", "write"), ("D2H", "read")):
            peaks = {"g0.hbm."+traffic:32, "cpu.bandwidth":10}
            service = dict(key=dict(device="g0", transport="dma"), discrete=dict(engines=direction),
                           resources=list(peaks), peaks=peaks)
            raw["catalogs"]["exchanges"].append(dict(id=direction, version=1, kinds=[direction], service=service))
        direct = predict(raw, allow_static=True)
        model = CostModel()
        options = dict(training=raw["training"], streams=dict(movement="auto"))
        single = model.optimize(direct.prepared, options, dict(candidates=1))
        self.assertEqual(single.best_schedule.policy["movement"], "demand")
        self.assertTrue(single.frontier)
        result = model.optimize(direct.prepared, options, dict(candidates=9))
        self.assertEqual(len(result.evaluations), 9)
        self.assertFalse(result.formal)
        replay = model.replay(direct.prepared, direct.plan.base, result.best_schedule)
        self.assertEqual(replay.step_ns, 7)
        self.assertEqual(len(replay.records[0].select("reserve")), 1)
        self.assertIn(replay.summary, {v.summary for v in result.evaluations.values()})
