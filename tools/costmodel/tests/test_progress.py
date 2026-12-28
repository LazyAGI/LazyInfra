"""Submission progress must follow dependencies even with one slot per rank."""
from dataclasses import replace
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

from costmodel.common.contracts import StorageId, digest, dumps, loads
from costmodel.hardware.hardware import HardwareModel
from costmodel.planning.ir import DependencyBuilder, complete
from costmodel.planning.cp_sat import propose
from costmodel.planning.executable import PlanVerifier, StreamBinder
from costmodel.planning.schedule import HostDevice, SchedulePlanner, StreamSpec
from costmodel.planning.storage_plan import StorageObject
from costmodel.prediction import CostModel, predict
from costmodel.search.search import SearchSession
from costmodel.simulation.memory import PoolPolicy
from costmodel.simulation.simulator import Simulator
from tests.test_traffic import ProbeCase, bind_probe, emit, f5, machine, two_devices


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
        work = emit(builder, "work", 0, 5, rank)
        a, b = (emit(builder, name, 0, 1, rank) for name in ("a", "b"))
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


class HostQueueTests(ProbeCase):
    def test_priority_occupancy_and_wide_levels(self):
        raw = f5()
        caps = raw["hardware"]["devices"][0]["capabilities"]
        caps["streams"] = dict(compute=5)
        raw["budget"] = dict(solves=0, candidates=1)
        locked = dict(schedule=dict(locks=dict(priority={(0, 4): 0})))
        first = predict(dict(raw, training=locked), allow_static=True)
        self.assertIn((0, 4), first.plan.schedule.priorities)

        high = 2**62
        caps.update(priorities=[0, high], streams=dict(compute=2))
        for kernel, level in zip(raw["catalogs"]["kernels"], (0, high)):
            kernel["schedule"] = dict(priorities=[level])
        for solves in (0, 2):
            raw["budget"] = dict(solves=solves, candidates=2)
            result = predict(raw, allow_static=True)
            self.assertEqual(set(result.plan.schedule.priorities.values()), {0, high})
            self.assertEqual(result.coverage["solves"], solves)

    def test_malformed_schedule_and_device_fields(self):
        raw = dict(f5(), budget=dict(candidates=1))
        raw["training"] = dict(pipeline="1f1b", schedule=dict(pipeline="free"))
        self.assertEqual(predict(raw, allow_static=True).reason, "legacy_schedule")
        for policy in (dict(staging_bytes=-1), dict(fixed_submit="false"), dict(locks=dict(placement=[])),
                       dict(locks=dict(order=[(0, 1, 2)]))):
            raw["training"] = dict(schedule=policy)
            self.assertEqual(predict(raw, allow_static=True).status, "REJECTED")
        raw.pop("training")
        device = raw["hardware"]["devices"][0]
        caps = device["capabilities"]
        for fields in (dict(streams=dict(compute=-1, generic=1)), dict(priorities=[2**63]),
                       dict(queue_depth=2**64), dict(record_ns=2**64)):
            device["capabilities"] = dict(caps, **fields)
            self.assertEqual(predict(raw, allow_static=True).status, "REJECTED")

    def test_lock_merge_keeps_ordinal_types(self):
        raw = f5()
        model = CostModel()
        prepared = model.prepare(raw["task"], raw["hardware"], raw["catalogs"])
        for name in ("placement", "queues", "order", "submit"):
            def policy(key):
                value = {key: 0} if name in ("placement", "queues") else [(key, 1)]
                return dict(locks={name: value})
            options = dict(training=dict(schedule=policy(0)), streams=policy(False))
            self.assertIsNone(model.optimize(prepared, options, dict(candidates=1)).best_key)

    def test_priority_certificate_and_partial_locks(self):
        model = CostModel()
        raw = f5()
        caps = raw["hardware"]["devices"][0]["capabilities"]
        raw["hardware"]["hosts"][0].update(threads=[8, 4], cores=2)
        raw["task"]["conditions"]["simulation"] = dict(mode="drain")
        raw["budget"] = dict(candidates=1)
        for width in (1, 2):
            caps.update(host_queues=width, priorities=[0, 1], streams={"compute": 2}, queue_depth=4)
            first = predict(raw, allow_static=True)
            prepared, base, initial = first.prepared, first.plan.base, first.plan.schedule
            for old in (initial, replace(initial, order=b"", lanes=b"", gates=())):
                levels = {(0, 0): 1, (0, 1): 0}
                lock = loads(dumps(replace(old, priorities=levels)))
                self.assertNotEqual(lock.fingerprint, old.fingerprint)
                chosen = predict(raw, schedule=lock, allow_static=True)
                self.assertEqual(chosen.plan.schedule, lock)
                self.assertEqual(chosen.evaluation, model.replay(prepared, base, lock))
                self.assertEqual(chosen.evaluation.step_ns, 7)
                for launch in chosen.plan.ranks[0].launches.values():
                    self.assertEqual(launch.priority, levels[0, launch.stream])
                session = SearchSession(prepared, dict(training={}, schedule=lock), raw["budget"])
                self.assertEqual(session.run().best_key, lock.fingerprint)
                fixed = dict(locks=dict(priority={(0, 0): 0}))
                conflict = replace(lock, policy=fixed)
                self.assertEqual(model.replay(prepared, base, conflict).status, "REJECTED")
                for bad in (False, 0.0, 2, -1):
                    wrong = {(0, 0): bad, (0, 1): 0}
                    partial = dict(locks=dict(priority=wrong))
                    for invalid in (replace(old, priorities=wrong), replace(old, policy=partial)):
                        self.assertEqual(model.replay(prepared, base, invalid).status, "REJECTED")
                for wrong in ({(0, 0): 1}, {(False, 0): 1, (0, 1): 0}, {**levels, (0, 2): 0}):
                    self.assertEqual(model.replay(prepared, base, replace(old, priorities=wrong)).status, "REJECTED")

    def test_priority_drives_launch_arbitration(self):
        left = emit(self.builder, "left", 0, 3, slots={"slot": 1})
        right = emit(self.builder, "right", 1, 3, slots={"slot": 1})
        base = bind_probe(self.builder).base
        stream = StreamSpec(priorities=(0, 1))
        device = HostDevice((stream, stream), 2, threads=(4, 8))
        policy = dict(locks=dict(placement={left: 0, right: 1}, queues={left: 4, right: 8}))
        initial = SchedulePlanner(devices={0: device}, policy=policy).initial(base)
        for level, winner in ((0, left), (1, right)):
            lock = replace(initial, priorities={(0, 0): 1 - level, (0, 1): level})
            plan = StreamBinder().bind(base, lock)
            run = Simulator(slots={"slot": 1}).run(plan)
            self.assertEqual([e.instance.instruction for e in run.select("start") if e.time_ns == 0], [winner])
        program = plan.ranks[0]
        launches = dict(program.launches)
        launches[left] = replace(launches[left], priority=False)
        forged = replace(plan, ranks={0: replace(program, launches=launches)})
        self.assertEqual(PlanVerifier().checkExecutable(forged).reason, "priority")

    def domain(self, durations, lanes, policy=None):
        for i, (cost, lane) in enumerate(zip(durations, lanes)):
            attrs = dict(lane=lane, runtime=dict(duration_ns=1),
                         schedule=dict(fixed=lane, submit_ns=cost))
            self.builder._add(0, str(i), "original", ("forward", 0, (0, 0)), "compute", attrs=attrs)
        base = bind_probe(self.builder).base
        dev = HostDevice((StreamSpec(),) * 2, 4, threads=(9, 4))
        return SchedulePlanner(devices={0: dev}, policy=policy).domain(base)

    def test_earliest_issuer_and_full_queue_lock(self):
        domain = self.domain((7, 2, 5, 0), (0, 1, 1, 0))
        order = tuple(domain.ids)
        lock = domain.make(order, (0, 1, 1, 0))
        self.assertEqual(domain.owners(lock), {0:4, 1:9, 2:9, 3:4})
        alternate = replace(lock, queues={9:domain.columns.keys})
        bound = StreamBinder().bind(domain.base, loads(dumps(alternate)))
        self.assertEqual(bound.schedule, alternate)
        self.assertEqual(Simulator().run(bound).time_ns, 15)
        for queues in ({6:domain.columns.keys}, {4:domain.columns.keys[::-1]}, {4:()}):
            self.assertEqual(StreamBinder().bind(domain.base, replace(lock, queues=queues)).status, "REJECTED")

    def test_thread_and_fifo_identity_against_enumeration(self):
        for lanes, size in (((0, 0), 8), ((0, 1), 6)):
            self.builder = DependencyBuilder()
            domain = self.domain((5, 2), lanes)
            legal = {}
            for order, pair in product(permutations(domain.ids), product((4, 9), repeat=2)):
                lock = domain.make(order, lanes, owners=dict(enumerate(pair)))
                plan = StreamBinder().bind(domain.base, lock)
                record = Simulator().run(plan)
                self.assertEqual(record.status, "COMPLETE")
                legal[lock.fingerprint] = record.time_ns
            self.assertEqual(len(legal), size)
            seed = domain.initial()
            seen = [seed]
            for _ in range(size):
                next_lock, info = propose(domain, seed, seen, 2)
                if next_lock is None:
                    self.assertEqual(info["calls"], [("finish", "INFEASIBLE")])
                    break
                self.assertEqual(info["calls"][0], ("finish", "OPTIMAL"))
                self.assertNotIn(next_lock.fingerprint, {s.fingerprint for s in seen})
                seen.append(next_lock)
            self.assertEqual(set(legal), {s.fingerprint for s in seen})

    def test_window_pins_and_cross_thread_submit(self):
        policy = dict(threads={0:(9, 4)}, locks=dict(queues={0:9, 1:4}, submit=((0, 1),)))
        domain = self.domain((2, 2, 2, 2), (0, 1, 0, 1), policy)
        lock = domain.initial()
        with patch("costmodel.planning.cp_sat.WINDOW", 2):
            candidate, info = propose(domain, lock, [], 1, focus=(0, 1), blocked=(1,))
        self.assertNotIn("shared_issuer", info)
        self.assertEqual(domain.owners(lock), domain.owners(candidate))
        plan = StreamBinder().bind(domain.base, candidate)
        a, b = domain.columns.keys[:2]
        self.assertIn(a, plan.ranks[0].launches[b].host_after)
        self.assertEqual(Simulator().run(plan).status, "COMPLETE")
        forged = domain.make(lock.indices, lock.lanes, owners=dict.fromkeys(domain.ids, 4))
        self.assertEqual(StreamBinder().bind(domain.base, forged).reason, "thread")

    def test_legacy_projection_preserves_locked_fifo(self):
        domain = self.domain((2, 2), (0, 0), dict(locks=dict(order=((0, 1),))))
        lock = replace(domain.initial(), order=b"", lanes=b"")
        binder = StreamBinder()
        plan = binder.bind(domain.base, lock)
        self.assertEqual(Simulator().run(plan).status, "COMPLETE")
        a, b = domain.columns.keys
        reverse = replace(lock, streams={(0, 0):(b, a)})
        self.assertEqual(binder.bind(domain.base, reverse).reason, "lock")

    def test_window_beyond_oversized_group(self):
        for i in range(4):
            attrs = dict(schedule=dict(atomic="group")) if i < 3 else {}
            self.builder._add(0, str(i), "original", ("forward", 0, (0, 0)), "control", attrs=attrs)
        plan = bind_probe(self.builder)
        domain = SchedulePlanner(devices=plan.schedule.devices).domain(plan.base)
        with patch("costmodel.planning.cp_sat.WINDOW", 1):
            _, info = propose(domain, domain.initial(), [], 1, focus=(0,))
        self.assertEqual(info["nodes"], (3,))

    def test_joint_members_submit_on_shared_issuers(self):
        attrs = dict(group=(0, 1), serial=0, runtime=dict(joint=True), schedule=dict(submit_ns=3))
        meta = "forward", 0, (0, 0)
        members = [self.builder._add(r, "joint", "submit", meta, "control", attrs=attrs)
                   for r in range(2)]
        plan = bind_probe(self.builder)
        device = HostDevice((StreamSpec(),), 1, threads=(4, 9))
        policy = dict(locks=dict(submit=(members,)))
        domain = SchedulePlanner(devices={0:device, 1:device}, policy=policy).domain(plan.base)
        lock = domain.initial()
        self.assertEqual(domain.owners(lock), {0:4, 1:9})
        first = StreamBinder().bind(plan.base, lock)
        self.assertEqual(first.ranks[1].launches[members[1]].host_after, (members[0],))
        trace = Simulator().run(first)
        self.assertEqual([e.time_ns for e in trace.select("submit")], [0, 3])
        self.assertEqual([e.time_ns for e in trace.select("start")], [6, 6])
        second, info = propose(domain, lock, [lock], 1)
        self.assertEqual(len(info["calls"]), 1)
        self.assertEqual(Simulator().run(StreamBinder().bind(plan.base, second)).status, "COMPLETE")

    def test_native_threads_and_service_submission(self):
        raw = f5()
        raw["hardware"]["devices"][0]["capabilities"].update(
            host_queues=2, streams={"compute":2}, queue_depth=4)
        host = raw["hardware"]["hosts"][0]
        host.update(threads=[9, 4], cores=2)
        raw["task"]["conditions"]["simulation"] = dict(mode="drain")
        raw["budget"] = dict(candidates=1)
        first = predict(raw, allow_static=True)
        self.assertEqual(set(first.plan.threads), {4})
        for point in raw["catalogs"]["performance"]["points"]:
            point["fixed"][0] = 7
            point["groups"] = [[v + 7 for v in group] for group in point["groups"]]
        result = predict(raw, allow_static=True)
        self.assertEqual(set(result.plan.threads), {4, 9})
        self.assertEqual(CostModel().replay(result.prepared, result.plan.base, result.plan.schedule),
                         result.evaluation)
        for override in ((4, 9, 10), (4, 4), (0,), ()):
            raw["training"] = dict(schedule=dict(threads={0:override}))
            self.assertEqual(predict(raw, allow_static=True).status, "REJECTED")
        raw.pop("training")
        host.update(cores=1)
        self.assertEqual(predict(raw, allow_static=True).status, "INVALID_INPUT")

    def test_single_issuer_respects_hardware_and_full_lock(self):
        raw = f5()
        raw["hardware"]["hosts"][0].update(threads=[9, 4], cores=2)
        raw["task"]["conditions"]["simulation"] = dict(mode="drain")
        raw["budget"] = dict(candidates=1)
        caps = raw["hardware"]["devices"][0]["capabilities"]
        for explicit in (False, True):
            if explicit:
                caps.update(host_queues=1, host_threads=[9])
            first = predict(raw, allow_static=True)
            self.assertEqual(set(first.plan.threads), {9})
            replacement = replace(first.plan.schedule, queues={4:first.plan.threads[9]})
            replay = CostModel().replay(first.prepared, first.plan.base, loads(dumps(replacement)))
            if explicit:
                self.assertEqual(replay.reasons[0].reason, "thread")
                stale = replace(replacement, base="different topology")
                self.assertEqual(predict(raw, schedule=stale, allow_static=True).reason, "base")
                rejected = CostModel().replay(first.prepared, first.plan.base, stale)
                self.assertEqual(rejected.reasons[0].reason, "base")
            for policy in (dict(threads={0:4}), dict(locks=dict(queues={0:4}))):
                result = predict(dict(raw, training=dict(schedule=policy)), allow_static=True)
                if explicit:
                    self.assertEqual((replay.status, result.reason), ("REJECTED", "thread"))
                else:
                    for ev in (result.evaluation, replay):
                        events = ev.records[0].select("submit")
                        self.assertEqual({e.detail["thread"] for e in events}, {4})
        for ids in ([3], [True], [-1], [], [9, 4]):
            caps["host_threads"] = ids
            self.assertEqual(predict(raw, allow_static=True).status, "INVALID_INPUT")

    def test_numa_local_ids_and_shared_threads(self):
        raw = f5()
        two_devices(raw)
        hw = raw["hardware"]
        service = dict(key=dict(device="g0", transport="dma"), discrete=dict(engines="D2H"),
                       resources=["wire"], peaks=HardwareModel.build(hw).capacities)
        catalog = raw["catalogs"]
        catalog["exchanges"] = [dict(id="ring", version=1, service=service, count_bytes=0)]
        catalog["performance"] = dict(version="v1", mode="theory")
        for rule in catalog["kernels"]:
            rule["stages"] = [dict(totals={"g0.BF16":60}, peaks={"g0.BF16":1000}, effective={"g0.BF16":60})]
        host, = hw["hosts"]
        host.update(threads=[0], cores=1)
        raw["budget"] = dict(candidates=1)
        task = raw["task"]
        task["conditions"]["simulation"] = dict(mode="drain")
        task["global_batch"] = 2
        packs = task["load"]["sequences"][0]["updates"][0]["packs"]
        packs.append(dict(packs[0], sample="other"))
        raw["training"] = dict(D=2)
        shared = predict(raw, allow_static=True)
        self.assertEqual(shared.status, "ESTIMATED")
        self.assertEqual({k.rank for k in shared.plan.threads[0]}, {0, 1})
        second = dict(host, id="cpu1", numa=1)
        hw["devices"][1]["numa"] = second["id"]
        for workers in ((host, second), (second, host)):
            hw["hosts"] = workers
            split = predict(raw, allow_static=True)
            self.assertEqual(split.status, "ESTIMATED")
            self.assertEqual(split.prepared.machine.thread_ids, {("cpu",0):0, ("cpu1",0):1})
            self.assertEqual(split.plan.schedule.single_threads, {0:0, 1:1})
            self.assertEqual(CostModel().replay(split.prepared, split.plan.base, split.plan.schedule),
                             split.evaluation)

    def test_thread_sets_narrow_without_losing_locks(self):
        raw = f5()
        raw["hardware"]["devices"][0]["capabilities"].update(host_queues=3)
        raw["hardware"]["hosts"][0].update(threads=[4, 8, 10], cores=3)
        raw["task"]["conditions"]["simulation"] = dict(mode="drain")
        model = CostModel()
        prepared = model.prepare(raw["task"], raw["hardware"], raw["catalogs"])

        def search(requested, extra):
            training = dict(schedule=dict(threads={0:requested}))
            options = dict(training=training, streams=dict(threads={0:extra}))
            return SearchSession(prepared, options, dict(candidates=1))

        original = search([8, 4], [4, 8])
        result = original.run()
        resumed = search([4, 8], [8, 4])
        resumed.restore(loads(dumps(original.snapshot())))
        self.assertEqual(resumed.run().best_key, result.best_key)
        for requested, extra in (([8, 4], 4), (4, [4, 8]), ([8, 4], [10, 4])):
            plan, = search(requested, extra).run().plans.values()
            self.assertEqual(plan.schedule.policy["threads"], {0:4})
            changed = replace(plan.schedule, queues={8:plan.threads[4]}, policy={})
            self.assertEqual(model.replay(prepared, plan.base, changed).status, "REJECTED")
        for invalid in (10, [], [4, 4], [4, 3], [4, False]):
            self.assertEqual(search([4, 8], invalid).run().coverage["evaluated"], 0)


class SubmissionTests(ProbeCase):
    def test_pause_and_cancel_settle_elapsed_work(self):
        emit(self.builder, "work", 0, 9, demands={"bus": 10},
             pause=dict(at=3, save=1, restore=2))
        plan = bind_probe(self.builder)
        for compact in (False, True):
            simulator = Simulator(compact=compact, capacity={"bus": 10})
            record = simulator.run(plan)
            self.assertEqual((record.status, record.time_ns), ("COMPLETE", 12))
            self.assertEqual(record.stats["resource_utilization"]["bus"], 3 / 4)
            cancelled = simulator.run(plan, dict(cancel_ns=2))
            self.assertEqual(cancelled.failure.reason, "cancelled")
            self.assertEqual(cancelled.stats["resource_utilization"]["bus"], 1)

    def test_resident_bytes_precede_an_unrelated_launch(self):
        reader = emit(self.builder, "read", 0, 3)
        anchor = emit(self.builder, "late", 1, 1, after=(reader,))
        weight, output = (StorageId(0, "device", i) for i in range(2))
        objects = {weight: StorageObject(weight, "weight", 7, anchor, (reader,), True),
                   output: StorageObject(output, "workspace", 5, reader, (reader,))}
        plan, domain = self.domain(objects=objects, states={(0, "w", "weight"): weight})
        base = loads(dumps(plan.base))
        self.assertEqual(replace(base, ranks={False: base.ranks[0]}).verified.reason, "rank")
        for uses in ((), (anchor,), (reader, reader)):
            changed = dict(objects)
            changed[output] = replace(objects[output], release=uses)
            storage = replace(base.storage, objects=changed)
            self.assertEqual(replace(base, storage=storage).verified.reason, "storage")
        hw = machine(1)
        size = next(iter(hw.devices.values()))["memory"]
        for budget, outcome in ((11, "INFEASIBLE"), (12, "OPTIMAL")):
            domain.reserve = size - budget
            proposal, info = propose(domain, domain.initial(), [], 1, machine=hw)
            self.assertEqual(info["calls"], [("finish", outcome)])
            self.assertEqual(proposal is None, budget == 11)
            run = Simulator(pools={(0, "device"): dict(capacity=budget)}).run(plan)
            self.assertEqual(run.status, "REJECTED" if budget == 11 else "COMPLETE")
            self.assertEqual(run.peaks[0, "device"]["live"], 7 if budget == 11 else 12)

    def test_resident_owners_are_atomic_across_ranks_and_reused(self):
        states, objects = {}, {}
        for rank in range(2):
            reader = emit(self.builder, "read", 0, 2, rank)
            writer = emit(self.builder, "write", 0, 1, rank, after=(reader,))
            sid, update = (StorageId(rank, "device", i) for i in range(2))
            states[rank, "a", "buffer"] = states[rank, "b", "buffer"] = sid
            objects[sid] = StorageObject(sid, "buffer", 7, writer, (reader,), True)
            objects[update] = StorageObject(update, "retained_weight", 4, writer, (), True)
        plan = bind_probe(self.builder, objects=objects, states=states)
        pools = {(r, "device"): dict(capacity=11) for r in range(2)}
        result = Simulator(pools=pools).run(plan, dict(cycles=2))
        self.assertEqual(result.status, "COMPLETE")
        allocated = result.select("allocate")
        self.assertCountEqual([e.detail["storage"] for e in allocated], objects)
        self.assertEqual([e.time_ns for e in allocated], [0, 0, 2, 2])
        pools[1, "device"].update(capacity=6)
        rejected = Simulator(pools=pools).run(plan)
        self.assertFields(rejected, status="REJECTED", time_ns=0)
        self.assertEqual(rejected.failure.reason, "physical")
        self.assertFalse(rejected.select("allocate"))
        self.assertEqual([peak["live"] for peak in rejected.peaks.values()], [0, 0])

    def test_region_initial_reservations_include_the_host(self):
        root = emit(self.builder, "input", 0, 5)
        writer = emit(self.builder, "convert", 0, 1, after=(root,))
        categories = ("parameter", "gradient", "optimizer", "host", "retained_weight")
        objects = {}
        for i, kind in enumerate(categories):
            sid = StorageId(0, "host" if kind == "host" else "device", i)
            objects[sid] = StorageObject(sid, kind, 4, writer, (), True)
        plan = bind_probe(self.builder, objects=objects)
        for capacity in (3, 4):
            pools = {(0, "host"): dict(capacity=capacity), (0, "device"): dict(capacity=16)}
            run = Simulator(pools=pools).run(plan)
            if capacity == 3:
                self.assertFields(run, status="REJECTED", time_ns=0)
                self.assertEqual(run.failure.actual.location[:2], (0, "host"))
                self.assertFalse(run.select("start"))
            else:
                self.assertFields(run, status="COMPLETE", time_ns=6)
                self.assertEqual([e.time_ns for e in run.select("allocate")], [0, 0, 0, 0, 5])

    def host_plan(self, specs, depth, *, terminals=None):
        builder = DependencyBuilder()
        keys = []
        for name, lane, submit, duration, wait in specs:
            signals = () if wait is None else (complete(keys[wait]),)
            attrs = dict(lane=lane, runtime=dict(duration_ns=duration),
                         schedule=dict(fixed=lane, submit_ns=submit, wait_device=signals))
            keys.append(builder._add(0, name, "original", ("forward", 0, (0, 0)), "compute", attrs=attrs))
        final = keys if terminals is None else tuple(keys[i] for i in terminals)
        plan = bind_probe(builder, queue=keys, depths=(depth,), terminals=final)
        device = HostDevice(plan.schedule.devices[0].streams, depth, threads=(10, 11))
        domain = SchedulePlanner(devices={0: device}).domain(plan.base)
        order = tuple(domain.index[k] for k in keys)
        lanes = tuple(builder.templates[k].attrs["lane"] for k in domain.columns.keys)
        lock = domain.make(order, lanes)
        return StreamBinder().bind(plan.base, lock), keys

    def test_host_threads_share_rank_depth_and_preserve_streams(self):
        for depth, lane, ns in ((1, 1, 19), (2, 1, 12), (2, 0, 19)):
            plan, keys = self.host_plan((("x", 0, 7, 1, None), ("y", lane, 11, 1, None)), depth)
            self.assertEqual(dict(plan.threads), {10: (keys[0],), 11: (keys[1],)})
            record = Simulator().run(plan)
            self.assertEqual((record.status, record.time_ns), ("COMPLETE", ns))
            for kind in ("register", "submit", "submitted"):
                self.assertEqual({e.instance.instruction: e.detail["thread"] for e in record.select(kind)},
                                 dict(zip(keys, (10, 11))))
            self.assertEqual([e.detail["position"] for e in record.select("register")], [0, 0])
            self.assertEqual([e.time_ns for e in record.select("submit")], [0, ns - 12])
            self.assertEqual([e.time_ns for e in record.select("submitted")], [7, ns - 1])
            restored = StreamBinder().bind(plan.base, loads(dumps(plan.schedule)))
            self.assertEqual(Simulator().run(restored), record)

    def test_multiqueue_early_boundary_respects_previous_stream_tail(self):
        plan, (head, work, tail) = self.host_plan(
            (("head", 0, 7, 1, None), ("work", 1, 1, 13, None), ("tail", 0, 1, 1, 1)),
            2, terminals=(0,))
        self.assertEqual(dict(plan.threads), {10: (head,), 11: (work, tail)})
        run = Simulator().run(plan, dict(cycles=3))
        self.assertEqual(run.status, "COMPLETE", run.failure)
        for kind in ("submit", "submitted", "start"):
            lane = [(e.instance.cycle, e.instance.instruction) for e in run.select(kind)
                    if e.instance.instruction != work]
            self.assertEqual(lane, [(cycle, key) for cycle in range(3) for key in (head, tail)])
        times = {(e.instance.cycle, e.instance.instruction, e.kind): e.time_ns for e in run.changes
                 if e.kind in ("submit", "submitted", "finish")}
        for cycle in range(3):
            self.assertLessEqual(times[cycle, work, "finish"], times[cycle, tail, "submit"])
            if cycle:
                self.assertLessEqual(times[cycle-1, tail, "submitted"], times[cycle, head, "submit"])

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

    def test_submit_locks_during_host_bypass(self):
        for schema, depths, locked in product(("D06.v1", "Schedule.v2"), product((1, 2), repeat=2),
                                              ((0,), (1,), (0, 1))):
            with self.subTest(schema=schema, depths=depths, locked=locked):
                plan = pair(depths)
                policy = dict(locks=dict(submit=tuple(plan.threads[r] for r in locked)))
                training = dict(plan.base.training, schedule=policy)
                base = replace(plan.base, training=training, config=digest((plan.base.task, training)))
                lock = replace(plan.schedule, schema=schema, policy=policy, base=base.fingerprint)
                bound = StreamBinder().bind(base, lock)
                trace = Simulator().run(bound)
                if depths == (1, 1) and len(locked) == 2:
                    self.assertEqual(trace.failure.reason, "deadlock")
                else:
                    self.assertEqual(trace.status, "COMPLETE", trace.failure)
                submitted = [event.instance.instruction for event in trace.select("submit")]
                for rank in locked:
                    issued = tuple(k for k in submitted if k.rank == rank)
                    self.assertEqual(issued, plan.threads[rank][:len(issued)])
                reverse = dict(lock.queues)
                reverse[locked[0]] = reverse[locked[0]][::-1]
                self.assertEqual(StreamBinder().bind(base, replace(lock, queues=reverse)).reason, "lock")

    def test_device_signal_allows_cross_stream_bypass(self):
        source = emit(self.builder, "source", 1, 4)
        attrs = dict(lane=0, schedule=dict(wait_device=(complete(source),)))
        gate = self.builder._add(0, "gate", "original", ("forward", 0, (0, 0)), "control", attrs=attrs)
        follower = emit(self.builder, "follower", 1, 1)
        plan = bind_probe(self.builder, queue=(source, gate, follower), depths=(1,))
        device = replace(plan.schedule.devices[0], streams=(StreamSpec(),) * 4)
        policy = dict(locks=dict(priority={(0, 3): 0}))
        initial = SchedulePlanner(devices={0: device}, policy=policy).initial(plan.base)
        self.assertIn((0, 3), StreamBinder().bind(plan.base, initial).schedule.priorities)
        queue = (gate, source, follower)
        binder = StreamBinder()
        for schema in ("Schedule.v2", "D06.v1"):
            lock = replace(plan.schedule, queues={0: queue}, schema=schema, policy=dict(fixed_submit=False))
            if schema == "D06.v1":
                # Full record and lock fingerprints from the 1bf25ee writer.
                lock = replace(lock, base="be21bcb775bea6751fe0192088fbce34bd5842d2b042bb84e740683a59501046")
                self.assertEqual(lock.fingerprint, "af391420cfc045bb28599eb77967eff133185202f88466515889db6436a7ead5")
            trace = Simulator().run(binder.bind(plan.base, lock))
            self.assertEqual(trace.status, "COMPLETE")
            self.assertEqual([(e.instance.instruction, e.time_ns) for e in trace.select("submit")],
                             [(source, 0), (follower, 0), (gate, 4)])
            for policy in (dict(fixed_submit=True), dict(locks=dict(submit=((gate, source),)))):
                self.assertEqual(binder.bind(plan.base, replace(lock, policy=policy)).reason, "cycle")
        domain = SchedulePlanner(devices=plan.schedule.devices).domain(plan.base)
        placement = plan.schedule.placement
        lanes = [placement[k][1] for k in plan.base.order]
        ordinal = domain.make(tuple(map(domain.index.get, queue)), lanes)
        self.assertTrue(ordinal.fixed_submit)
        self.assertEqual(binder.bind(plan.base, ordinal).reason, "cycle")

    def test_fixed_submission_is_inherited_by_both_queue_formats(self):
        plan = pair()
        training = dict(plan.base.training, schedule=dict(fixed_submit=True))
        base = replace(plan.base, training=training, config=digest((plan.base.task, training)))
        for schema, policy in product(("Schedule.v2", "D06.v1"), ({}, training["schedule"])):
            lock = replace(plan.schedule, base=base.fingerprint, schema=schema, policy=policy)
            bound = StreamBinder().bind(base, lock)
            self.assertTrue(bound.schedule.policy["fixed_submit"])
            trace = Simulator().run(bound)
            self.assertEqual(trace.failure.reason, "deadlock")
            self.assertEqual([e.instance.instruction for e in trace.select("submit")],
                             [queue[0] for queue in plan.threads.values()])
            conflict = replace(lock, policy=dict(fixed_submit=False))
            self.assertEqual(StreamBinder().bind(base, conflict).reason, "lock")

    def test_early_submit_with_device_wait(self):
        model = CostModel()
        raw = f5()
        raw["task"]["conditions"]["simulation"] = dict(mode="drain")
        locks = dict(submit=[(7, 6)], placement={6: 0, 7: 1})
        training = raw["training"] = dict(schedule=dict(locks=locks, fixed_submit=True))
        budget = raw["budget"] = dict(candidates=2, solves=1)
        for depth in (1, 2, 8):
            caps = raw["hardware"]["devices"][0]["capabilities"]
            caps.update(streams=dict(compute=2), queue_depth=depth)
            prepared = model.prepare(raw["task"], raw["hardware"], raw["catalogs"])
            search = model.optimize(prepared, dict(training=training), budget)
            direct = predict(raw, allow_static=True)
            self.assertEqual(search.coverage["solves"], 1)
            if depth == 1:
                self.assertEqual(direct.reason, "no_feasible_plan")
                failed, = search.evaluations.values()
                self.assertEqual(failed.records[0].failure.reason, "deadlock")
                self.assertIsNone(failed.step_ns)
                continue
            self.assertEqual((direct.status, direct.evaluation.step_ns), ("ESTIMATED", 7))
            self.assertEqual(direct.plan, search.plans[search.best_key])
            self.assertEqual(len(search.evaluations), 2)
            for key, evaluation in search.evaluations.items():
                plan = search.plans[key]
                self.assertEqual(model.replay(prepared, plan.base, plan.schedule), evaluation)
                self.assertEqual(evaluation.step_ns, 7)
                producer, consumer = plan.base.order[6:8]
                for event, expected in (("submit", (consumer, producer)), ("start", (producer, consumer))):
                    actual = evaluation.records[0].select(event)
                    self.assertEqual(tuple(e.instance.instruction for e in actual
                                           if e.instance.instruction in expected), expected)

    def test_common_order_preserves_fifo_before_reversing_distinct_streams(self):
        for reverse in (False, True):
            graph = DependencyBuilder()
            producer = emit(graph, "producer", 0, 3)
            consumer = emit(graph, "consumer", 0, 3, after=(producer,))
            trigger = emit(graph, "trigger", 1, 1)
            host = [(trigger, producer)]
            lanes = {producer: 0, consumer: 0, trigger: 1}
            if reverse:
                source = emit(graph, "source", 2, 2)
                reader = emit(graph, "reader", 3, 2, after=(source,))
                host.append((reader, source))
                lanes.update({source: 2, reader: 3})
            plan = bind_probe(graph)
            policy = dict(locks=dict(submit=host, placement=lanes))
            domain = SchedulePlanner(devices=plan.schedule.devices, policy=policy).domain(plan.base)
            first = domain.initial()
            second, info = propose(domain, first, [], 1)
            self.assertEqual(info["calls"], [("finish", "OPTIMAL")])
            for lock in (first, second):
                run = Simulator().run(StreamBinder().bind(plan.base, lock))
                self.assertEqual((run.status, run.time_ns), ("COMPLETE", 6))
                submits = [e.instance.instruction for e in run.select("submit")]
                for a, b in (*host, (producer, consumer)):
                    self.assertLess(submits.index(a), submits.index(b))

    def test_two_layer_reverse_submissions_across_window(self):
        source = emit(self.builder, "source", 0, 1)
        middle = emit(self.builder, "middle", 1, 2, after=(source,))
        sink = emit(self.builder, "sink", 2, 3, after=(middle,))
        plan = bind_probe(self.builder)
        policy = dict(locks=dict(submit=((sink, middle), (middle, source))))
        domain = SchedulePlanner(devices=plan.schedule.devices, policy=policy).domain(plan.base)
        seed = domain.initial()
        self.assertEqual(seed.queues[0], (sink, middle, source))
        with patch("costmodel.planning.cp_sat.WINDOW", 2):
            edges = (domain.index[source], domain.index[sink])
            other, info = propose(domain, seed, [seed], 1, focus=edges)
            self.assertEqual(info["calls"], [("finish", "OPTIMAL")])
        for lock in (seed, other):
            self.assertEqual(lock.queues[0], seed.queues[0])
            self.assertEqual(len(set(lock.lanes)), 3)
            run = Simulator().run(StreamBinder().bind(plan.base, lock))
            self.assertEqual(run.time_ns, 6)
            self.assertEqual(tuple(e.instance.instruction for e in run.select("start")), (source, middle, sink))
        cycle = domain.make(seed.indices, bytes(3))
        self.assertEqual(StreamBinder().bind(plan.base, cycle).reason, "cycle")

    def test_shared_thread_respects_submit_locks_across_devices(self):
        def run(depths, order, locks, fixed=False):
            plan = pair(depths)
            keys = {k.operation + str(k.rank): k for k in plan.base.order}
            edges = tuple((keys[a], keys[b]) for a, b in locks)
            policy = dict(threads={0: 8, 1: 8}, locks=dict(submit=edges), fixed_submit=fixed)
            lock = replace(plan.schedule, policy=policy, queues={8: tuple(keys[name] for name in order)})
            bound = StreamBinder().bind(plan.base, lock)
            trace = Simulator().run(bound)
            issued = [event.instance.instruction for event in trace.select("submit")]
            for a, b in edges:
                if b in issued:
                    self.assertLess(issued.index(a), issued.index(b))
            return trace

        order = ("head1", "source1", "source0", "head0")
        edge = (("source1", "source0"),)
        self.assertEqual(run((1, 1), order, edge).status, "COMPLETE")
        self.assertEqual(run((1, 1), order, edge, fixed=True).failure.reason, "deadlock")
        order = ("head1", "source1", "head0", "source0")
        self.assertEqual(run((1, 1), order, (("source1", "head0"),)).status, "COMPLETE")
        order = ("head0", "head1", "source0", "source1")
        chain = tuple(zip(order, order[1:]))
        trace = run((1, 2), order, chain)
        self.assertEqual(trace.failure.reason, "deadlock")
        self.assertEqual(trace.failure.causes[0], trace.failure.causes[-1])
        stall, = trace.select("stall")
        self.assertEqual([stall.detail["limits"]["host", rank] for rank in (0, 1)], [1, 2])
        self.assertEqual(run((2, 2), order, chain).status, "COMPLETE")

    def test_stream_heads_and_queue_recycling(self):
        def run(depths, placement, order, locks, data=(), fixed=False):
            builder = DependencyBuilder()
            keys = [emit(builder, str(i), lane, None, rank) for i, (rank, lane) in enumerate(placement)]
            for a, b in data:
                builder.edges[keys[b]][keys[a]] = "data"
            plan = bind_probe(builder, queue=keys, depths=depths)
            edges = tuple((keys[a], keys[b]) for a, b in locks)
            policy = dict(threads=dict.fromkeys(range(len(depths)), 8), locks=dict(submit=edges),
                          fixed_submit=fixed)
            lock = replace(plan.schedule, policy=policy, queues={8: tuple(keys[i] for i in order)})
            record = Simulator().run(StreamBinder().bind(plan.base, lock))
            issued = [event.instance.instruction for event in record.select("submit")]
            for stream in lock.streams.values():
                actual = tuple(k for k in issued if k in stream)
                self.assertEqual(actual, stream[:len(actual)])
            for a, b in edges:
                if b in issued:
                    self.assertLess(issued.index(a), issued.index(b))
            return record

        for fixed in (False, True):
            placement = ((0, 0), (0, 0), (1, 0), (1, 0))
            record = run((1, 2), placement, range(4), ((1, 2),), fixed=fixed)
            self.assertEqual(record.status, "COMPLETE", record.failure)
            for depth in (1, 2, 3):
                record = run((depth,), ((0, 0), (0, 0), (0, 1)), (2, 0, 1), ((2, 0),), ((1, 2),), fixed)
                if depth == 1:
                    self.assertEqual(record.failure.reason, "deadlock")
                else:
                    self.assertEqual(record.status, "COMPLETE", record.failure)

        # Rank 2 can submit only after both slots on rank 0 hold commands 1 and 2.
        placement = ((0, 0), (0, 1), (0, 1), (1, 0), (2, 0))
        record = run((2, 1, 1), placement, (0, 3, 1, 2, 4), ((3, 1), (2, 4)), ((4, 0), (4, 1), (4, 3)))
        self.assertEqual(record.status, "COMPLETE", record.failure)
        self.assertEqual([event.instance.instruction.operation for event in record.select("submit")],
                         ["3", "1", "2", "4", "0"])

    def test_host_wait_and_joint_start_block_speculation(self):
        def run(order, locks=()):
            plan = bind_probe(self.builder, queue=order, depths=(1, 2))
            policy = dict(threads={0: 8, 1: 8}, locks=dict(submit=locks))
            lock = replace(plan.schedule, queues={8: order}, policy=policy)
            trace = Simulator().run(StreamBinder().bind(plan.base, lock))
            self.assertEqual(trace.status, "COMPLETE", trace.failure)
            return {kind: {e.instance.instruction: e.time_ns for e in trace.select(kind)}
                    for kind in ("submit", "start", "finish")}

        work = emit(self.builder, "work", 1, 7)
        peer = emit(self.builder, "peer", 1, 2, rank=1)
        head = emit(self.builder, "head", 0, 1, after=(peer,))
        meta = ("forward", 0, (0, 0))
        attrs = dict(lane=0, schedule=dict(wait_device=(complete(work),)))
        gate = self.builder._add(1, "gate", "original", meta, "control", attrs=attrs)
        events = run((head, work, gate, peer), ((gate, peer),))
        self.assertLessEqual(events["finish"][work], events["submit"][gate])
        self.assertLessEqual(events["submit"][gate], events["submit"][peer])

        self.builder = DependencyBuilder()
        work = emit(self.builder, "work", 1, 7)
        attrs = dict(lane=0, group=(0, 1), serial=0, runtime=dict(joint=True))
        a, b = (self.builder._add(rank, "joint", "submit", meta, "control", attrs=attrs)
                for rank in (0, 1))
        self.builder.edges[b][work] = "data"
        events = run((a, work, b))
        self.assertEqual(events["start"][a], events["start"][b])
        self.assertLessEqual(events["finish"][work], events["start"][a])

    def test_early_boundary_keeps_late_readers_and_queue_order(self):
        for rank, fixed, early in product((0, 1), (False, True), (False, True)):
            graph = DependencyBuilder()
            first = emit(graph, "first", 0, 1)
            work = emit(graph, "work", 1, 5, rank)
            attrs = dict(lane=0, schedule=dict(wait_device=(complete(work),)), runtime=dict(wait=(first,)))
            last = graph._add(rank, "last", "original", ("forward", 0, (0, 0)), "control", attrs=attrs)
            plan = bind_probe(graph, queue=(first, work, last), depths=(2, 2),
                              terminals=(first,) if early else (first, last), policy=dict(fixed_submit=fixed))
            record = Simulator().run(plan, dict(cycles=3))
            self.assertEqual(record.status, "COMPLETE", record.failure)
            issued = [(e.instance.cycle, e.instance.instruction) for e in record.select("submit")]
            self.assertEqual(len(issued), 9)
            self.assertEqual(len(record.select("finish")), 9)
            self.assertEqual(len(record.boundaries), 3)
            if rank and early:
                self.assertLess(issued.index((1, first)), issued.index((0, last)))
            else:
                self.assertLess(issued.index((0, last)), issued.index((1, first)))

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
        old = predict(dict(f5(), training=dict(schedule=dict(delay_dw=True))), allow_static=True)
        self.assertEqual(old.reason, "legacy_schedule")
        direct = predict(f5(), allow_static=True)
        result = CostModel().optimize(direct.prepared, dict(training={}))
        self.assertFields(direct, proposals=result.coverage["proposals"], coverage=result.coverage)
        self.assertEqual(direct.plan.schedule, result.best_schedule)
        orders = set()
        for ev in result.evaluations.values():
            self.assertEqual(ev.step_ns, 7)
            backward = [e.instance.instruction.operation for e in ev.records[0].select("start")
                        if e.instance.instruction.stage == "backward"]
            orders.add(backward.index("LinearDX") < backward.index("LinearDW"))
        self.assertEqual(orders, {True, False})

    def domain(self, **options):
        plan = bind_probe(self.builder, **options)
        return plan, SchedulePlanner(devices=plan.schedule.devices).domain(plan.base)

    def test_host_queue_is_a_decision(self):
        for i, (ns, host) in enumerate(((4, 6), (3, 1))):
            attrs = dict(schedule=dict(fixed=i, submit_ns=host), lane=i, runtime=dict(duration_ns=ns))
            self.builder._add(0, str(i), "original", ("forward", 0, (0, 0)), "compute", attrs=attrs)
        plan, domain = self.domain(depths=(8,))
        slow = domain.make((1, 0), (0, 1))
        fast, _ = propose(domain, slow, [slow], 2)
        for lock, ns in ((slow, 11), (fast, 10)):
            self.assertEqual(Simulator().run(StreamBinder().bind(plan.base, lock)).time_ns, ns)
        self.assertIsNone(propose(domain, fast, [slow, fast], 2)[0])

    def test_two_stream_d06_lock(self):
        # Written by 1bf25ee's bind_probe with the same launches and depth.
        x = emit(self.builder, "X", 0, 3)
        y = emit(self.builder, "Y", 1, 5)
        emit(self.builder, "join", 0, 2, after=(x, y))
        native = bind_probe(self.builder, depths=(8,))
        lock = loads(Path(__file__).with_name("d06-two-streams.json").read_text())
        self.assertEqual(lock.schema, "D06.v1")
        self.assertNotEqual(lock.base, native.base.fingerprint)
        self.assertFalse(native.base.matches_lock({}))
        binder = StreamBinder()
        migrated = binder.bind(native.base, lock)
        self.assertEqual(migrated, native)
        self.assertEqual(Simulator().run(migrated).time_ns, 7)
        for invalid in (replace(lock, base="stale"), replace(lock, lanes=bytes(3))):
            self.assertEqual(binder.bind(native.base, invalid).reason, "recompile")
        self.assertEqual(binder.bind(native.base, replace(lock, queues={})).reason, "coverage")

    def test_previous_native_schedule_preserves_physical_plan(self):
        raw = dict(f5(), budget=dict(candidates=1))
        result = predict(raw, allow_static=True)
        # Both hashes were captured from the D05.v3 writer before the slot fix.
        old = replace(result.plan.schedule, base="c0c608865ac250bf36db5ca494d3e09d163ce4ae71735816a0a6dab1e82fc60e")
        self.assertEqual(old.fingerprint, "ffbe98930e28a6109037e0acdd41818a898a6ce104b1e04b09c4d06701d6b47c")
        migrated = predict(raw, allow_static=True, schedule=old)
        self.assertEqual(migrated.plan, result.plan)
        self.assertEqual(migrated.evaluation, result.evaluation)
        self.assertEqual(migrated.coverage["solves"], 0)
        raw["hardware"]["devices"][0]["capabilities"]["queue_depth"] = 2
        self.assertEqual(predict(raw, allow_static=True, schedule=old).reason, "capabilities")

    def test_original_locks_and_failed_first_dispatch(self):
        raw, model = f5(), CostModel()
        caps = raw["hardware"]["devices"][0]["capabilities"]
        caps["streams"] = dict(compute=1, generic=1)
        locks = dict(counts={0: 1})
        raw.update(training=dict(schedule=dict(locks=locks)), budget=dict(candidates=1))
        result = predict(raw, allow_static=True)
        base, prepared = result.plan.base, result.prepared
        domain = SchedulePlanner(prepared.machine, policy={"locks": {}}).domain(base)
        bad = domain.make(result.plan.schedule.indices, [i % 2 for i in domain.ids])
        forged = replace(bad, policy={"locks": {}})
        self.assertEqual(model.replay(prepared, base, forged).reasons[0].reason, "lock")
        self.assertEqual(predict(raw, schedule=forged, allow_static=True).reason, "lock")
        raw["catalogs"]["kernels"][0]["schedule"] = dict(engines=["generic"])
        for count, solves in ((1, 0), (2, 2)):
            caps["streams"]["generic"] = count
            run = predict(raw, allow_static=True)
            self.assertEqual((run.evaluation.step_ns, run.coverage["solves"]), (7, solves))
            self.assertEqual(len(set(run.plan.schedule.lanes)), 1)
            self.assertNotIn(0, run.plan.schedule.lanes)
        locks["placement"] = {0: 0}
        impossible = predict(raw, allow_static=True)
        self.assertEqual((impossible.reason, impossible.causes[0].reason), ("no_feasible_plan", "lock"))

    def test_forward_delay_uses_declared_capability(self):
        meta = "forward", 0, (0, 0)
        a = self.builder._add(0, "producer", "original", meta, "compute",
                              attrs=dict(estimate_ns=6, schedule=dict(fixed=0)))
        t = self.builder._add(0, "read", "original", meta, "copy",
                              attrs=dict(estimate_ns=3, lane=1, schedule=dict(fixed=1, optional=(a,))))
        plan, domain = self.domain()
        source, target = domain.index[a], domain.index[t]
        gated = domain.make((source, target), domain.initial().lanes, [(source, target)])
        early, info = propose(domain, gated, [gated], 2)
        self.assertEqual(info["proxy_ns"], 6)
        for lock, ns, waits in ((gated, 9, 1), (early, 6, 0)):
            executable = StreamBinder().bind(plan.base, lock)
            self.assertEqual(len(executable.ranks[0].waits), waits)
            self.assertEqual(Simulator().run(executable).time_ns, ns)
        for edge in ((target, source), (False, True)):
            invalid = replace(gated, gates=(edge,))
            self.assertEqual(StreamBinder().bind(plan.base, invalid).reason, "gate")
        kernels = f5()
        kernels["catalogs"]["kernels"][0]["schedule"] = dict(unit=("W", 0, 0))
        self.assertEqual(predict(kernels, allow_static=True).reason, "legacy_schedule")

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
        fetch, = direct.plan.ranks[0].fetches
        for policy in (dict(movement="demnad"), dict(readers={0: [fetch.command, fetch.reader]}),
                       dict(fetches={fetch.command: dict(switch="False")})):
            lock = replace(direct.plan.schedule, policy=policy)
            self.assertEqual(StreamBinder().bind(direct.plan.base, lock).status, "REJECTED")
        model = CostModel()
        options = dict(training=raw["training"], streams=dict(movement="auto"))
        single = model.optimize(direct.prepared, options, dict(candidates=1))
        self.assertEqual(single.coverage["solves"], 0)
        self.assertTrue(single.frontier)
        result = model.optimize(direct.prepared, options, dict(candidates=9))
        self.assertEqual(len(result.evaluations), 8)
        self.assertLessEqual(result.coverage["solves"], 16)
        self.assertFalse(result.formal)
        replay = model.replay(direct.prepared, direct.plan.base, result.best_schedule)
        self.assertEqual(replay.step_ns, 7)
        self.assertEqual(len(replay.records[0].select("reserve")), 1)
        self.assertIn(replay.summary, {v.summary for v in result.evaluations.values()})

    def test_fixed_service_optimum_and_one_solve(self):
        durations = (2, 5, 1, 3, 2, 4)
        deps = ((), (), (0,), (0,), (1, 2), (3,))
        work = []
        for i, ns in enumerate(durations):
            work.append(emit(self.builder, str(i), 0, ns, after=[work[p] for p in deps[i]]))
        plan, domain = self.domain(depths=(16,))
        seed = domain.initial()
        proposal, info = propose(domain, seed, [], 1)
        self.assertEqual(info["calls"], [("finish", "OPTIMAL")])

        def enumerate_times():
            for order in permutations(range(len(work))):
                if any(order.index(p) > order.index(i) for i in order for p in deps[i]):
                    continue
                for lanes in product((0, 1), repeat=len(work)):
                    free = [0, 0]
                    end = {}
                    for i in order:
                        start = max([free[lanes[i]], *(end[p] for p in deps[i])])
                        end[i] = free[lanes[i]] = start + durations[i]
                    yield max(free)

        self.assertEqual(info["proxy_ns"], min(enumerate_times()))
        executable = StreamBinder().bind(plan.base, proposal)
        self.assertEqual(Simulator().run(executable).time_ns, info["proxy_ns"])
