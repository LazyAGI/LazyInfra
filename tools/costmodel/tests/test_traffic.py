"""CPU physical IR tests for exact byte, capacity and launch accounting."""
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from costmodel.common.contracts import InputError
from costmodel.hardware.calibration import Disabled, validate_key
from costmodel.hardware.hardware import HardwareModel
from costmodel.hardware.performance import PerformanceModel, stages, theoretical_environment
from costmodel.hardware.specification import traffic
from costmodel.planning.exchange import ExchangePlans, ExchangeRule, Request, ordered
from costmodel.planning.executable import StreamBinder
from costmodel.planning.ir import DependencyBuilder, complete
from costmodel.planning.schedule import Device, Schedule, StreamSpec
from costmodel.planning.storage_plan import StoragePlan
from costmodel.simulation.simulator import Simulator
from tests.test_counted import workload


def f5():
    return json.loads((Path(__file__).parents[1] / "examples/f5.json").read_text())


def two_devices(raw, *, bandwidth=32, latency=3):
    devices = raw["hardware"]["devices"]
    devices.append(dict(devices[0], id="g1", bus=2))
    raw["hardware"]["links"] = [dict(src="g0", dst="g1", kind="link", width=1, bandwidth=bandwidth,
                                     latency=latency, duplex="full", port="a", peer="b")]
    for kernel in raw["catalogs"]["kernels"]:
        del kernel["match"]
    raw["catalogs"]["exchanges"] = [dict(id="ring", version=1)]


def machine(ranks=2, *, reject_peer=False):
    raw = theoretical_environment({"hardware": {"gpu": "H200"}}, {"pp": ranks, "world_size": ranks})
    for dev in raw["hardware"]["devices"]:
        dev["sm_count"] = 4
        dev["sm_limits"]["blocks"] = 2
    if reject_peer:
        peer = raw["hardware"]["devices"][1]
        peer["block_limits"] = dict(peer["block_limits"], threads=8)
    return HardwareModel.build(raw["hardware"])


def bind_probe(builder, exchanges=(), *, queue=None, terminals=None, objects=None, depths=None, policy=None):
    order = ordered(builder.edges)
    train = dict(terminals=tuple(map(complete, terminals or order)))
    storage = StoragePlan.indexed(objects or {}, {}, {}, (), {})
    base = builder.finish("probe", train, storage, ExchangePlans(exchanges, {}),
                          SimpleNamespace(work={}), "synthetic", order)
    streams, queues, devices = defaultdict(list), defaultdict(list), {}
    for k in queue or order:
        attrs = builder.templates[k].attrs
        lane = attrs["message"].channel if "message" in attrs else attrs.get("lane", 0)
        streams[k.rank, lane].append(k)
        queues[k.rank].append(k)
    for rank in queues:
        devices[rank] = Device((StreamSpec(),)*2, depths[rank]) if depths else Device((StreamSpec(),)*4, 4)
    schedule = Schedule(base.fingerprint, devices, policy or {}, streams, queues, dict.fromkeys(streams, 0))
    return StreamBinder().bind(base, schedule)


def execute(builder, exchanges=(), **runtime):
    plan = bind_probe(builder, exchanges)
    if not hasattr(plan, "ranks"):
        raise ValueError(plan)
    runtime.setdefault("performance", PerformanceModel.build(dict(version="v1", mode="theory")))
    if "machine" not in runtime:
        runtime["machine"] = machine()
    return Simulator(**runtime).run(plan)


def emit(builder, name, lane, duration, rank=0, *, after=(), services=(), **options):
    attrs = dict(lane=lane, runtime=dict(duration_ns=duration, **options))
    if duration is None:
        attrs["schedule"] = {"fixed": lane}
    kind = "control" if duration is None and not services else "compute"
    key = builder._add(rank, name, "original", ("forward", 0, (rank, 0)), kind, attrs=attrs, stages=services)
    builder.edges[key].update({p: "data" for p in after if p is not None})
    return key


class TrafficTests(unittest.TestCase):
    def test_packetized_joint_launch(self):
        grid = dict(blocks=4, sm=4, registers=8, threads=32, launch_ns=7)
        service = dict(key=dict(device="g0", transport="kernel"), discrete=grid,
                       resources=["tx", "rx"], peaks={"tx": 1, "rx": 1})
        rule = dict(service=service, channels=2, block_bytes=4096, header=64, alignment=256)
        request = Request("P2P", (0, 0), (0, 1), 10240, matrix={(0, 1): 10240})
        exchange = ExchangeRule(rule).plan(request)
        builder = DependencyBuilder()
        builder.s = SimpleNamespace(calls={}, mesh=SimpleNamespace(coordinates=((0,), (1,))))
        builder._exchange(0, exchange)
        record = execute(builder, [exchange], capacity=service["peaks"])
        self.assertEqual(record.status, "COMPLETE", record.failure)
        messages = [c.detail["message"] for c in record.select("transfer")]
        messages.sort(key=lambda m: m.offset)
        self.assertEqual([m.payload for m in messages], [4096, 4096, 2048])
        self.assertEqual([m.wire for m in messages], [4352, 4352, 2304])
        self.assertEqual([sum(m.wire for m in messages if m.key.channel == i) for i in (0,1)],
                         [6656, 4352])
        self.assertEqual(record.time_ns, 11008 + 7)
        self.assertEqual(len(record.select("lease")), 1)
        self.assertEqual(len(record.select("release_lease")), 1)
        self.assertEqual(len(record.select("residency")), 2)
        self.assertFalse(record.boundaries[-1].state["held"])
        following = replace(request, position=(0, 1), after=(request.position,))
        second = ExchangeRule(rule).plan(following, serial=1)
        builder._exchange(1, second)
        two = execute(builder, [exchange, second], capacity=service["peaks"])
        self.assertEqual(two.status, "COMPLETE", two.failure)
        self.assertEqual(len(two.select("lease")), 2)
        self.assertEqual(len(two.select("release_lease")), 2)
        rejected = execute(builder, [exchange, second], capacity=service["peaks"], machine=machine(reject_peer=True))
        self.assertEqual((rejected.status, rejected.failure.reason), ("REJECTED", "nonresident"))
        self.assertFalse(rejected.select("lease"))
        self.assertFalse(rejected.select("rollback")[0].detail["sm"])

    def test_directed_ports(self):
        for port, size, expected in (("tx", 1000000, [20000, 20000]),
                                     ("rx", 1000000, [10000, 10000]),
                                     ("tx", 500000, [10000, 15000])):
            builder = DependencyBuilder()
            for i, (link, volume) in enumerate((("tx", 1000000), (port, size))):
                service = dict(key={"device": "g0"}, discrete={}, totals={link: volume},
                               peaks={link: 100}, effective={link: 100})
                emit(builder, "transfer", i, 0, services=(service,))
            run = execute(builder, capacity=dict(tx=100, rx=100))
            self.assertEqual([c.time_ns for c in run.select("finish")], expected)

    def test_residency(self):
        grid = dict(blocks=4, threads=32, registers=8, cooperative=True)
        dma = dict(transport="dma", engines="D2H")
        for comm, blocks, start in ((grid, 5, 10), (grid, 4, 0), (dma, 8, 0)):
            builder = DependencyBuilder()
            emit(builder, "comm", 0, 10, discrete=comm, demands={"hbm": 10})
            emit(builder, "work", 1, 10, discrete=dict(grid, blocks=blocks), demands={"hbm": 10})
            run = execute(builder, capacity=dict(hbm=10))
            self.assertEqual(run.status, "COMPLETE", run.failure)
            self.assertEqual(run.select("start")[1].time_ns, start)
            self.assertEqual(run.time_ns, 20)
            self.assertTrue(all(not any(sm.values()) for sm in run.boundaries[-1].state["sm"]["g0"]))

    def test_endpoint_competition_and_release(self):
        builder = DependencyBuilder()
        emit(builder, "work", 0, 10, demands={"hbm": 10})
        delay = emit(builder, "delay", 1, 2)
        emit(builder, "copy", 1, 3, after=(delay,), demands={"hbm": 10})
        run = execute(builder, capacity=dict(hbm=10))
        self.assertEqual(run.time_ns, 13)
        self.assertEqual([v.time_ns for v in run.select("finish")], [2, 8, 13])
        builder = DependencyBuilder()
        emit(builder, "a", 0, 6, demands={"rx": 10, "hbm": 10})
        b = emit(builder, "b", 0, 2, demands={"rx": 10, "hbm": 10})
        emit(builder, "local", 0, 8, 1, demands={"hbm": 10})
        emit(builder, "consumer", 1, 3, 1, after=(b,))
        emit(builder, "unrelated", 1, 14)
        self.assertEqual(execute(builder, capacity=dict(hbm=20, rx=10)).time_ns, 14)
        self.assertEqual(execute(builder, capacity=dict(hbm=10, rx=10)).time_ns, 19)

    def test_calibrated_wave_and_missing_tail(self):
        catalog = f5()["catalogs"]["performance"]
        point = catalog["points"][0]
        samples = [dict(point, id=str(n), key=dict(point["key"], wave=n, residency=n)) for n in (8, 2)]
        stage = dict(key=point["key"], discrete=dict(blocks=10, threads=32, registers=8))
        builder = DependencyBuilder()
        emit(builder, "grid", 0, 0, services=(stage,))
        run = execute(builder, performance=PerformanceModel.build(dict(catalog, points=samples)))
        self.assertEqual(run.time_ns, 2)
        self.assertEqual([e.detail["ctas"] for e in run.select("residency")], [8, 2])
        missing = execute(builder, performance=PerformanceModel.build(dict(catalog, points=samples[:1])))
        self.assertEqual((missing.status, missing.failure.reason), ("PENDING", "uncovered"))
        self.assertFalse(missing.select("publish"))
        self.assertTrue(all(not any(sm.values()) for sm in missing.select("rollback")[0].detail["sm"]["g0"]))

    def test_zero_release_and_shared_endpoint(self):
        builder = DependencyBuilder()
        first = emit(builder, "first", 0, 3, demands={"hbm": 10})
        zero = emit(builder, "zero", 1, 0, after=(first,), slots={"port": 1})
        a = emit(builder, "a", 1, 2, after=(zero,), slots={"port": 1})
        emit(builder, "b", 0, 5, after=(zero,), slots={"port": 1})
        emit(builder, "tail", 2, 8, after=(a,), demands={"hbm": 10})
        run = execute(builder, capacity=dict(hbm=10), slots=dict(port=1))
        self.assertEqual(run.select("finish")[1].time_ns, 3)
        self.assertEqual(run.time_ns, 13)
        builder = DependencyBuilder()
        for r in (0, 1):
            emit(builder, "disjoint", 0, 7, r, demands={f"g{r}.hbm": 4800})
        self.assertEqual(execute(builder).time_ns, 7)

    def test_receive_port_and_channel(self):
        builder = DependencyBuilder()
        emit(builder, "sync", 0, 9, 1, slots={"rx": 1})
        src = emit(builder, "produce", 0, 3)
        send = emit(builder, "send", 1, 7, after=(src,), slots={"rx": 1})
        emit(builder, "other_direction", 1, 14, 1, slots={"tx": 1})
        emit(builder, "consume", 2, 4, 1, after=(send,))
        run = execute(builder, slots=dict(rx=1, tx=1))
        self.assertEqual(run.time_ns, 20)
        self.assertEqual([e.time_ns for e in run.select("start") if e.instance.instruction == send], [9])

    def test_halo_and_primitive_keys(self):
        hw = dict(gpu="H200", node_nic_gbps=1440)
        train = dict(pp=2, world_size=32, cp=16)
        model = PerformanceModel.build(dict(version="v1", mode="theory"))
        comm = dict(name="halo", domain="cp", collective="p2p", bytes=4050, group_size=2)
        for size, ns, hbm in ((16, 200, 8100), (8, 10, 8100), (2, 10, 4050)):
            spec, = stages(0, [dict(comm, cp_size=size)], train, hw)
            service = model.lookup(spec)
            self.assertEqual((service.body, service.basis.totals["g0.hbm"]), (ns, hbm))
        with self.assertRaisesRegex(InputError, "invalid_work"):
            model.lookup(dict(spec, totals={"g0.hbm":0}, effective={"g0.hbm":0}))
        op = dict(name="projection", bytes=320, flops=100, shape=(2, 3), dtype="bf16",
                  inputs=("bf16",), output_encoding="bf16")
        move = dict(comm, collective="all_gather", stride=1)
        for stage, names in zip(stages(0, [op, move], train, hw), (("shape", "inputs"), ("bytes", "stride"))):
            key = stage["key"]
            validate_key(key)
            for name in names:
                bad = dict(key["primitive"])
                del bad[name]
                with self.assertRaisesRegex(Disabled, "key_" + name):
                    validate_key(dict(key, primitive=bad))

    def test_hybrid_ep_metadata(self):
        train = dict(world_size=16, sequence_length=132, global_batch_size=4, pp=1, cp=4, ep=16,
                     framework="titan")
        meta = workload(train, dynamic_ep=True, hybrid_ep_metadata=True, recompute="full")
        moves = [(p, t) for k, p in meta["placement"].items() if p["layer"] == 0
                 for t in meta["transfers"].get(k, ()) if t["domain"] == "ep"]
        maximum, mapping = [t for p, t in moves[:2] if p["phase"] == "forward" and p["replay"]]
        self.assertEqual((maximum["name"], maximum["collective"], maximum["reduction"],
                          maximum["dtype"], maximum["bytes"]),
                         ("expert.token_max", "all_reduce", "max", "int64", 8))
        self.assertEqual((mapping["name"], mapping["collective"], mapping["dtype"], mapping["bytes"]),
                         ("expert.routing_map", "all_gather", "bool", 48*384*16))
        self.assertEqual(traffic(mapping, 0, 16, 8), dict(nvlink=258048, nic=18432))
        self.assertEqual(traffic(maximum, 0, 16, 8), dict(nvlink=14, nic=1))
        self.assertFalse({t["name"] for _, t in moves[2:]} &
                         {"expert.counts", "expert.token_max", "expert.routing_map"})

    def test_serial_service_retains_compute(self):
        builder = DependencyBuilder()
        shared = dict(key={"device": "g0"}, totals={"hbm": 50}, peaks={"hbm": 10},
                      effective={"hbm": 10}, discrete={"slots": 1})
        private = dict(shared, totals={"compute": 50}, peaks={"compute": 10}, effective={"compute": 10})
        emit(builder, "first", 0, 0, services=(shared, private))
        emit(builder, "next", 1, 2, slots={("compute", 0): 1})
        emit(builder, "transfer", 2, 8, demands={"hbm": 10})
        run = execute(builder, capacity=dict(hbm=10, compute=10))
        self.assertEqual([e.time_ns for e in run.select("finish")], [13, 15, 17])

    def test_independent_service_only_prices_matching_primitive(self):
        hw = dict(gpu="H200", device_id="unit", software_id="unit", condition_id="unit")
        train = dict(pp=1, world_size=1)
        op = dict(name="op", shape=(2, 3), bytes=32, dtype="bf16", flops=100,
                  inputs=("bf16",), output_encoding="bf16")
        spec, = stages(0, [op], train, hw)
        model = PerformanceModel.build(dict(version="v1", mode="theory"))
        key = model.lookup(spec).basis.id
        sample = dict(key=key, groups_ns=[[100]*30]*3, warmup=5, resolution_ns=1,
                      timestamps=True, counters=True)
        raw = dict(hardware=hw, microbenchmarks=dict(source="isolated_microbenchmark", points=[sample]))
        service = theoretical_environment(raw, train)["catalogs"]["performance"]
        builder = DependencyBuilder()
        emit(builder, "op", 0, 0, services=(spec,))
        run = execute(builder, performance=PerformanceModel.build(service))
        self.assertEqual((run.status, run.time_ns), ("COMPLETE", 100))
        self.assertEqual(run.select("service")[0].detail["profile"].source, "isolated")
        stale = dict(service, isolated={"stale": sample})
        self.assertEqual(execute(builder, performance=PerformanceModel.build(stale)).failure.reason, "unmatched")
        strict = dict(service, isolated={}, mode="strict")
        self.assertEqual(execute(builder, performance=PerformanceModel.build(strict)).status, "PENDING")
