"""CPU physical IR tests for exact byte, capacity and launch accounting."""
from collections import defaultdict
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import skipUnless

from costmodel.common.contracts import Incompatible, InputError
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
from tests import FieldChecks, config
from tests.test_counted import workload

f5 = partial(config, "f5")
THEORY = PerformanceModel.build(dict(version="v1", mode="theory"))
PROBE_HW = dict(gpu="H200", sm_count=4, sm_limits=dict(blocks=2), concurrency=1)


def isolated_measurement(hw, train, op, condition="unit"):
    hw.update(device_id="unit", software_id="unit", condition_id=condition)
    spec, = stages(0, [op], train, hw)
    sample = dict(key=THEORY.lookup(spec).basis.id, groups_ns=[[100]*30]*3, warmup=5, resolution_ns=1,
                  timestamps=True, counters=True)
    return spec, dict(hardware=hw, microbenchmarks=dict(source="isolated_microbenchmark", points=[sample]))


def two_devices(raw, *, bandwidth=32, latency=3):
    devices = raw["hardware"]["devices"]
    devices.append(dict(devices[0], id="g1", bus=2))
    raw["hardware"]["links"] = [dict(src="g0", dst="g1", kind="link", width=1, bandwidth=bandwidth,
                                     latency=latency, duplex="full", port="a", peer="b")]
    for kernel in raw["catalogs"]["kernels"]:
        del kernel["match"]
    raw["catalogs"]["exchanges"] = [dict(id="ring", version=1)]


def machine(ranks=2, *, reject_peer=False):
    raw = theoretical_environment({"hardware": PROBE_HW}, {"pp": ranks, "world_size": ranks})
    if reject_peer:
        peer = raw["hardware"]["devices"][1]
        peer["block_limits"] = dict(peer["block_limits"], threads=8)
    return HardwareModel.build(raw["hardware"])


def bind_probe(builder, exchanges=(), *, queue=None, terminals=None, objects=None, depths=None, policy=None,
               states=None):
    order = ordered(builder.edges)
    train = dict(terminals=tuple(map(complete, terminals or order)))
    storage = StoragePlan.indexed(objects or {}, {}, {}, (), states or {})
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


def execute(builder, exchanges=(), *, performance=THEORY, **runtime):
    plan = bind_probe(builder, exchanges)
    if not hasattr(plan, "ranks"):
        raise ValueError(plan)
    if "machine" not in runtime:
        runtime["machine"] = machine()
    return Simulator(performance=performance, **runtime).run(plan)


def emit(builder, name, lane, duration, rank=0, *, after=(), services=(), **options):
    attrs = dict(lane=lane, runtime=dict(duration_ns=duration, **options))
    if duration is None:
        attrs["schedule"] = {"fixed": lane}
    kind = "control" if duration is None and not services else "compute"
    key = builder._add(rank, name, "original", ("forward", 0, (rank, 0)), kind, attrs=attrs, stages=services)
    builder.edges[key].update({p: "data" for p in after if p is not None})
    return key


class ProbeCase(FieldChecks):
    def setUp(self):
        self.builder = DependencyBuilder()


class TrafficTests(ProbeCase):
    def test_start_accounts_for_grid_after_immediate_lease_release(self):
        simulator = Simulator(machine=machine(1))

        def queue_bytes(blocks):
            graph = DependencyBuilder()
            early = emit(graph, "early", 0, 2)
            emit(graph, "lease", 0, 5, after=(early,), lease_until=early,
                 discrete=dict(blocks=blocks, threads=32, registers=0))
            run = simulator.run(bind_probe(graph), dict(limits={"host_bytes": 10**9}))
            self.assertEqual(run.status, "COMPLETE")
            return run.stats["host"]["queues"]

        self.assertGreater(queue_bytes(4), queue_bytes(1))

    def test_hbm_modes(self):
        train = dict(pp=1, world_size=1)
        for options in ({}, dict(shared_hbm=True)):
            raw = theoretical_environment(dict(hardware=dict(PROBE_HW, **options)), train)
            self.assertIs(HardwareModel.build(raw["hardware"]).devices["g0"]["hbm"]["shared"], True)
        with self.assertRaisesRegex(ValueError, "shared_hbm"):
            theoretical_environment(dict(hardware=dict(PROBE_HW, shared_hbm=False)), train)
        self.assertIs(HardwareModel.build(f5()["hardware"]).devices["g0"]["hbm"]["shared"], False)

    def test_serial_and_shared_route_cost(self):
        raw = f5()
        two_devices(raw, bandwidth=10, latency=0)
        spec = raw["hardware"]
        first, = spec["links"]
        spec["resources"] = {"bus": 10}
        spec["links"] = [dict(first, dst="s", resources=["bus"]),
                         dict(first, src="s", port="c", peer="d", resources=["bus"]),
                         dict(first, port="p", peer="q", bandwidth=7)]
        for mode in ("store", "cut"):
            spec["routes"] = [dict(id="hops", mode=mode, edges=["a>b", "c>d"]), dict(id="one", edges=["p>q"])]
            paths = HardwareModel.build(spec).paths("g0", "g1", 70)
            self.assertEqual([(p.id, p.score) for p in paths], [("one", 10), ("hops", 14)])

    def test_runtime_service_includes_host_issue(self):
        table = f5()["catalogs"]["performance"]
        point = table["points"][0]
        point.update(groups=[[11] * 30] * 3, fixed=[7, 1, 1], totals={"BF16": 1})
        key = emit(self.builder, "host", 0, 0)
        template = self.builder.templates[key]
        attrs = dict(template.attrs, runtime=dict(services=[dict(key=point["key"], discrete={})]))
        self.builder.templates[key] = replace(template, attrs=attrs)
        run = execute(self.builder, performance=PerformanceModel.build(table))
        self.assertEqual(run.time_ns, 11, run.failure)

    @skipUnless(find_spec("torch"), "optional offline intake")
    def test_input_state_precedes_independent_parameter_initialization(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import ModelCase

        class Branch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(3, 5, dtype=torch.bfloat16))
                buf = torch.empty(2048, 3, dtype=torch.bfloat16)
                if frozen:
                    self.buf = torch.nn.Parameter(buf, requires_grad=False)
                else:
                    self.register_buffer("buf", buf)

            def forward(self, x):
                return (x.sum() + self.weight.sum() + self.buf.relu().relu().sum(),)

        for frozen in (False, True):
            case = ModelCase()
            case.setUp()
            inputs = [TensorSpec((2, 3), differentiable=True)]
            bundle = case.model.extract(Branch, tensors=inputs, loss="sum")
            case.captured(bundle)
            policy = dict(window="drain", budget=dict(candidates=1))
            for capacity in (50000, 30000):
                case.env["hardware"]["devices"][0]["memory"] = capacity
                for earlier in (True, False):
                    edge = (0, 8) if frozen else (0, 2)
                    if not earlier:
                        edge = (10, 0) if frozen else (4, 0)
                    config = dict(schedule=dict(locks=dict(order=[edge])))
                    result = case.model.predict(bundle, config, case.env, policy)
                    plan = result.plan
                    run, = result.evaluation.records
                    self.assertEqual(result.evaluation, case.model.replay(result.prepared, plan.base, plan.schedule))
                    self.assertEqual(plan.base.order[0].operation, "Initialize")
                    initial = plan.storage.initial
                    self.assertEqual(sum(plan.storage.objects[s].size for s in initial), 12558)
                    self.assertEqual({e.detail["storage"] for e in run.select("allocate") if e.time_ns == 0}
                                     & set(initial), set(initial))
                    if capacity == 50000:
                        self.assertEqual(result.status, "ESTIMATED")
                        self.assertEqual(run.peaks[0, "device"]["live"], 12558 + 2 * 12288)
                    else:
                        self.assertEqual(result.status, "OOM")
                        self.assertFields(run.failure, status="REJECTED", reason="physical")

    def test_dynamic_rows_preserve_operand_strides(self):
        from costmodel.model.graph import WorkDomain
        from costmodel.planning.ir import InstructionTemplate
        from costmodel.planning.lowering import CostExpr
        from costmodel.simulation.runtime_binding import RuntimeBinder

        key = dict(shape=((2, 5), (5, 4), (2, 4)), layout="C",
                   strides=((0, 0), (1, 5), (4, 1)), row_axes=(0, 2))
        expr = CostExpr("Linear", WorkDomain(dict(m=3, k=5, n=4)))
        template = InstructionTemplate(None, stages=[dict(key=key)], attrs=dict(expr=expr))
        actual = RuntimeBinder().resolve(template, {}, instance=None)
        bound = actual.stages[0]["key"]
        self.assertEqual(bound["shape"], ((3, 5), (5, 4), (3, 4)))
        self.assertEqual(bound["strides"], key["strides"])

    def test_row_block_resources(self):
        raw = config("row-block")
        train, hw = raw["training"], raw["hardware"]
        hw["topology"]["rank"] = "2*pp + 2*dp + cp"
        theoretical_environment(raw, train)
        for group, options in (
            ("device", dict(host_issue_ns=-1, host_record_ns=False, sm_threads=0, efficiency=2)),
            ("topology", dict(latency_intra_ns=-40, latency_inter_ns=True, devices_per_node=0,
                              path_weight=0, protocol_header_bytes=1024, rank="4*pp + 2*dp + cp",
                              inter_node="oversubscribed", intra_node="ring")),
        ):
            for key,value in options.items():
                case = dict(hw, **{group:dict(hw[group], **{key:value})})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    theoretical_environment(dict(hardware=case), train)
        op = dict(name="Linear", destination=0, dtype="BF16")
        with self.assertRaises(Incompatible) as caught:
            stages(0, [op], train, hw)
        self.assertFields(caught.exception.failure, status="PENDING", reason="missing_service", actual="BF16")

    def test_gram_effect_on_each_pipeline_stage(self):
        from costmodel.planning.compiler import PlanCompiler
        from tests.test_operator_reuse import ModelCase

        case = ModelCase()
        case.setUp()
        case.register("Gram", "GramSum", "GramSquare", "LeftMultiply", "MatrixCoefficients", "MatrixUpdate")
        for kernel in case.env["catalogs"]["kernels"]:
            kernel.pop("match", None)
        case.env["catalogs"]["exchanges"] = [dict(id="ring", version=1)]
        bundle = case.model.load(dict(kind="projection", layers=[dict(width=3), dict(width=5)]), loss="sum")
        prepared = case.prepare(bundle, optimizer=dict(kind="matrix", iterations=1, coefficients=[[1, 1, 1]], columns=2))
        compiler = PlanCompiler(catalog=prepared.catalog, workload=prepared.workload)
        plan = compiler.lower(prepared.graph, dict(P=2, T=2, domains=[[0, 1], [2, 3]], mapping=[3, 2, 1, 0]))
        groups = [(e.request.members, e.request.size) for e in plan.exchanges.calls if e.request.purpose == "GramSum"]
        self.assertCountEqual(groups, [((3, 2), 36), ((1, 0), 36)])
        waits = [(k.rank, p.rank) for k, t in plan.instructions.items() if k.operation == "GramSquare"
                 for p in t.predecessors if p.operation == "AllReduce"]
        self.assertCountEqual(waits, [(r, r) for r in range(4)])

    def test_table_replica_traffic(self):
        from costmodel.planning.mesh import Mesh
        from costmodel.planning.patterns import table

        conf = dict(rows=4, L=2, Rt=2, stage=1, row_bytes=8, row_map=[[[0, 1], [2, 3]], [[0, 2], [1, 3]]])
        mesh = Mesh.build(dict(P=2, D=4, tables={"t": conf}))
        refs = [(4, 0, 0), (5, 0, 1), (4, 1, 2)]
        sparse = table(mesh, "t", refs)
        self.assertEqual(set(sparse.statistics["weights"]), {4, 5, 6, 7})
        unions = {q.members: dict(q.matrix) for q in sparse.requests if q.purpose == "row_union"}
        self.assertEqual(unions, {(4, 6): {(4, 6): 4}, (4, 7): {(4, 7): 4}})
        dense = table(mesh, "t", refs, dense=True)
        sync = {q.members: q.size for q in dense.requests if q.purpose == "row_sync"}
        self.assertEqual(sync, {(4, 6): 8, (4, 7): 8})

    def test_exchange_choice_and_bitmap_types(self):
        from costmodel.planning.communication import select
        from costmodel.task.catalog import RuleCatalog

        req = Request("AllReduce", (0, 0), (0, 1), size=8)
        catalog = RuleCatalog.build(dict(version=1, exchanges=[dict(id="ring", version=1)]))
        rule = ExchangeRule(select(req, catalog, {"*": ("ring", 1)}))
        for key in (("ring", True), ("ring", 1.0), ("ring", 1, None, None, True)):
            with self.assertRaisesRegex(Incompatible, "incompatible"):
                select(req, catalog, {"*": key})
        with self.assertRaisesRegex(Incompatible, "collective_mismatch"):
            rule.plan(replace(req, attributes=dict(bitmap={False: (0,), True: (1,)})))

    def test_packetized_joint_launch(self):
        grid = dict(blocks=4, sm=4, registers=8, threads=32, launch_ns=7)
        service = dict(key=dict(device="g0", transport="kernel"), discrete=grid,
                       resources=["tx", "rx"], peaks={"tx": 1, "rx": 1})
        rule = dict(service=service, channels=2, block_bytes=4096, header=64, alignment=256)
        request = Request("P2P", (0, 0), (0, 1), 10240, matrix={(0, 1): 10240})
        exchange = ExchangeRule(rule).plan(request)
        self.builder.s = SimpleNamespace(calls={}, mesh=SimpleNamespace(coordinates=((0,), (1,))))
        self.builder._exchange(0, exchange)
        record = execute(self.builder, [exchange], capacity=service["peaks"])
        messages = [c.detail["message"] for c in record.select("transfer")]
        messages.sort(key=lambda m: m.offset)
        self.assertEqual([m.payload for m in messages], [4096, 4096, 2048])
        self.assertEqual([m.wire for m in messages], [4352, 4352, 2304])
        self.assertEqual([sum(m.wire for m in messages if m.key.channel == i) for i in (0,1)],
                         [6656, 4352])
        self.assertEqual(record.time_ns, 11008 + 7)
        self.assertEqual(len(record.select("residency")), 2)
        self.assertFalse(record.boundaries[-1].state["held"])
        send = {t.attrs["message"]: k for k, t in self.builder.templates.items() if k.purpose == "send"}
        bindings = {send[messages[0].key]: {"payload": 4000}, send[messages[2].key]: {"wire": 1024}}
        sim = Simulator(machine=machine(), performance=THEORY, capacity=service["peaks"])
        changed = sim.run(bind_probe(self.builder, [exchange]), dict(updates=({"bindings": bindings},)))
        packets = sorted((c.detail["message"] for c in changed.select("transfer")), key=lambda m: m.offset)
        self.assertEqual([(m.payload, m.wire) for m in packets], [(4000, 4096), (4096, 4352), (2048, 1024)])
        self.assertEqual(changed.time_ns, 4096 + 4352 + 1024 + 7)
        following = replace(request, position=(0, 1), after=(request.position,))
        second = ExchangeRule(rule).plan(following, serial=1)
        self.builder._exchange(1, second)
        two = execute(self.builder, [exchange, second], capacity=service["peaks"])
        for count, run in enumerate((record, two), 1):
            self.assertEqual(run.status, "COMPLETE", run.failure)
            self.assertEqual(len(run.select("lease")), count)
            self.assertEqual(len(run.select("release_lease")), count)
        rejected = execute(self.builder, [exchange, second], capacity=service["peaks"],
                           machine=machine(reject_peer=True))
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

    def test_counted_communication_engine(self):
        train = dict(pp=1, world_size=2)
        ops = [dict(name="compute", dtype="bf16", flops=6_679_125, bytes=0),
               dict(name="sync", domain="dp", collective="all_reduce", group_size=2, stride=1, bytes=4050)]
        for sm, ns in ((2, 10), (3, 20), (0, 10)):
            comm = dict(sm=sm, exclusive_sm=True) if sm else dict(transport="dma")
            hw = dict(gpu="H200", sm_count=8, implementations=dict(compute=dict(sm=6, exclusive_sm=True),
                                                                    collective=comm))
            device = HardwareModel.build(theoretical_environment(dict(hardware=hw), train)["hardware"])
            builder = DependencyBuilder()
            for lane, stage in enumerate(stages(0, ops, train, hw)):
                emit(builder, stage["key"]["kernel"], lane, 0, services=(stage,))
            run = execute(builder, machine=device)
            self.assertEqual((run.status, run.time_ns), ("COMPLETE", ns))
            self.assertEqual([e.detail["sms"] for e in run.select("residency")], [6, sm] if sm else [6])

    def test_endpoint_competition_and_release(self):
        emit(self.builder, "work", 0, 10, demands={"hbm": 10})
        delay = emit(self.builder, "delay", 1, 2)
        emit(self.builder, "copy", 1, 3, after=(delay,), demands={"hbm": 10})
        run = execute(self.builder, capacity=dict(hbm=10))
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

    def test_calibrated_concurrent_hbm(self):
        catalog = f5()["catalogs"]["performance"]
        point = dict(catalog["points"][0], groups=[[10]*30]*3, totals={"BF16": 60})
        observed = dict(ns=20, progress=0.5, totals={"BF16": 60, "HBM": 80})
        checks = [dict(id=f"check{i}", x=i, independent=True, window_ns=10, observed=observed)
                  for i in range(2)]
        combo = dict(id="pair", version=catalog["version"], points=[point["id"]]*2, domain="sm",
                     priorities=[0, 0], channels=[1, 1], load=[0, 1], independent=True, checks=checks,
                     windows=[[[0.5, 40]]*2], window_ns=10, capacity={"BF16": 60, "HBM": 8})
        model = PerformanceModel.build(dict(catalog, points=[point], combinations=[combo]))
        for i in range(2):
            emit(self.builder, f"work{i}", i, 10, services=(dict(key=point["key"]),), domain="sm")
        run = execute(self.builder, performance=model, capacity={"g0.BF16": 60, "g0.HBM": 8},
                      loads={"sm": 0}, machine=None)
        self.assertEqual((run.status, run.time_ns), ("COMPLETE", 20))

    def test_calibrated_wave_and_missing_tail(self):
        catalog = f5()["catalogs"]["performance"]
        point = catalog["points"][0]
        samples = [dict(point, id=str(n), key=dict(point["key"], wave=n, residency=n)) for n in (8, 2)]
        stage = dict(key=point["key"], discrete=dict(blocks=10, threads=32, registers=8))
        emit(self.builder, "grid", 0, 0, services=(stage,))
        run = execute(self.builder, performance=PerformanceModel.build(dict(catalog, points=samples)))
        self.assertEqual(run.time_ns, 2)
        self.assertEqual([e.detail["ctas"] for e in run.select("residency")], [8, 2])
        missing = execute(self.builder, performance=PerformanceModel.build(dict(catalog, points=samples[:1])))
        self.assertEqual((missing.status, missing.failure.reason), ("PENDING", "uncovered"))
        self.assertFalse(missing.select("publish"))
        self.assertTrue(all(not any(sm.values()) for sm in missing.select("rollback")[0].detail["sm"]["g0"]))

    def test_zero_release_and_shared_endpoint(self):
        first = emit(self.builder, "first", 0, 3, demands={"hbm": 10})
        zero = emit(self.builder, "zero", 1, 0, after=(first,), slots={"port": 1})
        a = emit(self.builder, "a", 1, 2, after=(zero,), slots={"port": 1})
        emit(self.builder, "b", 0, 5, after=(zero,), slots={"port": 1})
        emit(self.builder, "tail", 2, 8, after=(a,), demands={"hbm": 10})
        run = execute(self.builder, capacity=dict(hbm=10), slots=dict(port=1))
        self.assertEqual(run.select("finish")[1].time_ns, 3)
        self.assertEqual(run.time_ns, 13)
        builder = DependencyBuilder()
        for r in (0, 1):
            emit(builder, "disjoint", 0, 7, r, demands={f"g{r}.hbm": 4800})
        self.assertEqual(execute(builder).time_ns, 7)

    def test_receive_port_and_channel(self):
        emit(self.builder, "sync", 0, 9, 1, slots={"rx": 1})
        src = emit(self.builder, "produce", 0, 3)
        send = emit(self.builder, "send", 1, 7, after=(src,), slots={"rx": 1})
        emit(self.builder, "other_direction", 1, 14, 1, slots={"tx": 1})
        emit(self.builder, "consume", 2, 4, 1, after=(send,))
        run = execute(self.builder, slots=dict(rx=1, tx=1))
        self.assertEqual(run.time_ns, 20)
        self.assertEqual([e.time_ns for e in run.select("start") if e.instance.instruction == send], [9])

    def test_halo_and_primitive_keys(self):
        hw = dict(gpu="H200", node_nic_gbps=1440)
        train = dict(pp=2, world_size=32, cp=16)
        comm = dict(name="halo", domain="cp", collective="p2p", bytes=4050, group_size=2)
        for size, ns, hbm in ((16, 200, 8100), (8, 10, 8100), (2, 10, 4050)):
            spec, = stages(0, [dict(comm, cp_size=size)], train, hw)
            service = THEORY.lookup(spec)
            self.assertEqual((service.body, service.basis.totals["g0.hbm"]), (ns, hbm))
        with self.assertRaisesRegex(InputError, "invalid_work"):
            THEORY.lookup(dict(spec, totals={"g0.hbm":0}, effective={"g0.hbm":0}))
        op = dict(name="projection", bytes=320, flops=100, shape=(2, 3), dtype="bf16",
                  inputs=("bf16",), output_encoding="bf16")
        move = dict(comm, collective="all_gather", stride=1)
        for stage, names in zip(stages(0, [op, move], train, hw), (("shape", "inputs"), ("bytes", "stride"))):
            key = stage["key"]
            validate_key(key)
            for name in names:
                bad = dict(key["primitive"])
                del bad[name]
                self.assertRaisesRegex(Disabled, "key_" + name, validate_key, dict(key, primitive=bad))

    def test_hybrid_ep_metadata(self):
        train = dict(world_size=16, sequence_length=132, global_batch_size=4, pp=1, cp=4, ep=16,
                     framework="titan")
        meta = workload(train, dynamic_ep=True, hybrid_ep_metadata=True, recompute="full")
        moves = [(p, t) for k, p in meta["placement"].items() if p["layer"] == 0
                 for t in meta["transfers"].get(k, ()) if t["domain"] == "ep"]
        maximum, mapping = [t for p, t in moves[:2] if p["phase"] == "forward" and p["replay"]]
        self.assertFields(maximum, name="expert.token_max", collective="all_reduce", reduction="max",
                          dtype="int64", bytes=8)
        self.assertFields(mapping, name="expert.routing_map", collective="all_gather", dtype="bool", bytes=48*384*16)
        self.assertEqual(traffic(mapping, 0, 16, 8), dict(nvlink=258048, nic=18432))
        self.assertEqual(traffic(maximum, 0, 16, 8), dict(nvlink=14, nic=1))
        self.assertFalse({t["name"] for _, t in moves[2:]} &
                         {"expert.counts", "expert.token_max", "expert.routing_map"})

    def test_serial_service_retains_compute(self):
        shared = dict(key={"device": "g0"}, totals={"hbm": 50}, peaks={"hbm": 10},
                      effective={"hbm": 10}, discrete={"slots": 1})
        private = dict(shared, totals={"compute": 50}, peaks={"compute": 10}, effective={"compute": 10})
        emit(self.builder, "first", 0, 0, services=(shared, private))
        emit(self.builder, "next", 1, 2, slots={("compute", 0): 1})
        emit(self.builder, "transfer", 2, 8, demands={"hbm": 10})
        run = execute(self.builder, capacity=dict(hbm=10, compute=10))
        self.assertEqual([e.time_ns for e in run.select("finish")], [13, 15, 17])

    def test_independent_service_only_prices_matching_primitive(self):
        train = dict(pp=1, world_size=1)
        op = dict(name="op", shape=(2, 3), bytes=32, dtype="bf16", flops=100,
                  inputs=("bf16",), output_encoding="bf16")
        spec, raw = isolated_measurement(dict(PROBE_HW), train, op)
        service = theoretical_environment(raw, train)["catalogs"]["performance"]
        emit(self.builder, "op", 0, 0, services=(spec,))
        run = execute(self.builder, performance=PerformanceModel.build(service))
        self.assertEqual((run.status, run.time_ns), ("COMPLETE", 100))
        self.assertEqual(run.select("service")[0].detail["profile"].source, "isolated")
        stale = dict(service, isolated={"stale": raw["microbenchmarks"]["points"][0]})
        self.assertEqual(execute(self.builder, performance=PerformanceModel.build(stale)).failure.reason, "unmatched")
        strict = dict(service, isolated={}, mode="strict")
        self.assertEqual(execute(self.builder, performance=PerformanceModel.build(strict)).status, "PENDING")
