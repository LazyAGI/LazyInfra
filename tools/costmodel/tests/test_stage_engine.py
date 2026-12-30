"""Cross-rank critical paths and dependency failures through the common simulator."""
import pickle
import unittest
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from importlib.util import find_spec

from costmodel.common.contracts import Fields, Incompatible, digest, dumps, freeze, journal_digest, loads, sort_key
from costmodel.evaluation.exposure import critical_path
from costmodel.hardware.performance import stages
from costmodel.planning.exchange import ordered
from costmodel.planning.ir import DependencyBuilder
from costmodel.simulation.memory import MemoryRequest, PoolPolicy
from costmodel.simulation.simulator import Simulator
from tests import FieldChecks, config
from tests.memory_fixture import MemoryPool
from tests.test_traffic import PROBE_HW, THEORY, bind_probe, emit, execute, machine
from tests.trace_fixture import TraceRecorder


class StageEngineTests(FieldChecks):
    def test_immutable_placement_and_typed_slot_keys(self):
        class Coordinates(tuple):
            pass

        placement = (1, 1, 2)
        source = [placement, Coordinates(placement), ({"sizes": [3]},)]
        captured = freeze(source)
        source[-1][0]["sizes"].append(4)
        self.assertIs(captured[0], placement)
        self.assertIs(type(captured[1]), tuple)
        self.assertEqual(captured[-1][0]["sizes"], (3,))
        with self.assertRaises(TypeError):
            freeze((1, float("nan")))

        for rank in (0, False, -0.0, 0.0, Fraction(0)):
            slots = {("host", rank): 1, (rank, "tx"): 2}
            saved = Fields(slots)
            before = dumps(slots)
            slots["host", rank] -= 1
            self.assertEqual(dumps(saved), before)

    def test_paged_digest_preserves_snapshot_bytes(self):
        trace = self.run_graph()
        signal = next(iter(trace.signals))
        repeated = (signal,) * 65537
        pages = journal_digest(repeated, (type(signal),))
        full, tail = journal_digest(repeated[:257], (type(signal),))
        self.assertEqual(pages, (full,) * 256 + (tail,))
        for count in (0, 255, 256, 257, 512, 513):
            index = {("索引\n🌊", i): (i, i + 1) for i in range(count)}
            record = replace(trace, changes=(), signals={}, index=index)
            self.assertEqual(record.fingerprint, digest(replace(record, signals=())))

    def test_execution_ids_are_shared_only_within_one_attempt(self):
        builder = DependencyBuilder()
        emit(builder, "source", 0, 1)
        plan = bind_probe(builder)
        simulator = Simulator(performance=THEORY, machine=machine())
        sequence = dict(updates=({}, {}), cycles=2, index=7)
        trace = simulator.run(plan, sequence)
        self.assertEqual(trace.status, "COMPLETE")
        self.assertEqual({(e.sequence, e.cycle, e.attempt) for e in trace.index},
                         {(7, i, j) for i in range(2) for j in range(2)})
        for update, publish in zip(trace.select("update"), trace.select("publish"), strict=True):
            terminal, = update.detail["terminals"]
            self.assertIs(terminal, publish.detail["signal"])
            self.assertIs(terminal.execution, publish.instance)
        replay = simulator.run(plan, sequence)
        self.assertEqual(replay.fingerprint, trace.fingerprint)
        self.assertIsNot(next(iter(trace.index)), next(iter(replay.index)))

    def test_equal_ids_preserve_each_ports_wire_type(self):
        simulator = Simulator(performance=THEORY, machine=machine(1))
        for alias in (False, 0.0, -0.0, Fraction(0), ("key", (False, -0.0))):
            builder = DependencyBuilder()
            name = ("key", (0, 0.0)) if isinstance(alias, tuple) else 0
            source = emit(builder, name, 0, 1)
            other = replace(source, operation=alias)
            emit(builder, "target", 1, 2, wait=(other,))
            trace = simulator.run(bind_probe(builder))
            self.assertEqual((trace.status, trace.time_ns), ("COMPLETE", 3))
            waits = [token[1].instruction for event in trace.select("register")
                     for key, token in event.detail["ports"].items() if key[0] == "runtime"]
            self.assertEqual(dumps(waits), dumps([other]))

        class AliasTerminal(DependencyBuilder):
            def finish(self, task, training, *args, **kwargs):
                train = dict(training, terminals=(self.terminal,))
                return super().finish(task, train, *args, **kwargs)

        builder = AliasTerminal()
        key = emit(builder, "source", 0, 1)
        template = builder.templates[key]
        provided = replace(template.provides[0], result=(0,), phase=-0.0)
        builder.templates[key] = replace(template, provides=(provided,))
        builder.terminal = replace(provided, result=(False,), phase=0.0)
        trace = simulator.run(bind_probe(builder))
        self.assertEqual(trace.status, "COMPLETE")
        publish, = trace.select("publish")
        self.assertEqual(dumps(publish.detail["signal"]), dumps(replace(provided, execution=publish.instance)))

    def test_live_pool_copy_can_reserve_and_release(self):
        pool = MemoryPool(10, pools={"default": PoolPolicy(ideal=True)})
        key, = pool.reserve(MemoryRequest(2)).allocations
        before = dumps(pool.peak_snapshot)
        for clone in (deepcopy(pool), pickle.loads(pickle.dumps(pool))):
            self.assertEqual(dumps(clone.peak_snapshot), before)
            added, = clone.reserve(MemoryRequest(3)).allocations
            self.assertEqual(clone.peak, 5)
            self.assertTrue(clone.release(key))
            self.assertTrue(clone.release(added))
            self.assertFalse(clone.blocks)
        self.assertEqual(tuple(pool.blocks), (key,))
        self.assertEqual(dumps(pool.peak_snapshot), before)

    def test_ordered_snapshots_survive_release_and_failed_reservation(self):
        trace = TraceRecorder("test", 0, "synthetic")
        policies = {name: PoolPolicy(ideal=True) for name in ("z", "a")}
        def capture(snapshot):
            trace.record(snapshot.time_ns, "memory", snapshot=snapshot)

        pool = MemoryPool(40, pools=policies, on_change=capture)
        for i in range(34):
            result = pool.reserve(MemoryRequest(1, pool="a" if i % 2 else "z", accesses=(i,)))
            pool.release(result.allocations[0])
        snapshot = trace.changes[-1].detail["snapshot"]
        wire = dumps(snapshot)
        self.assertEqual(snapshot.delayed, tuple(sorted(pool.blocks, key=sort_key)))
        for key in (17.0, Fraction(17, 1), complex(17)):
            self.assertIs(snapshot.segments[key], snapshot.segments[17])
        self.assertEqual(pool.reserve(MemoryRequest(10, pool="z")).status, "FAILED")
        for key, block in snapshot.blocks.items():
            self.assertEqual(snapshot.segments[key.segment].size, block.size)
            self.assertTrue(pool.release(key, access=block.accesses[0]))
        self.assertFalse(pool.blocks)
        self.assertEqual(wire, dumps(snapshot))
        run = trace.seal(0, {}, {})
        decoded = loads(dumps(run))
        self.assertEqual(run, decoded)
        self.assertEqual(run.fingerprint, decoded.fingerprint)

    def run_graph(self, *, detached=False, payload=8640, prefix=0, rival=25920, compact=False):
        builder = DependencyBuilder()

        def op(name, rank, size, *parents, lane=0):
            work = dict(name=name, flops=0, bytes=size, dtype="bf16")
            specs = stages(rank, (work,), dict(pp=3, world_size=3), PROBE_HW) if size else ()
            return emit(builder, name, lane, None, rank, services=specs, after=parents)

        prior = None
        for i in range(prefix):
            prior = op(f"work{i}", 0, 4320, prior)
        source = op("src", 0, 30240, prior)
        local = op("recv_work", 1, 12960)
        transfer = op("transfer", 1, payload, None if detached else source, lane=1)
        join = op("join", 1, 21600, transfer, local)
        peer = op("peer", 2, rival)
        barrier = op("barrier", 2, 0, None if detached else join, peer)
        op("tail", 2, 8640, barrier)
        return execute(builder, machine=machine(3), compact=compact)

    def test_three_rank_critical_path(self):
        for rival, expected, path in ((25920, 16, ["src", "transfer", "join", "barrier", "tail"]),
                                      (73440, 19, ["peer", "barrier", "tail"])):
            record = self.run_graph(rival=rival)
            self.assertIsNone(record.failure)
            self.assertEqual(record.time_ns, expected)
            self.assertEqual([c.instance.instruction.operation for c in critical_path(record)], path)
        self.assertEqual(self.run_graph(payload=17280).time_ns, 18)
        self.assertEqual(self.run_graph(detached=True).time_ns, 10)

    def test_compressed_progress_preserves_full_schedule(self):
        compact = self.run_graph(prefix=100, compact=True)
        full = self.run_graph(prefix=100)
        for key in ("stats", "signals", "peaks", "boundaries"):
            self.assertEqual(getattr(compact, key), getattr(full, key), key)
        self.assertLess(len(compact.changes), len(full.changes))
        self.assertEqual(compact.time_ns, 116)
        self.assertEqual([c.time_ns for c in compact.select("finish")][-1], 116)
        self.assertEqual(len(compact.select("service")), 106)

    def test_reject_invalid_tasks(self):
        self.assertRaises(Incompatible, ordered, {"src": ["transfer"], "transfer": ["src"]})
        self.assertEqual(self.run_graph(payload=-1).failure.status, "INVALID_INPUT")

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_physical_work_by_tensor_shard(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import ModelCase

        class Activation(torch.nn.Module):
            def forward(self, x):
                return (x.relu().sum(),)

        case = ModelCase()
        case.setUp()
        bundle = case.model.extract(Activation, loss="sum", tensors=(TensorSpec((2, 5), "FP32"),))
        task = case.captured(bundle, pair=True)
        task["global_batch"] = 1
        for tail in ("uneven", "pad"):
            for rule in case.env["catalogs"]["layouts"]:
                if rule["op"] == "aten.relu.default":
                    rule.update(axes=dict(arg0=1, out0=1), tail=tail)
                elif rule["op"] == "aten.sum.default":
                    rule.update(axes=dict(arg0=1), tail=tail)
            pred = case.checked_prediction(bundle, T=2, domains=[[0, 1]])
            trace, = pred.evaluation.records
            services = {e.instance.instruction: e.detail["profile"].key for e in trace.select("service")}
            for rank in (0, 1):
                valid = 6 - 2 * rank
                physical = 6 if tail == "pad" else valid
                for op, count, offset in (("aten.relu.default", "max", 0), ("aten.sum.default", "add", 1)):
                    key, = [k for k in services if k.rank == rank and k.operation == op]
                    cost = pred.plan.base.instructions[key].cost
                    self.assertEqual(services[key]["shape"][0], (2, physical // 2))
                    if op == "aten.relu.default":
                        self.assertEqual(services[key]["strides"], ((5, 1), (physical // 2, 1)))
                        read, = [a for a in cost.accesses if a.mode == "read"]
                        self.assertEqual(read.interval, ((0, 32), (12, 40))[rank])
                    self.assertEqual(cost.effectiveWork.counts[count], valid - offset)
                    self.assertEqual(cost.executedWork.counts[count], physical - offset)

    def test_vector_reduction_only_combines_contracted_rows(self):
        from costmodel.model.builder import GraphBuilder
        from costmodel.model.graph import TensorSpec, WorkDomain
        from costmodel.planning.compiler import PlanCompiler
        from costmodel.task.catalog import RuleCatalog

        ops = ("Reduce", "aten.relu.default")
        service = dict(key=dict(device="g0"), totals={"wire": 1}, peaks={"wire": 100}, effective={"wire": 1})
        catalog = RuleCatalog.build(dict(version=1,
            layouts=[dict(id="l" + op, version=1, op=op) for op in ops],
            kernels=[dict(id="k" + op, version=1, op=op, stages=[service]) for op in ops],
            exchanges=[dict(id="ring", version=1, service=service)]))
        for axis, adds, size in ((0, 4, 4), (-1, 6, 2)):
            b = GraphBuilder()
            x = b.source("x", TensorSpec((4, 4)))
            y = b.append("Reduce", {"x": x}, {"axis": axis}, {"y": TensorSpec((4,))},
                         WorkDomain(dict(g=4, k=4)), traits=dict(reduce_axis=True))["y"]
            z = b.append(ops[1], {"arg0": y}, dict(target=ops[1]), {"out0": TensorSpec((4,))},
                         WorkDomain(dict(size=4, input=4, source=4)), traits=dict(captured=True))["out0"]
            refs = (x, y, z) if axis else (x,)
            b.metadata.update(row_axes={v.value_id: (0, "supervised") for v in refs}, tokens=4, supervised=4)
            base = PlanCompiler(catalog=catalog).lower(b.freeze(), dict(C=2))
            self.assertEqual([(c.request.kind, c.request.size) for c in base.exchanges.calls],
                             [] if axis else [("AllReduce", 8)])
            for rank in base.ranks.values():
                by_op = {t.id.operation: t for t in rank.instructions}
                self.assertEqual(by_op["Reduce"].cost.effectiveWork.counts["add"], adds)
                self.assertEqual(by_op[ops[1]].cost.effectiveWork.counts["max"], size)
                producer = by_op["Reduce" if axis else "AllReduce"]
                self.assertIn(producer.id, by_op[ops[1]].predecessors)

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_shared_row_sums_serve_primal_and_adjoint(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import ModelCase

        class Projection(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                y = super().forward(x)
                if mode == "terminal":
                    return ((y * y).sum(),)
                s = y.sum()
                return (s * s if mode == "square" else (y * s).sum(),)

        for mode, phases in (("terminal", []), ("square", ["forward"]), ("broadcast", ["forward", "backward"])):
            case = ModelCase()
            case.setUp()
            bundle = case.model.extract(Projection, loss="sum", tensors=[TensorSpec((4, 3))])
            task = case.captured(bundle, pair=True)
            packs = task["load"]["sequences"][0]["updates"][0]["packs"]
            packs.append(dict(packs[0], sample="b"))
            for config in (dict(D=2), dict(C=2, M=2)):
                if "M" in config:
                    if mode == "square":
                        failure = case.model.predict(bundle, config, case.env, dict(budget=dict(candidates=1)))
                        self.assertFields(failure, status="PENDING", reason="missing_implementation")
                    for rank in range(2):
                        resource = f"g{rank}.BF16"
                        service = dict(key=dict(device=f"g{rank}"), discrete=dict(slots=1),
                                       peaks={resource: 1000}, effective={resource: 60}, resources=[resource])
                        case.env["catalogs"]["exchanges"].append(dict(id=f"sum{rank}", version=1,
                            kinds=["Accumulate"], match=dict(members=[rank]), service=service))
                result = case.checked_prediction(bundle, gradients=dict(dtype="FP32"), **config)
                base = result.plan.base
                records = [x for x in base.exchanges.calls if x.request.attributes.get("row_sum")]
                reductions = [x for x in records if x.request.kind == "AllReduce"]
                self.assertCountEqual([x.request.position[3] for x in reductions], phases)
                for x in reductions:
                    self.assertCountEqual([(m.payload, m.reduce) for m in x.messages], [(2, True), (2, False)])
                    self.assertEqual([m.shard.reduction for m in x.request.inputs], ["sum", "sum"])
                    for m in x.request.outputs:
                        self.assertEqual(m.shard.reduction, "complete")
                        readers = [v for v in base.instructions.values() if m in v.reads.values()]
                        self.assertTrue(readers)
                        for v in readers:
                            self.assertTrue(any(k.operation == "AllReduce" for k in v.predecessors))
                sums = [v for k, v in base.instructions.items() if k.operation == "Accumulate"]
                self.assertEqual(len(sums), 2 * len(phases) if "M" in config else 0)
                for v in sums:
                    self.assertEqual(v.cost.executedWork.counts["reduce_bytes"], 2)
                    self.assertEqual(v.stages[0]["key"]["arity"], 2)
            if mode == "square":
                del case.env["catalogs"]["exchanges"][0]["service"]
                failure = case.model.predict(bundle, dict(D=2), case.env, dict(budget=dict(candidates=1)))
                self.assertFields(failure, status="PENDING", reason="missing_service")

    def test_previous_cache_key_rebinds_unchanged_plan(self):
        from dataclasses import replace
        from costmodel.prediction import predict

        raw = dict(config("f5"), budget=dict(candidates=1))
        current = predict(raw, allow_static=True)
        # Produced by the D05.v4 writer with the same input and devices.
        prior = replace(current.plan.schedule, base="44af72c97774fe06ff3635041d50247990a1769936b4eb229adc7de85d909962")
        self.assertNotEqual(current.plan.schedule.base, prior.base)
        migrated = predict(raw, allow_static=True, schedule=prior)
        self.assertEqual(migrated.evaluation, current.evaluation)
        self.assertEqual(migrated.coverage["solves"], 0)

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_port_layout_annotations_preserve_physical_lock_identity(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import ModelCase

        class Additive(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                y = super().forward(x)
                return ((y * y).sum(),)

        case = ModelCase()
        case.setUp()
        bundle = case.model.extract(Additive, tensors=[TensorSpec((4, 3))], loss="sum")
        task = case.captured(bundle, pair=True)
        task["length"] = task["load"]["length"] = 2
        packs = task["load"]["sequences"][0]["updates"][0]["packs"]
        packs[:] = [dict(packs[0], sample=str(i), capacity=2, documents=[[0, 2]],
                         labels=[[0, 1, 1], [1, 1, 1]]) for i in range(2)]
        result = case.checked_prediction(bundle, D=2, C=1, M=1, gradients=dict(dtype="FP32"))
        prepared, plan = result.prepared, result.plan
        self.assertIn("port_layouts", prepared.graph.metadata)
        # Full base and schedule fingerprints from the D05.v4 and D05.v5 writers.
        for base_key, lock_key in (
            ("75239932003a3ef1d6544d9b904e99065968a49069ceb6b3c9b5fff113de8582",
             "1b886b2fad9aca992d08f508e51215980dd84a2bdfbac6f486b5b6397afdfeab"),
            ("9c153268889b844ccd631c4dda8e48978a01efb94dc4e44273232f09433df844",
             "e7a9567bc6aa3bee90b21198dba053eccc329b2576fa938e39ac68c188f4ebc4"),
        ):
            prior = replace(plan.schedule, base=base_key)
            self.assertEqual(prior.fingerprint, lock_key)
            self.assertEqual(case.model.replay(prepared, plan.base, prior), result.evaluation)
            self.assertEqual(case.model.replay(prepared, plan.base, replace(prior, queues={})).status, "REJECTED")
        # A stale graph identity must not be repaired by projecting away annotations.
        stale = dict(prepared.snapshot.implementation, graph="stale")
        forged = replace(prepared, snapshot=replace(prepared.snapshot, implementation=stale))
        compiled = case.model.compile(forged, plan.base.training)
        self.assertFalse(compiled.matches_lock(prior, forged))
        self.assertEqual(case.model.replay(forged, compiled, prior).status, "REJECTED")
        # D05.v3 used contiguous (5, 1) strides for a broadcast that now uses (0, 0).
        changed = replace(plan.schedule, base="17ee5c5d09e77f51783105fbc69b8567a3c9ddce3c4c13cf25e44dd4b6dd1049")
        self.assertEqual(changed.fingerprint, "43d599cf182f7f3fca05566b295ebfa575c855119074c77538065b7397d3d9c4")
        refused = case.model.replay(prepared, plan.base, changed)
        self.assertEqual(refused.reasons[0].reason, "base")
        self.assertFalse(refused.records)

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_parameter_gradient_rows_do_not_follow_the_token_axis(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import ModelCase

        class Shared(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty(width, 5, dtype=torch.bfloat16))

            def forward(self, x):
                y = (x @ self.w).sum()
                other = self.w.T.sum() + self.w.sum() if mixed else (x @ self.w).relu().sum()
                return (y + other,)

        for waves, width, mixed in ((1, 3, False), (1, 4, False), (1, 4, True), (2, 8, True)):
            with self.subTest(waves=waves, width=width, mixed=mixed):
                case = ModelCase()
                case.setUp()
                bundle = case.model.extract(Shared, loss="sum", tensors=[TensorSpec((4*waves, width))])
                task = case.captured(bundle, pair=True)
                task["global_batch"] = 2*waves
                packs = task["load"]["sequences"][0]["updates"][0]["packs"]
                packs[:] = [dict(packs[0], sample=str(i)) for i in range(2*waves)]
                result = case.checked_prediction(bundle, D=2, M=waves, gradients=dict(dtype="FP32"))
                shape = (width, 5)
                for rank in (0, 1):
                    items = [v for k, v in result.plan.base.instructions.items() if k.rank == rank]
                    sums = [v for v in items if v.id.operation == "aten.add.Tensor"
                            and v.phase == "backward" and next(iter(v.cost.outputs.values())).shape != (2, width)]
                    self.assertEqual(len(sums), waves * (2 if mixed else 1))
                    gated = [v for v in sums if v.stages[0]["key"].get("alpha") == 0]
                    self.assertEqual(len(gated), waves - int(rank == 0) if mixed else 0)
                    for v in gated:
                        self.assertEqual(v.cost.executedWork.counts["mul"], width * 5)
                    for v in sums:
                        self.assertEqual([p.shape for p in v.cost.inputs.values()], [shape, shape])
                        self.assertEqual(next(iter(v.cost.outputs.values())).shape, shape)
                        for work in (v.cost.effectiveWork, v.cost.executedWork):
                            self.assertEqual(work.counts["add"], width * 5)
                    for op, ports in (("Submit", "inputs"), ("Finalize", "outputs"), ("Aggregate", "inputs")):
                        shapes = [p.shape for v in items if v.id.operation == op
                                  for p in getattr(v.cost, ports).values()]
                        self.assertTrue(shapes and set(shapes) == {shape}, (op, shapes))
                    for v in items:
                        if v.id.operation == "LinearDW":
                            self.assertEqual(v.cost.effectiveWork.flops, 2 * 2 * width * 5)
                        if v.id.operation == "aten.t.default" and v.phase == "forward":
                            self.assertEqual(v.stages[0]["key"]["strides"], ((5, 1), (1, 5)))

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_local_transpose_and_split_keep_storage_strides(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import ModelCase

        class Views(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                a, b = super().forward(x.t()).split(3, dim=1)
                return (a.relu().sum() + b.sum(),)

        case = ModelCase()
        case.setUp()
        spec = TensorSpec((4, 4), axes=("feature", "tokens"))
        bundle = case.model.extract(Views, loss="sum", tensors=[spec])
        task = case.captured(bundle, pair=True)
        packs = task["load"]["sequences"][0]["updates"][0]["packs"]
        packs.append(dict(packs[0], sample="other"))
        result = case.checked_prediction(bundle, D=2, gradients=dict(dtype="FP32"))
        for rank in range(2):
            launches = [v for k, v in result.plan.base.instructions.items() if k.rank == rank]
            kernels = {v.id.operation: v.stages[0]["key"] for v in launches if v.stages}
            self.assertEqual(kernels["Linear"]["strides"][0], (1, 2))
            self.assertEqual(kernels["LinearDX"]["strides"][-1], (1, 2))
            self.assertEqual(kernels["aten.split.Tensor"]["strides"], ((5, 1),) * 3)
            self.assertEqual(kernels["aten.relu.default"]["strides"], ((5, 1), (3, 1)))
            right, = [v for v in launches if v.id.operation == "aten.sum.default"
                      and v.stages[0]["key"]["shape"][0] == (2, 2)]
            self.assertEqual(right.stages[0]["key"]["strides"][0], (5, 1))
            read, = [a for a in right.cost.accesses if a.mode == "read"]
            self.assertEqual(read.interval, (6, 20))

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_broadcast_gradient_requires_matching_strides(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.planning.executable import PlanCompiler
        from tests.test_operator_reuse import ModelCase

        class Loss(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                return (super().forward(x).sum(),)

        case = ModelCase()
        case.setUp()
        bundle = case.model.extract(Loss, loss="sum", tensors=[TensorSpec((2, 3))])
        catalog = case.env["catalogs"]
        performance = catalog["performance"]
        task = case.captured(bundle)
        kernels = catalog["kernels"]
        dx_rule = next(rule for rule in kernels if rule["op"] == "LinearDX")
        kernels.append(dict(dx_rule, id="other-dx"))
        prepared = case.prepare(bundle)
        compiler = PlanCompiler(prepared)
        decision, = compiler.preview(prepared.graph, {}).decisions
        self.assertEqual(len(decision.options), 2)
        # Reuse the implementation cache across policies on the same bound call.
        for option in decision.options:
            copy = dict(reader=decision.key[0], input="dy")
            for policy, stride in (({}, (0, 0)), (dict(copies=[copy]), (5, 1)), ({}, (0, 0))):
                branch = dict(implementations={decision.key: option}, policy=policy)
                warm = compiler.lower(prepared.graph, branch)
                self.assertEqual(warm.fingerprint, case.model.compile(prepared, branch).fingerprint)
                dx, = [v for k, v in warm.instructions.items() if k.operation == "LinearDX"]
                self.assertEqual(dx.stages[0]["key"]["strides"][0], stride)
        kernels.pop()
        catalog["performance"] = performance
        performance["mode"] = "mixed"
        for rule in catalog["kernels"]:
            if rule["op"] == "LinearDW":
                rule["stages"] = [dict(key=rule["key"])]
            elif rule["op"].startswith("Linear"):
                del rule["stages"]
        policy = dict(window="drain", budget=dict(candidates=1))
        missed = case.model.predict(bundle, {}, case.env, policy)
        self.assertEqual(missed.status, "PENDING")
        self.assertEqual(missed.evaluation.records[0].failure.reason, "uncovered")
        for point in performance["points"]:
            if point["key"]["kernel"] in ("LinearDX", "LinearDW"):
                point["key"]["strides"][0] = (0, 0)
        result = case.checked_prediction(bundle)
        base = result.plan.base
        for k, v in base.instructions.items():
            if k.operation in ("LinearDX", "LinearDW"):
                self.assertEqual(v.stages[0]["key"]["strides"][0], (0, 0))
                dy, = [a for a in v.cost.accesses if a.port[-1] == "dy"]
                self.assertEqual(dy.interval, (0, 2))
                self.assertEqual(base.storage.objects[dy.storage].size, 2)
        task["precision_policy"] = dict(operators={"root.Linear": dict(dx=dict(
            inputs=dict(dy=dict(format="fp4", group=2, materialize_qdq=True))))})
        plan = case.model.compile(case.prepare(bundle), {})
        dx, = [v for k, v in plan.instructions.items() if k.operation == "LinearDX"]
        cast, compute = dx.stages
        self.assertEqual(cast["key"]["strides"], ((0, 0), (5, 1)))
        self.assertEqual(compute["key"]["strides"][0], (5, 1))

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_read_only_parameter_storage_is_initialized_once(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import ModelCase

        class Shared(torch.nn.Module):
            def __init__(self):
                super().__init__()
                data = torch.empty(256, 3, dtype=torch.bfloat16)
                self.a = torch.nn.Parameter(data[128:129].expand(5, 3), requires_grad=False)
                self.b = torch.nn.Parameter(data[125:130], requires_grad=False)

            def forward(self, x):
                return ((x @ self.a.t() + x @ self.b.t()).sum(),)

        case = ModelCase()
        case.setUp()
        bundle = case.model.extract(Shared, loss="sum", tensors=[TensorSpec((2, 3))])
        case.captured(bundle)
        storage = case.checked_prediction(bundle).plan.base.storage
        sid = storage.states[0, "a", "weight"]
        accesses = [(k.operation, a) for k, items in storage.accesses.items() for a in items if a.storage == sid]
        writes = [(op, a.interval) for op, a in accesses if a.mode == "write"]
        self.assertEqual(writes, [("Initialize", (0, 1536))])
        reads = {a.interval: (a.requested, a.transactions) for op, a in accesses if op == "Linear"}
        self.assertEqual(reads, {(768, 774): (30, (6,)), (750, 780): (30, (5, 6))})

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_random_draw_identity_follows_local_region(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from tests.test_operator_reuse import CaptureTests

        class Noise(torch.nn.Linear):
            def __init__(self):
                super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                projected = super().forward(x * torch.rand_like(x))
                return (projected.sum() + (self.weight * torch.rand_like(self.weight)).sum(),)

        case = CaptureTests()
        case.setUp()
        spec = TensorSpec((6, 3), differentiable=False)
        bundle = case.model.extract(Noise, tensors=[spec], loss="sum")
        for dims in (dict(D=2), dict(C=2, M=2), dict(T=2, domains=[[0, 1]])):
            case._scope_inputs(bundle, [6] if "T" in dims else [2, 4], 2)
            graph = case.prepare(bundle).graph
            rows, weights = [n.id.index for n in graph.calls if n.traits.get("rng_stream")]
            policy = dict(values=[dict(node=weights, mode="replay")])
            result = case.checked_prediction(bundle, policy=policy, **dims)
            draws = {}
            for key, t in result.plan.base.instructions.items():
                if t.attrs.get("traits", {}).get("rng_stream"):
                    draws[t.attrs["local"], key.purpose] = t.attrs["random_key"]
            for wave in range(dims.get("M", 1)):
                for node, shared in ((rows, "T" in dims), (weights, "D" not in dims)):
                    left, right = [draws[(node, wave, r), "original"] for r in (0, 1)]
                    self.assertEqual(left == right, shared)
                    if wave:
                        self.assertNotEqual(left, draws[(node, 0, 0), "original"])
                    if node == weights:
                        self.assertEqual(left, draws[(node, wave, 0), "replay"])
                        self.assertEqual(right, draws[(node, wave, 1), "replay"])

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_empty_views_keep_the_backing_without_reading_it(self):
        import torch
        from tests.test_operator_reuse import CaptureTests, TensorSpec
        from costmodel.prediction import predict

        class Empty(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 6, bias=False, dtype=precision)
                backing = torch.empty(length, dtype=precision)
                if row:
                    self.register_buffer("unused", backing[:2])
                view = backing.as_strided((4, 0), (2, 1), 17) if row else backing.as_strided((2, 0, 3), (3, 2, 1), 17)
                self.register_buffer("view", view)

            def forward(self, x):
                if row:
                    x = torch.cat((x, self.view), 1)
                else:
                    self.view.add_(1)
                y = super().forward(x)
                return (y.sum() if row else y.sum() + self.view.sum(),)

        case = CaptureTests()
        case.setUp()
        model = case.model
        for row, precision, dtype, width in ((False, torch.bfloat16, "BF16", 2), (True, torch.float32, "FP32", 4)):
            for length in (0, 8):
                bundle = model.extract(Empty, loss="sum", tensors=[TensorSpec((4, 4), dtype, False)])
                if row:
                    raw = config("row-block")
                    raw["training"]["sequence_length"] = 4
                    raw["hardware"]["service"]["aten.cat.default"] = dict(sm=2, flops=0, hbm_bytes=64)
                    result = predict(raw, bundle=bundle, allow_static=True)
                else:
                    case._waves(bundle, [4])
                    result = model.predict(bundle, {}, case.env, dict(window="drain", budget=dict(candidates=1)))
                self.assertEqual(result.status, "ESTIMATED")
                if row:
                    packed = result.plan.base.packed
                    c = packed.columns
                    self.assertEqual({c.reads[i] for i in c.keys if packed.key(i).operation == "concat"}, {1})
                plans = (result.plan, result.plan.materialize()) if row else (result.plan,)
                for plan in plans:
                    replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
                    self.assertEqual(replay.step_ns, result.evaluation.step_ns)
                    storage = plan.storage
                    for rank in range(2 if row else 1):
                        sid = storage.states[rank, "view", "buffer"]
                        if row:
                            self.assertEqual(storage.states[rank, "unused", "buffer"], sid)
                        self.assertIn(sid, storage.initial)
                        self.assertEqual(storage.objects[sid].size, length*width)
                    if not row:
                        accesses = [a for group in storage.accesses.values() for a in group if a.storage == sid]
                        self.assertTrue(accesses)
                        for access in accesses:
                            self.assertFields(access, interval=(length*width,)*2, logical=0,
                                              requested=0, transactions=())

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_join_keeps_ordered_ports(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Join(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 6, bias=False)

            def forward(self, x, *rest):
                if split:
                    left, right = x.split(2, dim=1)
                else:
                    left, right = x, rest[0] if rest else x
                return (super().forward(torch.cat((right, left), dim=-1)).sum(),)

        model = CostModel()
        for split, inputs, grad in ((False, 2, True), (False, 1, False), (True, 1, True)):
            spec = TensorSpec((8, 4 if split else 2), "FP32", grad, axes=("tokens", "feature"))
            bundle = model.extract(Join, loss="sum", tensors=[spec]*inputs)
            raw = config("row-block")
            raw["training"]["global_batch_size"] = 2
            missing = predict(raw, bundle=bundle, allow_static=True)
            self.assertFields(missing, status="PENDING", reason="missing_service", location="aten.cat.default")
            raw["hardware"]["service"]["aten.cat.default"] = dict(sm=2, flops=0, hbm_bytes=64)
            result = predict(raw, bundle=bundle, allow_static=True)
            self.assertEqual(result.status, "ESTIMATED")
            packed = result.plan.base.packed
            c = packed.columns
            joins = [i for i in c.keys if packed.key(i).operation == "concat"]
            self.assertEqual(len(joins), 24 if split else 16)
            for i in joins:
                self.assertEqual(c.reads[i], 2)
                a, b = c.deps(i)[:2]
                if packed.key(i).stage != "backward":
                    if inputs == 2:
                        self.assertGreater(c.node[a], c.node[b])
                    else:
                        self.assertEqual(a, b)
                self.assertEqual(c.slots[i], 32)
            for plan in (result.plan, result.plan.materialize()):
                replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
                self.assertEqual(replay.step_ns, result.evaluation.step_ns)

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_route_uses_actual_partition_and_index_pair(self):
        import torch
        from collections import Counter
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Routed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4, bias=False) for _ in range(4))
                self.partitions = []
                for layer in range(2):
                    start = 1 if shared else 1 + layer*2
                    route = dict(index=start, inverse=start+1, topk=1, experts=2, capacity=12,
                                 order="source", padding=0, overflow="none", merge="permutation")
                    projections = [dict(owner=f"blocks.{layer*2+e}.weight", expert=e, role="Linear")
                                   for e in range(2)]
                    self.partitions.append(dict(layer=layer, rows=12, route=route, projections=projections))

            def forward(self, x, index, inverse, *second):
                for layer, (src, dst) in enumerate(((index, inverse), second or (index, inverse))):
                    parts = x.index_select(0, src).split(8)
                    blocks = [self.blocks[2*layer+e](part) for e, part in enumerate(parts)]
                    x = torch.cat(blocks).index_select(0, dst)
                return (x.sum(),)

        model = CostModel()
        first = [[0, 1, 0], [0, 0, 1]]
        second = [[0, 0, 1], [1, 0, 0]]
        raw = config("row-block")
        services = raw["hardware"]["service"]
        services["dma"]["bytes"] = [4, 32, 64]
        for op in ("Linear", "LinearDW", "LinearDX"):
            services[op].update(flops=64, hbm_bytes=128)
        services["seed_block"].update(hbm_bytes=32)
        services["loss_row_block_sum"].update(flops=7, hbm_bytes=36)
        services["add"].update(flops=16, hbm_bytes=192)
        services["sgd"].update(flops=32, hbm_bytes=192)
        pair = [TensorSpec((12,), dtype, False) for dtype in ("int32", "int64")]
        for shared in (True, False):
            ids = pair if shared else pair + pair[::-1]
            inputs = [TensorSpec((12, 4), "FP32"), *ids]
            bundle = model.extract(Routed, loss="sum", tensors=inputs)
            tables = {0: first, 1: first if shared else second}
            raw["training"].update(ep=2, sequence_length=12, global_batch_size=2, route_blocks=tables)
            result = predict(raw, bundle=bundle, allow_static=True)
            self.assertEqual(result.status, "ESTIMATED")
            packed = result.plan.base.packed
            c = packed.columns
            labels = [packed.key(i).operation for i in c.keys]
            indices = {i for i, label in enumerate(labels) if label == "index"}
            self.assertEqual(len(indices), 12 if shared else 24)
            self.assertEqual({c.slots[i] for i in indices}, {24})
            sources = Counter((c.node[i], c.wave[i], c.rank[i], c.block[i]) for i in indices)
            self.assertEqual(len(sources), len(indices))
            for i, label in enumerate(labels):
                if label == "EP":
                    data, table = c.deps(i)
                    self.assertIn(table, indices)
                    self.assertEqual((c.wave[i], c.block[i]), (c.wave[table], c.block[table]))
                    self.assertEqual(c.peer[data], c.rank[i])
            for label in ("F", "R", "DX", "DW"):
                self.assertEqual(Counter(c.rank[i] for i in c.keys if labels[i] == label), {0: 16, 1: 8})
            for plan in (result.plan, result.plan.materialize()):
                replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
                self.assertEqual(replay.step_ns, result.evaluation.step_ns)
            # An ample capacity cannot change an 8/4 split into 6/6 or 12/0.
            for invalid in ([[0, 1, 0], [1, 0, 1]], [[0, 0, 0], [0, 0, 0]]):
                raw["training"]["route_blocks"] = {0: invalid, 1: invalid}
                self.assertFields(predict(raw, bundle=bundle, allow_static=True), status="REJECTED", reason="route")
            if shared:
                raw["training"]["route_blocks"] = {0: first, 1: second}
                self.assertFields(predict(raw, bundle=bundle, allow_static=True), status="REJECTED", reason="route")

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_idle_and_frozen_expert_owners(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Experts(torch.nn.Module):
            def __init__(self, fault=None):
                super().__init__()
                self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4, bias=False) for _ in range(3))
                backing = torch.empty(8192, 4)
                for layer, table in zip(self.blocks, (backing[:4], backing[-4:])):
                    layer.weight = torch.nn.Parameter(table, requires_grad=False)
                route = dict(index=1, inverse=2, topk=1, experts=3, capacity=12,
                             order="source", padding=0, overflow="none", merge="permutation")
                projections = [dict(owner=f"blocks.{i}.weight", expert=i, role="Linear") for i in range(3)]
                if fault == "missing":
                    projections.pop()
                if fault == "duplicate":
                    projections.append(projections[0])
                if fault == "wrong":
                    projections[1]["expert"] = 0
                self.partitions = [dict(layer=0, rows=12, route=route, projections=projections)]

            def forward(self, x, index, inverse):
                parts = x.index_select(0, index).chunk(3)
                rows = [layer(part) for layer, part in zip(self.blocks, parts)]
                rows[0] = self.blocks[0](rows[0])
                return (torch.cat(rows).index_select(0, inverse).sum(),)

        model = CostModel()
        raw = config("row-block")
        raw["training"].update(cp=3, ep=3, world_size=3, sequence_length=12,
                               route_blocks={0: [[0, 0], [1, 1], [2, 2]]})
        raw["training"]["optimizer"]["momentum"] = 0.9
        raw["hardware"]["device"].update(count=3, physical_bytes=135*1024, reserve_bytes=0)
        services = raw["hardware"]["service"]
        services["dma"]["bytes"] = [4, 32, 64]
        for op in ("Linear", "LinearDX", "LinearDW"):
            services[op].update(flops=64, hbm_bytes=128)
        services["seed_block"].update(hbm_bytes=32)
        services["loss_row_block_sum"].update(flops=7, hbm_bytes=36)
        services["add"].update(flops=16, hbm_bytes=192)
        services["initialize_momentum"] = dict(sm=2, flops=0, hbm_bytes=64)
        services["momentum_sgd"] = dict(sm=2, flops=64, hbm_bytes=320)
        ids = TensorSpec((12,), "int64", False)
        specs = [TensorSpec((12, 4), "FP32"), ids, ids]
        for mode in ("missing", "duplicate", "wrong"):
            bundle = model.extract(lambda: Experts(mode), loss="sum", tensors=specs)
            self.assertFields(predict(raw, bundle=bundle, allow_static=True), status="REJECTED", reason="route")
        bundle = model.extract(Experts, loss="sum", tensors=specs)
        for ep, frozen, trained in ((3, [0, 1], [2]), (1, [0, 1, 2], [0, 1, 2])):
            raw["training"]["ep"] = ep
            result = predict(raw, bundle=bundle, allow_static=True)
            self.assertEqual(result.status, "ESTIMATED")
            packed = result.plan.base.packed
            c = packed.columns
            labels = [packed.key(i).operation for i in c.keys]
            owners = [i for i in c.keys if labels[i] == "W" and c.persistent[i]]
            self.assertEqual(sorted(c.rank[i] for i in owners), frozen)
            for i in owners:
                self.assertEqual(c.slots[i], 131072)
                self.assertEqual(bool(packed.object(i).release[1:]), c.rank[i] in (0, 1))
            self.assertEqual([c.rank[i] for i in c.keys if labels[i] == "DW"], [2, 2])
            for role in ("init", "update"):
                self.assertEqual(sorted(c.rank[i] for i in c.keys if labels[i] == role), trained)
            # In EP=1 the root receives rank 2's complete gradient and sends
            # it to both replicas. No local zero gradient or extra add is needed.
            packets = [(c.rank[i], c.peer[i]) for i in c.keys if c.peer[i] != c.rank[i] and c.slots[i] == 64]
            self.assertCountEqual(packets, [(2, 0), (0, 1), (0, 2)] if ep == 1 else [])
            self.assertNotIn("add", labels)
            for plan in (result.plan, result.plan.materialize()):
                replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
                self.assertEqual(replay.step_ns, result.evaluation.step_ns)

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_resident_buffers(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Table(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 6, bias=False)
                data = torch.empty(4096, 4)
                self.register_buffer("table", view(data))
                self.register_buffer("prefix", data[:8])
                self.register_buffer("count", torch.empty((), dtype=torch.int32))

            def forward(self, x):
                return (super().forward(self.table).sum(),)

        model = CostModel()
        views = ((lambda data: data[-8:].view(4, 8).t(), (1, 8), (65408, 65536)),
                 (lambda data: data[-1:].expand(8, 4), (0, 1), (65520, 65536)))
        for view, stride, interval in views:
            spec = TensorSpec((8, 4), "FP32", differentiable=False)
            bundle = model.extract(Table, loss="sum", tensors=[spec])
            raw = config("row-block")
            raw["training"]["global_batch_size"] = 2
            result = predict(raw, bundle=loads(dumps(bundle)), allow_static=True)
            self.assertEqual(result.status, "ESTIMATED")
            base = result.plan.base
            rows = base.packed
            c = rows.columns
            for rank in (0, 1):
                table = rows.states[rank, "table", "buffer"]
                self.assertEqual(table, rows.states[rank, "prefix", "buffer"])
                self.assertFields(rows.objects[table], size=65536, persistent=True)
                count = rows.states[rank, "count", "buffer"]
                self.assertFields(rows.objects[count], size=4, persistent=True)
                self.assertEqual(rows.objects[count].release, (count.ordinal,))
                readers = rows.objects[table].release[1:]
                for wave in (0, 1):
                    roles = sorted(rows.key(i).operation for i in readers if c.wave[i] == wave)
                    self.assertEqual(roles, ["DW", "DW", "F", "F", "R", "R"])
                self.assertGreaterEqual(result.evaluation.capacity[rank, "device"].peak, 65540)
            for key, template in base.instructions.items():
                if key.operation == "Linear":
                    self.assertEqual(template.stages[0]["key"]["strides"][0], stride)
                    sid = rows.templates.states[0, "table", "buffer"]
                    access, = [a for a in template.cost.accesses if a.storage == sid]
                    self.assertEqual(access.interval, interval)
            materialized = result.plan.materialize()
            self.assertEqual(materialized.base.storage.states, rows.states)
            self.assertEqual(materialized.base.storage.initial, rows.initial)
            for plan in (result.plan, materialized):
                replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
                self.assertEqual(replay.step_ns, result.evaluation.step_ns)
                for rank in (0, 1):
                    key = rank, "device"
                    self.assertEqual(replay.capacity[key].peak, result.evaluation.capacity[key].peak)
            raw["hardware"]["device"].update(physical_bytes=65535, reserve_bytes=0)
            self.assertEqual(predict(raw, bundle=bundle, allow_static=True).status, "OOM")

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_empty_owner_survives_materialization(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Empty(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 6, bias=False)
                self.register_buffer("unused", torch.empty(length))

            def forward(self, x, y):
                return (super().forward(y).sum(),)

        model = CostModel()
        raw = config("row-block")
        raw["training"]["sequence_length"] = 4
        x = TensorSpec((4, 4), "FP32", differentiable=False)
        y = replace(x, axes=("tokens", "feature"))
        for length in (0, 1):
            bundle = model.extract(Empty, loss="sum", tensors=[x, y])
            result = predict(raw, bundle=bundle, allow_static=True)
            self.assertEqual(result.status, "ESTIMATED")
            for plan in (result.plan, result.plan.materialize()):
                storage = plan.storage
                replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
                self.assertEqual(replay.step_ns, result.evaluation.step_ns)
                for rank, baseline in enumerate((384, 288)):
                    sid = storage.states[rank, "unused", "buffer"]
                    self.assertIn(sid, storage.initial)
                    self.assertFields(storage.objects[sid], size=4 * length, persistent=True)
                    self.assertEqual(replay.capacity[rank, "device"].peak, baseline + 4 * length)

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_buffer_transfer_boundary(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Chain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("table", torch.empty(n, 4)[-8:])
                first = []
                if project:
                    self.left = torch.nn.Linear(4, 6, bias=False)
                    first.append(dict(owner="left.weight", role="Linear"))
                self.right = torch.nn.Linear(6 if project else 4, 4 if project else 6, bias=False)
                second = [dict(owner="right.weight", role="Linear")]
                self.partitions = [dict(layer=i, route=None, projections=p)
                                   for i, p in enumerate((first, second))]

            def forward(self, x):
                rows = self.left(self.table) if project else self.table
                return (self.right(rows).sum(),)

        model = CostModel()
        raw = config("row-block")
        raw["training"].update(pp=2, cp=1)
        services = raw["hardware"]["service"]
        services["dma"]["bytes"] = [4, 32, 48, 96, 65536]
        project = False
        n = raw["training"]["sequence_length"] = 2
        spec = TensorSpec((2, 4), "FP32", differentiable=False)
        bundle = model.extract(Chain, loss="sum", tensors=[spec])
        direct = predict(raw, bundle=bundle, allow_static=True)
        base = direct.plan.base
        self.assertEqual([(k.source, k.destination, m.payload)
                          for k, m in base.messages.items()], [(0, 1, 32)])
        self.assertEqual(model.replay(direct.prepared, base, direct.plan.schedule), direct.evaluation)
        n = 4096
        raw["training"]["sequence_length"] = 8
        spec = replace(spec, shape=(8, 4))
        bundle = model.extract(Chain, loss="sum", tensors=[spec])
        missing = predict(raw, bundle=bundle, allow_static=True)
        self.assertFields(missing, status="PENDING", reason="row_layout", actual=(0, 1))
        project = True
        services["loss_row_block_sum"].update(flops=7, hbm_bytes=36)
        services["seed_block"]["hbm_bytes"] = 32
        bundle = model.extract(Chain, loss="sum", tensors=[spec])
        result = predict(raw, bundle=bundle, allow_static=True)
        self.assertEqual(result.status, "ESTIMATED")
        base = result.plan.base
        messages = [(k.source, k.destination, m.payload) for k, m in base.messages.items()]
        self.assertCountEqual(messages, [(0, 1, 48), (1, 0, 48)] * 4)
        self.assertEqual(model.replay(result.prepared, base, result.plan.schedule), result.evaluation)

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_input_scope(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Project(torch.nn.Linear):
            def __init__(self):
                super().__init__(4, 6, bias=False)
                self.register_buffer("table", torch.empty(4096, 4)[:4])

            def forward(self, x):
                if mutate:
                    self.table.add_(1)
                return (super().forward(x).sum(),)

        raw = config("row-block")
        raw["training"]["sequence_length"] = 4
        mutate = False
        model = CostModel()
        for axes in ((), ("tokens", "features"), ("features", "tokens")):
            spec = TensorSpec((4, 4), "FP32", axes=axes)
            bundle = model.extract(Project, loss="sum", tensors=[spec])
            result = predict(raw, bundle=bundle, allow_static=True)
            if axes and axes[1] == "tokens":
                self.assertFields(result, status="PENDING", reason="row_layout")
                continue
            self.assertEqual(result.status, "ESTIMATED")
            self.assertGreaterEqual(result.evaluation.capacity[0, "device"].peak, 65536)
            limited = deepcopy(raw)
            limited["hardware"]["device"].update(physical_bytes=8192, reserve_bytes=0)
            self.assertEqual(predict(limited, bundle=bundle, allow_static=True).status, "OOM")
        mutate = True
        bundle = model.extract(Project, loss="sum", tensors=[TensorSpec((4, 4), "FP32")])
        result = predict(raw, bundle=bundle, allow_static=True)
        self.assertFields(result, status="PENDING", reason="row_state")

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_weights_reside_before_first_use(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Stack(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.empty(64, 4), requires_grad=False)
                self.b = torch.nn.Parameter(torch.empty(512, 4)[:4])
                self.partitions = [dict(layer=0, rows=128, route=None, projections=[
                    dict(owner="a", expert=None, role="large"),
                    dict(owner="b", expert=None, role="small")])]

            def forward(self, x):
                return (((x @ self.a) @ self.b).sum(),)

        model = CostModel()
        bundle = model.extract(Stack, loss="sum", tensors=[TensorSpec((128, 64), "FP32", False)])
        raw = config("row-block")
        raw["training"].update(world_size=1, cp=1, row_block=128, sequence_length=128, recompute="none")
        raw["hardware"]["service"].update(
            large=dict(sm=2, flops=65536, hbm_bytes=35840), small=dict(sm=2, flops=4096, hbm_bytes=4160),
            loss_row_block_sum=dict(sm=2, flops=511, hbm_bytes=2052), seed_block=dict(sm=2, flops=0, hbm_bytes=2048),
            sgd=dict(sm=2, flops=32, hbm_bytes=192))
        device = raw["hardware"]["device"]
        device.update(count=1, reserve_bytes=0, host_issue_ns=500)
        peak = 1024 + 8192 + 32768 + 2048
        for limit in (8192, 40000, peak - 1, peak):
            device["physical_bytes"] = limit
            result = predict(raw, bundle=bundle, allow_static=True)
            self.assertEqual(result.status, "OOM" if limit < peak else "ESTIMATED")
            plan = result.plan.materialize()
            replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
            self.assertEqual(replay.step_ns, result.evaluation.step_ns)
            self.assertEqual(replay.capacity[0, "device"].peak, result.evaluation.capacity[0, "device"].peak)
            record, = replay.records
            weights = [(e.time_ns, e.detail["size"]) for e in record.select("allocate")
                       if e.instance.instruction.operation == "W"]
            self.assertEqual(weights, [] if limit < 9216 else [(0, 1024), (0, 8192)])
        self.assertEqual(replay.capacity[0, "device"].peak, peak)
        final = tuple(record.select("memory"))[-1].detail["snapshot"]
        self.assertCountEqual([(b.kind, b.size) for b in final.blocks.values()], [("W", 1024), ("update", 64)])

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_parameter_versions(self):
        import torch
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict

        class Tail(torch.nn.Module):
            def __init__(self):
                super().__init__()
                data = torch.empty(2048, 4)
                self.weight = torch.nn.Parameter(data[-6:], requires_grad=train)
                self.table = torch.nn.Parameter(torch.empty(4096, 4)[:2], requires_grad=False)

            def forward(self, x):
                return ((x @ self.weight.t()).sum(),)

        model = CostModel()
        for train in (True, False):
            bundle = model.extract(Tail, loss="sum", tensors=[TensorSpec((8, 4), "FP32")])
            raw = config("row-block")
            raw["training"]["global_batch_size"] = 2
            result = predict(raw, bundle=loads(dumps(bundle)), allow_static=True)
            self.assertEqual(result.status, "ESTIMATED")
            rows = result.plan.base.packed
            for rank in (0, 1):
                columns = rows.columns
                objects = [rows.object(i) for i in columns.keys if columns.rank[i] == rank]
                weights = {o.size:o for o in objects if o.category == "W"}
                updates = [o for o in objects if o.category == "update"]
                self.assertEqual(set(weights), {32768, 65536})
                self.assertTrue(weights[65536].persistent)
                self.assertEqual(weights[32768].persistent, not train)
                self.assertEqual(len(updates), int(train))
                if train:
                    update, = updates
                    self.assertFields(update, size=96, persistent=True)
                    self.assertIn(update.acquire, weights[32768].release)
                self.assertGreaterEqual(result.evaluation.capacity[rank, "device"].peak, 32768 + 65536)
            for plan in (result.plan, result.plan.materialize()):
                replay = model.replay(result.prepared, plan.base, loads(dumps(plan.schedule)))
                self.assertEqual(replay.step_ns, result.evaluation.step_ns)
                self.assertEqual(replay.capacity[0,"device"].peak, result.evaluation.capacity[0,"device"].peak)
            raw["hardware"]["device"].update(physical_bytes=8192, reserve_bytes=0)
            self.assertEqual(predict(raw, bundle=bundle, allow_static=True).status, "OOM")

    @unittest.skipUnless(find_spec("torch"), "AOT capture")
    def test_row_block_replay(self):
        import torch
        from costmodel.common.contracts import InputError
        from costmodel.model.graph import TensorSpec
        from costmodel.prediction import CostModel, predict
        from costmodel.search.search import SearchSession

        dtype = torch.float32

        class Rectangular(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(4, 6, bias=False, dtype=dtype)

            def forward(self, x):
                return (self.layer(x).sum(),)

        model = CostModel()
        bundle = model.extract(Rectangular, loss="sum", tensors=(TensorSpec((8, 4), "FP32"),))
        raw = config("row-block")
        result = predict(raw, bundle=bundle, allow_static=True)
        self.assertEqual(result.status, "ESTIMATED")
        plain = result.plan.materialize()
        explicit = model.replay(result.prepared, plain.base, plain.schedule)
        self.assertFields(result.evaluation, step_ns=explicit.step_ns, steps=explicit.steps)
        for evaluation in (result.evaluation, explicit):
            self.assertEqual(evaluation.records[0].stats["events"], 44)
        lock = result.plan.schedule
        # The v7 writer produced the same launch order. Only the lock migrates:
        # both encodings must regenerate the run with entry-resident weights.
        prepared = result.prepared
        self.assertEqual(prepared.keys, prepared.snapshot._keys("D05.v8"))
        previous = replace(lock, base="57285d8218b9ba47a12738e259a239a2dccaed7deacfe3501ca9ec361f1e2c73")
        self.assertEqual(previous.fingerprint, "d0157002cacc5f1bb102052f8baa077cdc1ed800e5ed7861c59a87466605fd08")
        rebound = predict(raw, bundle=bundle, schedule=previous, allow_static=True)
        self.assertEqual(rebound.plan.schedule, lock)
        self.assertEqual(rebound.evaluation, result.evaluation)
        prior = replace(plain.schedule, base="1d7463a0704e705e49a0aa6de72907f98a77ae3e479abf22269579ea9ccff2f5")
        self.assertEqual(model.replay(prepared, plain.base, prior), explicit)
        session = SearchSession(prepared, budget=raw["budget"])
        old_version = "1e413519c1cdd7fa7dc6613090e1ec01c598dce1947a90e415ecd74c4cb2d3ff"
        with self.assertRaises(InputError) as stale:
            session.restore(replace(session.snapshot(), version=old_version))
        self.assertEqual(stale.exception.failure.reason, "version")
        for queues in ({4: lock.order}, {t + 4: row for t, row in lock.queues.items()}):
            pinned = loads(dumps(replace(lock, queues=queues)))
            fixed = predict(raw, bundle=bundle, schedule=pinned, allow_static=True)
            self.assertEqual(fixed.plan.schedule, pinned)
            for plan in (fixed.plan, fixed.plan.materialize()):
                self.assertEqual(set(plan.threads), set(queues))
                for rank, program in plan.ranks.items():
                    self.assertEqual(program.thread, 4 if len(queues) == 1 else rank + 4)
                self.assertEqual(model.replay(fixed.prepared, plan.base, plan.schedule).step_ns,
                                 fixed.evaluation.step_ns)
        split_rank = {4: lock.order[:4], 5: lock.order[4:]}
        self.assertEqual(model.replay(result.prepared, result.plan.base,
                                      replace(lock, queues=split_rank)).status, "REJECTED")
        # Two submitters on one device contend for its only host slot. Resolving
        # their tie by the rendered operation name would strand the first reader.
        narrow = config("row-block")
        narrow["hardware"]["device"].update(host_queues=2, queue_depth=1, host_issue_ns=7)
        narrow["budget"] = dict(candidates=1)
        split = predict(narrow, bundle=bundle, allow_static=True)
        self.assertEqual(split.status, "ESTIMATED")
        self.assertEqual({t: len(q) for t, q in split.plan.threads.items()}, {0: 12, 1: 11, 2: 11, 3: 10})
        twin = split.plan.materialize()
        detailed = model.replay(split.prepared, twin.base, twin.schedule)
        for evaluation in (split.evaluation, detailed):
            self.assertEqual(evaluation.step_ns, 1658)
            self.assertFields(evaluation.records[0], status="COMPLETE", time_ns=1658)
        self.assertEqual(split.evaluation.steps, detailed.steps)
        ranked = config("row-block")
        ranked["hardware"]["device"].update(host_queues=2, priority=[-2, 0, 1], host_issue_ns=7)
        lock = predict(ranked, bundle=bundle, allow_static=True).plan.schedule
        self.assertEqual(set(lock.priorities.values()), {-2})
        levels = {tag: tag[0] for tag in lock.priorities}
        fixed = predict(ranked, bundle=bundle, schedule=replace(lock, priorities=levels), allow_static=True)
        for plan in (fixed.plan, fixed.plan.materialize()):
            self.assertEqual(plan.schedule.priorities, levels)
            for rank, program in plan.ranks.items():
                self.assertEqual({program.launches[k].priority for k in program.queue}, {rank})
            self.assertEqual(model.replay(fixed.prepared, plan.base, plan.schedule).step_ns, fixed.evaluation.step_ns)
        first, reverse = ({0: [0, 2], 1: [1, 3]}, {0: [2, 0], 1: [3, 1]})
        narrow["training"]["schedule"] = dict(threads=first)
        ordered = predict(narrow, bundle=bundle, allow_static=True)
        narrow["training"]["schedule"] = dict(threads=reverse)
        restored = predict(narrow, bundle=bundle, schedule=ordered.plan.schedule, allow_static=True)
        self.assertEqual(ordered.prepared.fingerprint, restored.prepared.fingerprint)
        self.assertEqual(ordered.evaluation, restored.evaluation)
        del narrow["training"]["schedule"]
        narrow["hardware"]["device"]["host_queues"] = 3
        blocked = predict(narrow, bundle=bundle, allow_static=True)
        self.assertFields(blocked, status="INCOMPLETE", reason="no_feasible_plan")
        self.assertEqual(blocked.causes[0].reason, "deadlock")
        narrow["budget"] = dict(candidates=2, solves=1)
        repaired = predict(narrow, bundle=bundle, allow_static=True)
        self.assertFields(repaired.coverage, evaluated=2, solves=1)
        self.assertEqual(repaired.evaluation.step_ns, 1870)
        lock = loads(dumps(repaired.plan.schedule))
        self.assertEqual(model.replay(repaired.prepared, repaired.plan.base, lock), repaired.evaluation)
        for packed in (dict(microbatches=1, positions_per_dp=4),
                       dict(microbatches=2, positions_per_dp=8),
                       dict(microbatches=1, positions_per_dp=8, microbatch_cp=[1]),
                       dict(microbatches=1, positions_per_dp=8, microbatch_head_rows=[1])):
            options = dict(raw, training=dict(raw["training"], packed=packed))
            failure = predict(options, bundle=bundle, allow_static=True)
            self.assertFields(failure, status="INVALID_INPUT", reason="row_block_packing")
        packed = dict(microbatches=2, positions_per_dp=16, microbatch_positions=[8, 8])
        for update in (dict(packed=packed, effective_tokens_per_step=8), dict(global_batch_size=2)):
            options = dict(raw, training=dict(raw["training"], **update))
            two = predict(options, bundle=bundle, allow_static=True)
            self.assertEqual(two.prepared.graph.metadata["tokens"], 16)
            self.assertEqual(two.prepared.graph.metadata["effective_tokens"], update.get("effective_tokens_per_step", 16))
            self.assertEqual(two.prepared.graph.effective_flops, 2 * result.prepared.graph.effective_flops)
            self.assertEqual(two.evaluation.records[0].stats["events"], 80)
        unsupported = dict(raw, training=dict(raw["training"], forward_prefetch=True))
        self.assertEqual(predict(unsupported, bundle=bundle, allow_static=True).reason, "unsupported_policy")
        raw["hardware"]["device"].update(physical_bytes=64, reserve_bytes=0)
        self.assertEqual(predict(raw, bundle=bundle, allow_static=True).status, "OOM")
        del raw["hardware"]["service"]["sgd"]
        self.assertEqual(predict(raw, bundle=bundle, allow_static=True).reason, "missing_service")
        dtype = torch.bfloat16
        other = model.extract(Rectangular, loss="sum", tensors=(TensorSpec((8, 4), "BF16"),))
        missing = predict(config("row-block"), bundle=other, allow_static=True)
        self.assertFields(missing, status="PENDING", reason="missing_service", actual="BF16")
