"""End-to-end synthetic predictions, packed workloads and resource bounds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction
from multiprocessing import get_context
import json

from costmodel.__main__ import _unique
from costmodel.common.contracts import Failure, StorageId, freeze
from costmodel.evaluation.exposure import overlap, segments
from costmodel.hardware.performance import PerformanceModel, stages, theoretical_environment
from costmodel.hardware.specification import traffic
from costmodel.model.workload import packed_task
from costmodel.planning.executable import StreamBinder
from costmodel.planning.ir import DependencyBuilder
from costmodel.planning.schedule import SchedulePlanner
from costmodel.planning.storage_plan import StorageObject
from costmodel.prediction import CostModel, predict
from costmodel.report import summary
from costmodel.simulation.simulator import Simulator
from tests.test_counted import audit, bundle, workload
from tests import INPUTS, config
from tests.test_offline import SyntheticCase
from tests.test_traffic import ProbeCase, emit, execute, bind_probe, isolated_measurement, machine, PROBE_HW, THEORY


ABSOLUTE_INPUT = INPUTS / "absolute.json"


def estimate(raw, candidates=1, *, schedule=None):
    spec = packed_task(raw)[0]["model"]
    return predict(dict(raw, budget={"candidates": candidates}), bundle=bundle(freeze(spec)),
                   schedule=schedule, allow_static=True)


class PhysicalTests(ProbeCase):
    def setUp(self):
        super().setUp()
        self.train = dict(pp=2, world_size=2)
        self.hw = dict(PROBE_HW)
        self.op = dict(name="projection", dtype="bf16", flops=8_905_500, bytes=4320,
                       shape=(3, 2), inputs=("bf16",), output_encoding="bf16")

    def test_compute_and_memory_roofs(self):
        for dtype, size, ns in (("bf16", 4320, 10), ("fp8", 4320, 5), ("fp8", 86400, 20)):
            spec, = stages(0, [dict(self.op, dtype=dtype, bytes=size)], self.train, self.hw)
            self.assertEqual(THEORY.lookup(spec).body, ns)

    def test_empty_member_is_only_a_dependency(self):
        hardware = dict(self.hw, kernel_launch_ns=550)
        variants = ((0, 0, 0), (8, 12, 0))
        empty = dict(self.op, flops=0, bytes=0)
        padding = dict(empty, member_work=variants, replica_work=variants)
        active = dict(padding, flops=8, bytes=12)
        skip, real, launch = stages(0, (padding, active, empty), self.train, hardware)
        self.assertEqual(skip["key"]["primitive"]["replica_work"], variants)
        self.assertEqual((skip["launch_ns"], skip["discrete"], skip["totals"]), (0, {}, {}))
        self.assertEqual(real["launch_ns"], 550)
        self.assertTrue(real["discrete"])
        self.assertEqual(launch["launch_ns"], 550)

    def test_hierarchical_traffic_and_stride(self):
        for collective, stride, expected in (("all_gather", 1, {"nvlink": 1400, "nic": 100}),
                                             ("all_reduce", 1, {"nvlink": 2800, "nic": 200}),
                                             ("all_to_all", 1, {"nvlink": 700, "nic": 800}),
                                             ("all_to_all", 8, {"nic": 1500})):
            spec = dict(collective=collective, bytes=1600, group_size=16, stride=stride)
            self.assertEqual(traffic(spec, 0, 16*stride, 8), expected, collective)

    def test_cross_rank_contention(self):
        emit(self.builder, "receive", 0, 8, slots={"rx": 1})
        emit(self.builder, "sync", 1, 7, 1, slots={"rx": 1})
        emit(self.builder, "local", 0, 12, 1)
        run = execute(self.builder, slots={"rx": 1})
        self.assertEqual(run.time_ns, 15)
        self.assertEqual([e.time_ns for e in run.select("finish")], [8, 12, 15])

    def test_capacity_keeps_both_readers_before_the_next_allocation(self):
        source = emit(self.builder, "write", 0, 1)
        readers = [emit(self.builder, name, 0, 1, after=(source,)) for name in ("left", "right")]
        competing = emit(self.builder, "allocate", 0, 20, after=(source,))
        first, second = (StorageId(0, "device", i) for i in range(2))
        objects = {first: StorageObject(first, "activation", 8, source, (source, *readers)),
                   second: StorageObject(second, "workspace", 6, competing, (competing,))}
        plan = bind_probe(self.builder, objects=objects)
        hw = machine(1)
        size = next(iter(hw.devices.values()))["memory"]
        for budget, position in ((14, 1), (10, 3)):
            planner = SchedulePlanner(hw, devices=plan.schedule.devices, reserve=size-budget)
            order = planner.initial(plan.base).queues[0]
            self.assertEqual(order.index(competing), position)

    def test_capacity_promotes_both_readers_and_their_ancestors(self):
        source = emit(self.builder, "producer", 0, 100)
        gate = emit(self.builder, "adapter", 0, 1, after=(source,))
        readers = [emit(self.builder, name, 0, 1, after=(gate,)) for name in ("left", "right")]
        other = emit(self.builder, "other", 0, 90)
        sink = emit(self.builder, "sink", 0, 1, after=(other,))
        first, second = (StorageId(0, "device", i) for i in range(2))
        objects = {first: StorageObject(first, "activation", 8, source, (source, *readers)),
                   second: StorageObject(second, "activation", 7, other, (other, sink))}
        plan = bind_probe(self.builder, objects=objects)
        hw = machine(1)
        size = next(iter(hw.devices.values()))["memory"]
        single = {"counts": {0: 1}}
        forced = dict(single, submit=((other, gate),))
        for limit, locks, peak in ((15, {}, 15), (14, {}, 8), (8, single, 8), (8, forced, 15)):
            planner = SchedulePlanner(hw, devices=plan.schedule.devices, policy={"locks": locks},
                                      reserve=size-limit)
            schedule = planner.initial(plan.base)
            order = schedule.queues[0]
            if peak == 8:
                self.assertTrue(all(order.index(r) < order.index(other) for r in readers))
            else:
                self.assertLess(order.index(other), order.index(gate))
            if locks:
                self.assertEqual(len(set(schedule.lanes)), 1)
            bound = StreamBinder().bind(plan.base, schedule)
            run = Simulator(machine=hw, performance=THEORY).run(bound)
            self.assertEqual(run.status, "COMPLETE")
            self.assertEqual(run.peaks[0, "device"]["live"], peak)

    def test_capacity_reordering_respects_lane_and_submission_locks(self):
        source = emit(self.builder, "write", 0, 100)
        gate = emit(self.builder, "gate", 0, 1, after=(source,))
        read = emit(self.builder, "read", 0, 1, after=(gate,))
        other = emit(self.builder, "other", 0, 90)
        sink = emit(self.builder, "sink", 0, 1, after=(other,))
        first, second = (StorageId(0, "device", i) for i in range(2))
        objects = {first: StorageObject(first, "activation", 8, source, (source, read)),
                   second: StorageObject(second, "activation", 7, other, (other, sink))}
        hw = machine(1)
        size = next(iter(hw.devices.values()))["memory"]

        def replay(locks, limit, elapsed, peak):
            plan = bind_probe(self.builder, objects=objects)
            planner = SchedulePlanner(hw, devices=plan.schedule.devices, policy={"locks": locks},
                                      reserve=size-limit)
            schedule = planner.initial(plan.base)
            self.assertNotIsInstance(schedule, Failure)
            bound = StreamBinder().bind(plan.base, schedule)
            self.assertNotIsInstance(bound, Failure)
            run = Simulator(machine=hw, performance=THEORY).run(bound)
            self.assertEqual((run.status, run.time_ns), ("COMPLETE", elapsed))
            self.assertEqual(run.peaks[0, "device"]["live"], peak)
            return schedule

        priority = {"priority": {(0, 1): 0}}
        for limit in (8, 14):
            for locks in (priority, dict(priority, counts={0: 2})):
                schedule = replay(locks, limit, 193, 8)
                self.assertEqual(set(schedule.lanes), {0, 1})
        # Last launch cannot occupy lane 1. Keep the original legal assignment.
        fallback = replay(dict(priority, placement={sink: 0}, order=((source, gate),)), 8, 103, 15)
        self.assertIn(sink, fallback.streams[0, 0])
        self.assertIn(gate, fallback.streams[0, 0])

        template = self.builder.templates[source]
        self.builder.templates[source] = replace(template, attrs=dict(template.attrs, schedule={"submit_ns": 200}))
        for locks in (dict(submit=((sink, source), (gate, source))),
                      dict(submit=((gate, source),), priority={(0, 2): 0}, placement={read: 0})):
            for limit in (8, 14):
                schedule = replay(locks, limit, 302, 8)
                self.assertLess(schedule.queues[0].index(gate), schedule.queues[0].index(source))

    def test_pipeline_writes_receive_buffer_once(self):
        for slots, elapsed in ((0, 204), (1, 214)):
            builder = DependencyBuilder()
            previous = ()
            for src in (0, 1):
                op = dict(name="pipeline", domain="pp", collective="p2p", group_size=2,
                          source=src, destination=1-src, bytes=40960, slots=slots)
                spec, = stages(src, [op], self.train, self.hw)
                for rank in (0, 1):
                    self.assertEqual(spec["totals"][f"g{rank}.hbm"], 40960)
                previous = (emit(builder, "pipe", 0, 0, src, services=(spec,), after=previous),)
            emit(builder, "local", 1, 0, services=stages(0, [self.op], self.train, self.hw))
            self.assertEqual(execute(builder).time_ns, elapsed)

    def test_interleaving_short_tail(self):
        for rank in range(5):
            for wave in range(7):
                for stage in (0, 1):
                    fwd = self.builder._add(rank, "forward", "original", ("forward", wave, (rank, stage)), "control")
                    bwd = self.builder._add(rank, "backward", "original", ("backward", wave, (rank, stage)), "control")
                    self.builder.edges[bwd][fwd] = "data"
        plan = bind_probe(self.builder)
        schedule = SchedulePlanner(devices=plan.schedule.devices).initial(plan.base)
        self.assertEqual(len(schedule.queues), 5)
        for queue in schedule.queues.values():
            self.assertEqual(len(set(queue)), 28)
            for i, key in enumerate(queue):
                self.assertTrue(set(self.builder.edges[key]) <= set(queue[:i]))

    def test_isolated_key_and_stability(self):
        spec, raw = isolated_measurement(self.hw, self.train, self.op, "isolated")
        table = raw["microbenchmarks"]
        point, = table["points"]

        def isolated():
            env = theoretical_environment(raw, self.train)
            return PerformanceModel.build(env["catalogs"]["performance"]).lookup(spec)

        self.assertEqual(isolated().body, 100)
        self.hw.update(reserve_gib=0)
        self.train.update(effective_tokens_per_step=1024)
        second, = stages(0, [self.op], self.train, self.hw)
        self.assertEqual(second["key"], spec["key"])
        for invalid in (dict(warmup=4), dict(groups_ns=[[100]*30]*2),
                        dict(groups_ns=[[100]*30, [100]*30, [106]*30]), dict(stage_ms=1)):
            table["points"] = [dict(point, **invalid)]
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                isolated()
        table.update(source="training", points=[point])
        self.assertRaises(ValueError, isolated)


class PredictionTests(SyntheticCase):
    def setUp(self):
        self.raw = config()
        self.train = self.raw["training"]

    def test_cli(self):
        report = self.cli("--input", ABSOLUTE_INPUT)
        self.assertFields(report, status="ESTIMATED", mode="theory")
        self.assertEqual(set(report["Q"].values()), {"NOT_RUN"})
        self.assertFalse(report["formal"])
        self.assertLess(Fraction(report["lower_bound_ms"]), Fraction(report["step_ms"]))
        self.assertLess(Fraction(report["tokens_per_second_per_gpu"]),
                        Fraction(report["upper_tokens_per_second_per_gpu"]))
        self.assertEqual(report["critical_path"][-1]["end_ms"], report["step_ms"])

    def test_strict_input(self):
        for section, key, value in (
                ("training", "step_ms", 1), ("model", "stage_times", []),
                ("hardware", "trace", {}), ("training", "global_batch_size", 15),
                ("training", "tp", True), ("training", "ep", 7),
                ("hardware", "reserve_gib", -1), ("hardware", "memory_efficiency", 1.1),
                ("hardware", "nic_gbps", float("nan")), ("training", "forward_prefetch", 1)):
            cfg = {**self.raw, section: {**self.raw[section], key: value}}
            with self.subTest(key=key):
                self.assertEqual(predict(cfg, allow_static=True).status, "INVALID_INPUT")
        self.assertIsInstance(predict(dict(self.raw, duration_ns=1), allow_static=True), Failure)
        self.assertRaises(ValueError, json.loads, '{"pp": 1, "pp": 2}', object_pairs_hook=_unique)

    def test_bound_defaults_preserve_source_version(self):
        spec = freeze(dict(kind="flash", source_version="synthetic-v1"))
        package = bundle(spec)
        task, _ = packed_task(self.raw, package.graph.metadata["structure"], spec)
        self.assertEqual(task["model"], spec)
        env = theoretical_environment(self.raw, task["placement"])
        for field, value in (("pp", 0), ("world_size", 0), ("tp", 8), ("dp", 1)):
            bad = dict(task, model=package, placement={**task["placement"], field: value})
            self.assertEqual(CostModel().prepare(bad, **env).status, "INVALID_INPUT")
        self.raw["model"]["index_projection"] = "latent"
        conflict = predict(self.raw, bundle=package, allow_static=True)
        self.assertEqual((conflict.status, conflict.reason), ("INVALID_INPUT", "conflict"))

    def test_resource_and_token_sensitivity(self):
        self.train["effective_tokens_per_step"] = 1024.5
        result = estimate(self.raw)
        metrics = result.evaluation.metrics
        self.assertEqual(len(result.plan.ranks), self.train["pp"])
        self.assertEqual(result.evaluation.reference.devices, self.train["world_size"])
        self.assertEqual(metrics.tgs, Fraction(2049 * 10**9, 512 * metrics.step_ns))
        model = result.prepared.performance
        for key, value in (("compute_efficiency", .45), ("memory_efficiency", .45),
                           ("network_efficiency", .45), ("node_nic_gbps", 800)):
            cfg = dict(self.raw["hardware"], **{key: value})
            is_network = key in ("network_efficiency", "node_nic_gbps")
            if is_network:
                op = dict(name="send", domain="ep", collective="all_to_all", bytes=65536, stride=1, group_size=16)
            else:
                op = dict(name="projection", dtype="bf16", bytes=43200, flops=8905500)
            a, = stages(0, [op], self.train, self.raw["hardware"])
            b, = stages(0, [op], self.train, cfg)
            self.assertGreater(model.lookup(b).body, model.lookup(a).body)
            if key.endswith("_efficiency"):
                self.assertEqual(model.lookup(b).lower, model.lookup(a).lower)

    def test_capacity_and_prefetch(self):
        for length, expected in ((1024, (55748377064, 121584698848)), (262144, (120461119976, 120461119976))):
            self.train.update(sequence_length=length, forward_prefetch=False, backward_prefetch=False)
            self.raw["hardware"].pop("reserve_gib", None)
            base = estimate(self.raw, candidates=2)
            self.train.update(forward_prefetch=True, backward_prefetch=True)
            faster = estimate(self.raw, candidates=2)
            self.assertLess(faster.evaluation.step_ns, base.evaluation.step_ns)
            self.assertEqual(tuple(r.evaluation.capacity[0, "device"].peak for r in (base, faster)), expected)
            if length == 1024:
                snapshot = faster.evaluation.capacity[0, "device"].snapshot
                self.assertEqual(snapshot.time_ns, 1285656277)
                active = {block.storage[1]: block for block in snapshot.blocks.values()}
                self.assertEqual(len(active), 172)
                self.assertTrue(active.keys() >= set(faster.plan.storage.initial))
                totals = Counter()
                for block in active.values():
                    totals[block.kind] += block.size
                self.assertEqual(totals, dict(parameter=5847240592, gradient=8620309232,
                                              optimizer=35067714912, prefetch=72048778752, activation=655360))
            objects = base.plan.base.storage.objects.values()
            ce, = (s for s in objects if s.category == "ce")
            self.assertEqual(ce.size, length // 16 * 129280 * 4)
            self.assertEqual([k.operation for k in ce.release], ["loss.grad", "head.output.dy.Cast", "head.output.dy.Cast"])
            self.assertEqual(len(set(ce.release)), 3)
            replay = [s for s in objects if s.category == "replay" and s.acquire.layer == 14]
            self.assertTrue(all(s.acquire.purpose == "replay" for s in replay))
            self.assertTrue(any(len(s.release) > 2 for s in replay))
            banks = [s for s in objects if s.category == "gathered"]
            self.assertEqual(len(banks), 16)
            keys, = (s for s in banks if s.acquire.layer == 20 and s.acquire.operation == "index.keys")
            self.assertEqual((keys.size, keys.release[-1].operation), (length * 4096 * 2, "index.scan"))
            parts = [s for s in objects if s.category == "adjoint" and s.acquire.operation == "compressed.dkv"]
            self.assertEqual({s.acquire.layer for s in parts}, {2, 8, 14, 20})
            for part in parts:
                full, = (s for s in objects if part.acquire in s.release and s.category == "workspace")
                self.assertEqual(full.acquire.operation, "attention.GradSum")
                self.assertEqual(full.size, part.size * self.train["cp"])
                self.assertEqual(part.release[-1].operation, "attention.Segment")
            buckets = [s for s in objects if s.category == "gradient_bucket" and s.acquire.layer == 14]
            self.assertEqual(sum(s.size for s in buckets), 4070970368)
            self.assertTrue(all(s.release[-1].operation.endswith(".gradients") for s in buckets))
            self.raw["hardware"]["reserve_gib"] = 100
            blocked = estimate(self.raw, candidates=2)
            self.assertFields(summary(blocked), status="OOM", step_ms=None, effective_tokens_per_second_per_gpu=None,
                              hypothetical_step_ms=Fraction(blocked.evaluation.records[0].time_ns, 10**6))
            # A tighter budget can change the search order. Replay the same
            # physical queues to isolate the capacity decision from scheduling.
            plan = blocked.plan.base
            lock = replace(faster.plan.schedule, base=plan.fingerprint)
            replayed = estimate(self.raw, schedule=lock)
            self.assertFields(summary(replayed), status="OOM", step_ms=None, effective_tokens_per_second_per_gpu=None,
                              hypothetical_step_ms=faster.evaluation.step_ns / 10**6)
            self.assertEqual(replayed.evaluation.capacity[0, "device"].reason, "raw_excess")
            self.assertEqual(replayed.evaluation.capacity[0, "device"].peak, expected[1])

    def test_matrix_workspace_drains_before_publication(self):
        self.train["sequence_length"] = 1024
        self.raw["model"]["optimizer"] = "muon"
        result = estimate(self.raw)
        self.assertEqual(result.status, "ESTIMATED")
        objects = result.plan.base.storage.objects.values()
        matrix = [s for s in objects if s.category == "optimizer_workspace"]
        self.assertEqual(len(matrix), 526)
        self.assertEqual(max(s.size for s in matrix), 272629760)
        self.assertTrue(all(s.acquire.operation.endswith(".momentum") and
                            s.release[-1].operation.endswith(".muon.left") for s in matrix))

    def test_cached_expert_packet_excluded_from_backward_prefetch(self):
        self.train.update(sequence_length=1024, backward_prefetch=True)
        self.raw["model"].update(expert_weight_comm="fp4", expert_packet_cache_bytes=30*2**30)
        self.raw["hardware"]["memory_gb"] = 79
        result = estimate(self.raw, candidates=2)
        self.assertEqual(result.status, "ESTIMATED")
        meta = result.prepared.graph.metadata
        storage = result.plan.base.storage.objects.values()
        backward = [s for s in storage if s.category == "prefetch" and s.acquire.stage == "backward"]
        self.assertTrue(backward)
        unpack = [s for s in storage if s.acquire.operation == "expert.weights.receive.Unpack"
                  and s.category == "workspace"]
        self.assertEqual(len(unpack), 80)
        self.assertTrue(all(s.release[-1].operation == "expert.weights.receive.Dequantize" for s in unpack))
        for obj in backward:
            dense = audit(meta, obj.acquire.layer, "dense.weights", "backward")
            self.assertEqual(obj.size, dense["wire"]["bytes"])

    def test_spilled_experts_use_one_restore_after_a_changed_packet(self):
        training = dict(framework="titan", world_size=16, sequence_length=1024, global_batch_size=4,
                        cp=4, ep=4, expand_replicas=True, forward_prefetch=True, backward_prefetch=True,
                        overlap_grad_reduce=True)
        model = dict(halo_all_gather=True, recompute="full", expert_packet_layout="packed",
                     expert_weight_comm="fp4", expert_packet_host_bytes=10*2**30,
                     expert_packet_changes=dict(max_changed=[1]*40), expert_prefetch_slots=2,
                     expert_gate_up=True)
        hw = dict(gpu="H200", gpus_per_node=4, memory_gb=1024, submission_connections=4,
                  streams=dict(generic=2, packet=1, prefetch=1, offload=1, gradient=1))
        raw = dict(hardware=hw, training=training, model=model, budget=dict(candidates=1))
        result = predict(raw, allow_static=True)
        self.assertEqual(result.status, "ESTIMATED")
        keys = result.plan.template.base.columns.keys
        operations = ("history", "delta", "save", "restore")
        layers = {}
        for i, key in enumerate(keys):
            if key.operation.startswith("expert.weights."):
                name = key.operation.split(".")[-1]
                if name in operations:
                    entries = layers.setdefault((key.rank, key.layer), {})
                    self.assertNotIn(name, entries)
                    entries[name] = i
        self.assertTrue(layers)
        times = memoryview(result.evaluation.records[0].columns["times"]).cast("Q")
        for entries in layers.values():
            self.assertEqual(set(entries), set(operations))
            for start in range(0, len(times), len(keys)*4):
                for a, b in zip(operations, operations[1:]):
                    self.assertLessEqual(times[start+4*entries[a]+3], times[start+4*entries[b]+2])

    def test_balanced_packs_conserve_actual_positions(self):
        self.raw["hardware"]["gpu"] = "B300"
        self.raw["model"].update(precision="fp8", engram_offload="full")
        self.train.update(framework="megatron", world_size=160, cp=8, pp=10, vpp=2,
                          global_batch_size=40, effective_tokens_per_step=10_000_000,
                          packed=dict(microbatches=30, positions_per_dp=5_154_752))
        task, training = packed_task(self.raw)
        sizes = task["load"].sparse["packing"]
        self.assertEqual(training["wave_count"], 30)
        self.assertFields(sizes, nominal_positions=40*262144, physical_positions=10_309_504,
                          microbatch_positions=(171832,)*4 + (171824,)*26)
        meta = workload(self.train, **self.raw["model"])
        self.assertEqual(len(meta["variants"]), 1)
        rows = [audit(m, 40, "head.output")["inputs"]["x"]["shape"][0]
                for m in (meta, meta["variants"][0].metadata)]
        self.assertEqual(sum(rows[i] for i in meta["waves"]) * 8, 5_154_752)
        self.assertFields(meta, effective_tokens=10_000_000, global_tokens=10_309_504)

    def test_explicit_pack_order_and_single_update(self):
        self.raw["model"].update(expert_grad_accum=True)
        self.train["sequence_length"] = 1024
        opts = self.raw["model"]
        short = workload(dict(self.train, sequence_length=512), **opts)
        long = workload(self.train, **opts)
        self.train["packed"] = dict(microbatches=1, positions_per_dp=1024)
        full = workload(self.train, **opts)
        for key in ("effective_flops", "storage", "precision", "transfers"):
            self.assertEqual(long[key], full[key])
        self.train["global_batch_size"] = 17
        self.train["packed"] = dict(microbatches=3, positions_per_dp=2048,
                                    microbatch_positions=[512, 1024, 512])
        result = estimate(self.raw)
        graph = result.prepared.graph
        self.assertEqual(graph.effective_flops, long["effective_flops"] + 2*short["effective_flops"])
        self.assertEqual(graph.metadata["waves"], (0, 1, 0))
        self.assertEqual(sum(n.op == "Publish" for n in graph.calls), 1)
        calls = [t for t in result.plan.base.instructions.values() if t.stages]
        self.assertEqual(next(t.wave for t in calls if t.phase == "forward"), 0)
        self.assertEqual([t.wave for t in calls if t.id.layer == 0
                          and t.id.operation == "expert.gate.add_previous"], [1, 2])
        ref = workload(dict(self.train, global_batch_size=48, packed=dict(microbatches=3, positions_per_dp=3072)), **opts)
        self.assertEqual(audit(graph.metadata, 1, "engram.adamw", "optimizer"),
                         audit(ref, 1, "engram.adamw", "optimizer"))

    def test_invalid_packing(self):
        self.train["sequence_length"] = 128
        for packed in ({}, dict(microbatches=0, positions_per_dp=128),
                       dict(microbatches=2, positions_per_dp=129),
                       dict(microbatches=2, positions_per_dp=272),
                       dict(microbatches=2, positions_per_dp=144, microbatch_positions=[16, 112]),
                       dict(microbatches=2, positions_per_dp=144, microbatch_positions=[17, 127]),
                       dict(microbatches=2, positions_per_dp=144, microbatch_positions=[144]),
                       dict(microbatches=2, positions_per_dp=144, step_ms=1)):
            self.train["packed"] = packed
            with self.subTest(packed=packed):
                self.assertEqual(predict(self.raw, allow_static=True).status, "INVALID_INPUT")
        self.train.update(packed=dict(microbatches=2, positions_per_dp=64), effective_tokens_per_step=1025)
        self.assertRaisesRegex(ValueError, "effective_tokens_per_step", packed_task, self.raw)

    def test_wave_cp_and_head_rows_conserve_tokens(self):
        self.train.update(world_size=16, cp=8, sequence_length=256, global_batch_size=8)
        packed = self.train["packed"] = dict(microbatches=2, positions_per_dp=512,
                                             microbatch_cp=[8, 4], microbatch_head_rows=[0, 20])
        meta = workload(self.train)
        self.assertEqual(meta["global_tokens"], 1024)
        flops = 0
        for shape, cp, kept in ((meta, 8, 0), (meta["variants"][0].metadata, 4, 20)):
            self.assertEqual(audit(shape, 40, "head.output")["inputs"]["x"]["shape"][0], kept)
            self.assertEqual(audit(shape, 0, "attention.q1")["inputs"]["x"]["shape"][0], 32)
            self.assertEqual(audit(shape, 2, "compressed.kv")["wire"]["elements"], 16*cp*512)
            single = dict(self.train, sequence_length=32*cp, cp=cp, global_batch_size=16//cp)
            del single["packed"]
            flops += workload(single, head_rows=kept)["effective_flops"]
        self.assertEqual(meta["effective_flops"], flops)
        for head in (1, [1, 2]):
            self.assertRaises(ValueError, packed_task, dict(self.raw, model=dict(head_rows=head)))
        for field, values in (("microbatch_cp", [0, 4]), ("microbatch_cp", [8, 16]),
                              ("microbatch_cp", [3, 4]), ("microbatch_head_rows", [5]),
                              ("microbatch_head_rows", [0, 33]), ("microbatch_head_rows", [True, 8])):
            self.train["packed"] = dict(packed, **{field: values})
            with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                packed_task(self.raw)

    def test_sparse_update_uses_largest_lookup_count_across_cp_groups(self):
        packed = dict(microbatches=2, positions_per_dp=104, microbatch_positions=[56, 48],
                      microbatch_cp=[1, 8])
        train = dict(world_size=8, ep=2, cp=8, sequence_length=64, global_batch_size=2, packed=packed)
        meta = workload(train, document_lengths=[8]*8)
        for shape, refs in ((meta, 0), (meta["variants"][0].metadata, 96)):
            self.assertEqual(audit(shape, 1, "engram.lookup")["inputs"]["table"]["shape"], (refs, 256))
        self.assertEqual(audit(meta, 1, "engram.adamw", "optimizer")["output_shape"], (192, 256))

    def test_interleaved_update_and_short_tail(self):
        self.raw["hardware"]["gpu"] = "B300"
        self.train.update(framework="megatron", world_size=160, cp=8, pp=10, vpp=2,
                          global_batch_size=24, sequence_length=8192,
                          overlap_grad_reduce=True, overlap_param_gather=True)
        self.raw["model"].update(precision="fp8", optimizer_shard=True, fsdp=1)
        # These are independent predictions with two candidate schedules each.
        # Keep the enclosing invocation and its deadline around both processes.
        with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
            results = pool.map(_interleaved_run, (self.raw, self.raw), (False, True))
            serial, concurrent = results
        boundary = {k for k, slots in serial["sends"].items() if slots}
        # 20 virtual stages: fill sends span 19..1 downstream stages and drain sends 18..0.
        self.assertEqual(len(serial["sends"]), 2*19*12)
        self.assertEqual(len(boundary), sum(min(12, n) + min(12, n-1) for n in range(1, 20)))
        self.assertEqual(concurrent["sends"], dict.fromkeys(serial["sends"], 0))
        for enabled, result in enumerate((serial, concurrent)):
            self.assertFields(result["coverage"], evaluated=2)
            self.assertEqual(len(result["waves"]), 10)
            self.assertEqual(result["count"], 12)
            for waves in result["waves"]:
                self.assertEqual(waves, set(range(12)))
            covered = 0
            for spans in result["active"].values():
                rows = (s for s in spans if s.event.instruction in boundary or "compute" in s.tags)
                covered += overlap(rows, 0, result["duration"]).overlap_ns
            self.assertEqual(covered > 0, bool(enabled))
        self.assertEqual(serial["work"], concurrent["work"])
        self.assertLess(concurrent["step"], serial["step"])


def _interleaved_run(raw, enabled):
    raw["training"]["overlap_p2p_comm_warmup_flush"] = enabled
    result = estimate(raw, candidates=2)
    plan = result.plan.base
    # Filter by identity before expanding the stage and cost dictionaries.
    sends = {}
    waves = {rank: set() for rank in plan.ranks}
    for key in plan.instructions:
        if key.purpose != "send":
            continue
        item = plan.instructions[key]
        waves[key.rank].add(item.wave)
        for stage in item.stages:
            if stage["key"]["kernel"] == "pipeline":
                sends[key] = stage["discrete"]["slots"]
    run = result.evaluation.records[0]
    active = {rank: [] for rank in plan.ranks}
    for span in segments(result.plan, run):
        key = span.event.instruction
        if key in sends or "compute" in span.tags:
            active[key.rank].append(span)
    return dict(step=result.evaluation.step_ns, work=plan.work, coverage=result.coverage, sends=sends,
                waves=list(waves.values()), count=plan.training["wave_count"], active=active, duration=run.time_ns)
