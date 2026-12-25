"""End-to-end synthetic predictions, packed workloads and resource bounds."""
from copy import deepcopy
from fractions import Fraction
import json
import unittest

from costmodel.__main__ import _unique
from costmodel.common.contracts import Failure, freeze
from costmodel.hardware.performance import PerformanceModel, stages, theoretical_environment
from costmodel.hardware.specification import traffic
from costmodel.model.workload import packed_task
from costmodel.planning.ir import DependencyBuilder
from costmodel.planning.pipeline import chunk_order
from costmodel.prediction import CostModel, predict
from costmodel.report import summary
from tests.test_counted import audit, bundle, workload
from tests.test_offline import ROOT, SyntheticCase
from tests.test_traffic import emit, execute


EXAMPLE = ROOT / "examples/absolute.json"


def config(name="absolute"):
    return json.loads(EXAMPLE.with_name(f"{name}.json").read_text())


def estimate(raw):
    spec = packed_task(raw)[0]["model"]
    return predict(raw, bundle=bundle(freeze(spec)), allow_static=True)


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.train = dict(pp=2, world_size=2)
        self.hw = dict(gpu="H200")
        self.op = dict(name="projection", dtype="bf16", flops=8_905_500, bytes=4320,
                       shape=(3, 2), inputs=("bf16",), output_encoding="bf16")
        self.model = PerformanceModel.build(dict(version="v1", mode="theory"))

    def test_compute_and_memory_roofs(self):
        for dtype, size, ns in (("bf16", 4320, 10), ("fp8", 4320, 5), ("fp8", 86400, 20)):
            spec, = stages(0, [dict(self.op, dtype=dtype, bytes=size)], self.train, self.hw)
            self.assertEqual(self.model.lookup(spec).body, ns)

    def test_hierarchical_traffic_and_stride(self):
        for collective, stride, expected in (("all_gather", 1, {"nvlink": 1400, "nic": 100}),
                                             ("all_reduce", 1, {"nvlink": 2800, "nic": 200}),
                                             ("all_to_all", 1, {"nvlink": 700, "nic": 800}),
                                             ("all_to_all", 8, {"nic": 1500})):
            spec = dict(collective=collective, bytes=1600, group_size=16, stride=stride)
            self.assertEqual(traffic(spec, 0, 16*stride, 8), expected, collective)

    def test_cross_rank_contention(self):
        builder = DependencyBuilder()
        emit(builder, "receive", 0, 8, slots={"rx": 1})
        emit(builder, "sync", 1, 7, 1, slots={"rx": 1})
        emit(builder, "local", 0, 12, 1)
        run = execute(builder, slots={"rx": 1})
        self.assertEqual(run.time_ns, 15)
        self.assertEqual([e.time_ns for e in run.select("finish")], [8, 12, 15])

    def test_pipeline_writes_receive_buffer_once(self):
        builder = DependencyBuilder()
        previous = ()
        for src in (0, 1):
            op = dict(name="pipeline", domain="pp", collective="p2p", group_size=2,
                      source=src, destination=1-src, bytes=40960)
            spec, = stages(src, [op], self.train, self.hw)
            for rank in (0, 1):
                self.assertEqual(spec["totals"][f"g{rank}.hbm"], 40960)
            previous = (emit(builder, "pipe", 0, 0, src, services=(spec,), after=previous),)
        self.assertEqual(execute(builder).time_ns, 204)

    def test_interleaving_short_tail(self):
        for rank in range(5):
            order = chunk_order(5, 2, 7, rank)
            self.assertEqual(len(order), 28)
            self.assertEqual(len(set(order)), len(order))
            for direction, wave, logical in order:
                if direction == "F":
                    self.assertLess(order.index(("F", wave, logical)), order.index(("B", wave, logical)))

    def test_isolated_key_and_stability(self):
        self.hw.update(device_id="unit", condition_id="isolated", software_id="unit")
        spec, = stages(0, [self.op], self.train, self.hw)
        point = dict(key=self.model.lookup(spec).basis.id, groups_ns=[[100]*30]*3, warmup=5,
                     resolution_ns=1, timestamps=True, counters=True)
        table = dict(source="isolated_microbenchmark", points=[point])
        raw = dict(hardware=self.hw, microbenchmarks=table)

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
        with self.assertRaises(ValueError):
            isolated()


class PredictionTests(SyntheticCase):
    def setUp(self):
        self.raw = config()
        self.train = self.raw["training"]

    def test_cli(self):
        report = self.cli("--input", EXAMPLE)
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
            cfg = deepcopy(self.raw)
            cfg[section][key] = value
            with self.subTest(key=key):
                self.assertEqual(predict(cfg, allow_static=True).status, "INVALID_INPUT")
        self.assertIsInstance(predict(dict(self.raw, duration_ns=1), allow_static=True), Failure)
        with self.assertRaises(ValueError):
            json.loads('{"pp": 1, "pp": 2}', object_pairs_hook=_unique)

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
        base = estimate(self.raw)
        self.train.update(forward_prefetch=True, backward_prefetch=True)
        faster = estimate(self.raw)
        self.assertLess(faster.evaluation.step_ns, base.evaluation.step_ns)
        key = 0, "device"
        self.assertGreater(faster.evaluation.capacity[key].peak, base.evaluation.capacity[key].peak)
        self.raw["hardware"]["reserve_gib"] = 100
        blocked = summary(estimate(self.raw))
        self.assertEqual(blocked["status"], "OOM")
        self.assertIsNone(blocked["step_ms"])
        self.assertIsNone(blocked["effective_tokens_per_second_per_gpu"])
        self.assertEqual(blocked["hypothetical_step_ms"], faster.evaluation.step_ns / 10**6)

    def test_cached_expert_packet_excluded_from_backward_prefetch(self):
        self.train.update(sequence_length=1024, backward_prefetch=True)
        self.raw["model"].update(expert_weight_comm="fp4", expert_packet_cache_bytes=30*2**30)
        self.raw["hardware"]["memory_gb"] = 79
        result = estimate(self.raw)
        self.assertEqual(result.status, "ESTIMATED")
        meta = result.prepared.graph.metadata
        storage = result.plan.base.storage.objects.values()
        backward = [s for s in storage if s.category == "prefetch" and s.acquire.stage == "backward"]
        self.assertTrue(backward)
        for obj in backward:
            dense = audit(meta, obj.acquire.layer, "dense.weights", "backward")
            self.assertEqual(obj.size, dense["wire"]["bytes"])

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
        calls = [t for t in result.plan.base.instructions.values() if t.id.operation == "Region"]
        self.assertEqual(next(t.wave for t in calls if t.phase == "forward"), 0)
        self.assertEqual([t.wave for t in calls if t.id.layer == 0 and any(
            s["key"]["kernel"] == "expert.gate.add_previous" for s in t.stages)], [1, 2])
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
        with self.assertRaisesRegex(ValueError, "effective_tokens_per_step"):
            packed_task(self.raw)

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
            with self.assertRaises(ValueError):
                packed_task(dict(self.raw, model=dict(head_rows=head)))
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
        result = estimate(self.raw)
        plan = result.plan.base
        self.assertEqual(len(plan.ranks), 10)
        self.assertEqual(plan.training["wave_count"], 12)
        for rank in plan.ranks.values():
            sends = [t for t in rank.instructions if t.id.purpose == "send"]
            self.assertEqual({t.wave for t in sends}, set(range(12)))
        self.train["overlap_p2p_comm_warmup_flush"] = False
        serial = estimate(self.raw)
        self.assertEqual(plan.work, serial.plan.base.work)
        self.assertGreater(serial.evaluation.records[0].time_ns, result.evaluation.records[0].time_ns)
