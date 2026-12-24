"""Synthetic resource checks. No training observations are used."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from costmodel.absolute import predict, _unique
from costmodel.hardware.roofline import Services, hardware, traffic
from costmodel.simulation.absolute_pipeline import PipelineGraph, Service, Stage, chunk_order, replay


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/absolute.json"


class PhysicalServices(unittest.TestCase):
    def test_compute_and_memory_roofs(self):
        s = Services(dict(hardware=hardware({"gpu": "H200"}),
                          training=dict(world_size=8, pp=1, cp=1, framework="titan"),
                          model=dict(precision="bf16")))
        op = dict(name="linear", dtype="bf16", flops=8_905_500, bytes=4320)
        self.assertEqual(s.price("forward", op, 0, False)[0], 10)
        op.update(dtype="fp8")
        self.assertEqual(s.price("forward", op, 0, False)[0], 5)
        op.update(bytes=86_400)
        self.assertEqual(s.price("forward", op, 0, False)[0], 20)

    def test_hierarchical_traffic_and_stride(self):
        spec = dict(collective="all_gather", bytes=1600, group_size=16, stride=1)
        self.assertEqual(traffic(spec, 0, 16, 8), {"nvlink": 1400, "nic": 100})
        spec.update(collective="all_reduce")
        self.assertEqual(traffic(spec, 0, 16, 8), {"nvlink": 2800, "nic": 200})
        spec.update(collective="all_to_all")
        self.assertEqual(traffic(spec, 0, 16, 8), {"nvlink": 700, "nic": 800})
        spec.update(stride=8)
        self.assertEqual(traffic(spec, 0, 128, 8), {"nic": 1500})

    def test_cross_rank_contention(self):
        dag = PipelineGraph()
        port = ("nic", 1, "rx")
        dag.add("receive", 0, 0, service=Service("send", 8, (port,)))
        dag.add("sync", 1, 1, service=Service("collective", 7, (port,)))
        dag.add("local", 1, 0, service=Service("compute", 12))
        ns, path, _ = dag.replay()
        self.assertEqual(ns, 15)
        self.assertEqual([point["id"] for point in path], ["receive", "sync"])

    def test_pipeline_writes_receive_buffer_once(self):
        train = dict(world_size=2, pp=2, vpp=1, cp=1, waves=1, framework="titan",
                     forward_prefetch=False, backward_prefetch=False,
                     overlap_p2p_comm=False, overlap_param_gather=False)
        services = Services(dict(training=train, hardware=hardware({"gpu": "H200"}),
                                 model=dict(precision="bf16")))
        phases = ("setup", "forward", "recompute", "backward", "sync", "optimizer")
        empty = {phase: dict(ops=[], comm=[]) for phase in phases}
        blocks = [dict(empty, layer=i, pp_rank=i, vpp_rank=0, activation_bytes=0,
                       workspace_bytes=0) for i in range(2)]
        variants = [([0], dict(blocks=blocks, pipeline_shape=[1, 4, 5120]))]
        stages = [Stage(i, train, services, variants) for i in range(2)]
        for stage in stages:
            self.assertEqual(stage.work, dict(nvlink=40960, hbm=81920))
        self.assertEqual(replay(stages, train)[0], 204)

    def test_interleaving_short_tail(self):
        for rank in range(5):
            order = chunk_order(5, 2, 7, rank)
            self.assertEqual(len(order), 28)
            self.assertEqual(len(set(order)), len(order))
            for direction, wave, logical in order:
                if direction == "F":
                    self.assertLess(order.index(("F", wave, logical)),
                                    order.index(("B", wave, logical)))


class AbsolutePrediction(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def test_cli(self):
        result = subprocess.run([sys.executable, "-B", "-m", "costmodel.absolute", str(EXAMPLE)],
                                cwd=ROOT, text=True, capture_output=True, check=True)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "ESTIMATED")
        self.assertEqual(report["mode"], "theoretical")
        self.assertEqual(report["Q1_Q5"], "NOT_RUN")
        self.assertFalse(report["formal"])
        self.assertLess(report["lower_bound_ms"], report["step_ms"])
        self.assertLess(report["tokens_per_second_per_gpu"], report["upper_tokens_per_second_per_gpu"])
        self.assertEqual(report["critical_path"][-1]["end_ms"], report["step_ms"])

    def test_strict_input(self):
        for section, key, value in (
                ("training", "step_ms", 1), ("model", "stage_times", []),
                ("hardware", "trace", {}), ("training", "global_batch_size", 15),
                ("training", "tp", True), ("training", "ep", 7),
                ("hardware", "reserve_gib", -1), ("hardware", "memory_efficiency", 1.1),
                ("hardware", "nic_gbps", float("nan")), ("training", "forward_prefetch", 1)):
            cfg = deepcopy(self.config)
            cfg[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                predict(cfg)
        with self.assertRaises(ValueError):
            predict(dict(self.config, duration_ns=1))
        with self.assertRaises(ValueError):
            json.loads('{"pp": 1, "pp": 2}', object_pairs_hook=_unique)

    def test_resource_and_token_sensitivity(self):
        base = predict(self.config)
        for key, value in (("compute_efficiency", .45), ("memory_efficiency", .45),
                           ("network_efficiency", .45), ("node_nic_gbps", 800)):
            cfg = deepcopy(self.config)
            cfg["hardware"][key] = value
            lower = predict(cfg)
            self.assertGreater(lower["step_ms"], base["step_ms"])
            if key.endswith("_efficiency"):
                self.assertEqual(lower["lower_bound_ms"], base["lower_bound_ms"])
        self.config["training"]["effective_tokens_per_step"] = 1024.5
        result = predict(self.config)
        self.assertEqual(base["step_ms"], result["step_ms"])
        self.assertAlmostEqual(result["effective_tokens_per_second_per_gpu"],
                               1024.5 * 1000 / base["step_ms"] / 256)

    def test_capacity_and_prefetch(self):
        base = predict(self.config)
        self.config["training"].update(forward_prefetch=True, backward_prefetch=True)
        prefetched = predict(self.config)
        self.assertLess(prefetched["step_ms"], base["step_ms"])
        self.assertGreater(prefetched["peak_memory_bytes"], base["peak_memory_bytes"])
        self.config["hardware"]["reserve_gib"] = 100
        oom = predict(self.config)
        self.assertEqual(oom["status"], "OOM")
        self.assertIsNone(oom["step_ms"])
        self.assertIsNone(oom["effective_tokens_per_second_per_gpu"])
        self.assertEqual(oom["hypothetical_step_ms"], prefetched["step_ms"])

    def test_cached_expert_packet_excluded_from_backward_prefetch(self):
        self.config["training"].update(sequence_length=1024, backward_prefetch=True)
        self.config["model"].update(expert_weight_comm="fp4", expert_packet_cache_bytes=30*2**30)
        self.config["hardware"]["memory_gb"] = 79
        report = predict(self.config, audit=True)
        self.assertEqual(report["status"], "ESTIMATED")
        stage = report["stages"][0]
        self.assertEqual(stage["peak_event"]["phase"], "backward")
        layer = stage["peak_event"]["layer"] - 1
        weights = next(row for row in report["precision_audit"] if row["layer"] == layer
                       and row["phase"] == "backward" and row["name"] == "dense.weights")
        self.assertEqual(stage["memory"]["prefetch_bytes"], weights["wire"]["bytes"])

    def test_balanced_packs_conserve_actual_positions(self):
        self.config["hardware"]["gpu"] = "B300"
        self.config["model"].update(precision="fp8", engram_offload="full")
        train = self.config["training"]
        train.update(framework="megatron", world_size=160, cp=8, pp=10, vpp=2,
                     global_batch_size=40, effective_tokens_per_step=10_000_000,
                     packed=dict(microbatches=30, positions_per_dp=5_154_752))
        result = predict(self.config, audit=True)
        self.assertEqual(result["config"]["training"]["waves"], 30)
        self.assertEqual(result["config"]["training"]["global_batch_size"], 40)
        self.assertEqual(result["packing"]["nominal_positions"], 40 * 262144)
        self.assertEqual(result["packing"]["physical_positions"], 10_309_504)
        sizes = result["packing"]["microbatch_positions"]
        self.assertEqual(sizes, [171832] * 4 + [171824] * 26)
        head = [r for r in result["precision_audit"]
                if r["name"] == "head.output" and r["phase"] == "forward"]
        self.assertEqual(len(head), 2)
        local = sum(len(r["microbatch_indices"]) * r["inputs"]["x"]["shape"][0] for r in head)
        self.assertEqual(local * 8, 5_154_752)
        scale = result["step_ms"] * 160 / 1000
        self.assertAlmostEqual(result["tokens_per_second_per_gpu"] * scale, 10_309_504)
        self.assertAlmostEqual(result["effective_tokens_per_second_per_gpu"] * scale, 10_000_000)

    def test_explicit_pack_order_and_single_update(self):
        train = self.config["training"]
        self.config["model"].update(expert_grad_accum=True)
        train["sequence_length"] = 512
        short = predict(self.config)
        train["sequence_length"] = 1024
        long = predict(self.config)
        train["packed"] = dict(microbatches=1, positions_per_dp=1024)
        full = predict(self.config)
        for key in ("model_flops", "hypothetical_step_ms", "peak_memory_bytes", "stages"):
            self.assertEqual(long[key], full[key])
        train["global_batch_size"] = 17  # independent nominal batch
        train["packed"] = dict(microbatches=3, positions_per_dp=2048,
                               microbatch_positions=[512, 1024, 512])
        varied = predict(self.config, audit=True)
        self.assertEqual(varied["packing"]["mode"], "explicit")
        self.assertEqual(varied["model_flops"], long["model_flops"] + 2 * short["model_flops"])
        rows = [r for r in varied["precision_audit"] if r["name"] == "expert.gate"
                and r["layer"] == 0 and r["phase"] == "dw"]
        self.assertEqual([r["microbatch_indices"] for r in rows], [[1], [0, 2]])
        self.assertEqual([r["gradient_accumulation_executions"] for r in rows], [1, 1])
        # One PP stage with no asynchronous lanes executes all services in series.
        services = varied["stages"][0]["service_ms"]
        self.assertAlmostEqual(varied["hypothetical_step_ms"], sum(services.values()))
        # Sparse updates use the maximum pack length over all three microbatches.
        train.pop("packed")
        train["global_batch_size"] = 48
        reference = predict(self.config)
        self.assertEqual(services["optimizer_compute"],
                         reference["stages"][0]["service_ms"]["optimizer_compute"])
        first = next(p for p in varied["critical_path"] if p["id"].startswith("F/"))
        self.assertTrue(first["id"].startswith("F/0/0/"))

    def test_invalid_packing(self):
        train = self.config["training"]
        train["sequence_length"] = 128
        for packed in ({}, dict(microbatches=0, positions_per_dp=128),
                       dict(microbatches=2, positions_per_dp=129),
                       dict(microbatches=2, positions_per_dp=272),
                       dict(microbatches=2, positions_per_dp=144, microbatch_positions=[16, 112]),
                       dict(microbatches=2, positions_per_dp=144, microbatch_positions=[17, 127]),
                       dict(microbatches=2, positions_per_dp=144, microbatch_positions=[144]),
                       dict(microbatches=2, positions_per_dp=144, step_ms=1)):
            train["packed"] = packed
            with self.subTest(packed=packed), self.assertRaises(ValueError):
                predict(self.config)
        train["packed"] = dict(microbatches=2, positions_per_dp=64)
        train["effective_tokens_per_step"] = 1025
        with self.assertRaisesRegex(ValueError, "effective_tokens_per_step"):
            predict(self.config)

    def test_wave_cp_and_head_rows_conserve_tokens(self):
        train = self.config["training"]
        train.update(world_size=16, cp=8, sequence_length=256, global_batch_size=8)
        packed = train["packed"] = dict(microbatches=2, positions_per_dp=512,
                                        microbatch_cp=[8, 4], microbatch_head_rows=[0, 20])
        varied = predict(self.config, audit=True)
        self.assertEqual(varied["packing"]["physical_positions"], 1024)
        rows = [r for r in varied["precision_audit"] if r["phase"] == "forward"]
        for name, port, expected in (("head.output", "x", [1, 20]),
                                     ("attention.q1", "x", [32, 32])):
            actual = [r["inputs"][port]["shape"][0] for r in rows if r["name"] == name
                      and r["layer"] in (0, 40)]
            self.assertEqual(actual, expected)
        self.assertEqual([r["wire"]["elements"] for r in rows
                          if r["name"] == "compressed.kv" and r["layer"] == 2], [128*512, 64*512])
        flops = 0
        for cp, kept in ((8, 0), (4, 20)):
            single = deepcopy(self.config)
            single["training"].pop("packed")
            single["training"].update(sequence_length=32*cp, cp=cp, global_batch_size=16//cp)
            single["model"]["head_rows"] = kept
            flops += predict(single)["model_flops"]
        self.assertEqual(varied["model_flops"], flops)
        with self.assertRaisesRegex(ValueError, "either model.head_rows"):
            predict(dict(self.config, model=dict(self.config["model"], head_rows=1)))
        fixed = dict(train, packed=dict(microbatches=2, positions_per_dp=512))
        with self.assertRaisesRegex(ValueError, "model.head_rows must be int"):
            predict(dict(self.config, training=fixed, model=dict(head_rows=[1, 2])))
        for field, values in (("microbatch_cp", [0, 4]), ("microbatch_cp", [8, 16]),
                              ("microbatch_cp", [3, 4]), ("microbatch_head_rows", [5]),
                              ("microbatch_head_rows", [0, 33]), ("microbatch_head_rows", [True, 8])):
            with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                predict(dict(self.config, training=dict(train, packed=dict(packed, **{field: values}))))

    def test_sparse_update_uses_largest_lookup_count_across_cp_groups(self):
        packed = dict(microbatches=2, positions_per_dp=104, microbatch_positions=[56, 48],
                      microbatch_cp=[1, 8])
        train = dict(framework="titan", world_size=8, ep=2, cp=8, sequence_length=64,
                     global_batch_size=2, packed=packed)
        config = dict(training=train, hardware=dict(gpu="H200"), model=dict(document_lengths=[8]*8))
        rows = [r for r in predict(config, audit=True)["precision_audit"] if r["layer"] == 1]
        # Seven singleton documents have no history. Eight length-six documents
        # produce 96 local references, even though the wave has fewer local rows.
        lookups = [r["inputs"]["values"]["shape"] for r in rows if r["name"] == "engram.lookup"]
        self.assertEqual(lookups, [[0, 256], [96, 256]])
        update, = [r for r in rows if r["name"] == "engram.adamw"]
        self.assertEqual(update["output_shape"], [2*96, 256])

    def test_interleaved_update_and_short_tail(self):
        self.config["hardware"]["gpu"] = "B300"
        self.config["training"].update(framework="megatron", world_size=160, cp=8, pp=10, vpp=2,
                                       global_batch_size=24, sequence_length=8192,
                                       overlap_grad_reduce=True, overlap_param_gather=True)
        self.config["model"].update(precision="fp8", optimizer_shard=True, fsdp=1)
        report = predict(self.config)
        self.assertEqual(report["config"]["training"]["waves"], 12)
        self.assertEqual(len(report["stages"]), 10)
        self.assertGreater(report["hypothetical_step_ms"], report["lower_bound_ms"])
        self.assertTrue(any("send" in task["id"] for task in report["critical_path"]))
        self.assertTrue(all(s["service_ms"]["pipeline_comm"] > 0 for s in report["stages"]))
        self.config["training"]["overlap_p2p_comm_warmup_flush"] = False
        synchronous = predict(self.config)
        self.assertEqual(synchronous["stages"], report["stages"])
        self.assertGreater(synchronous["hypothetical_step_ms"], report["hypothetical_step_ms"])

    def test_isolated_key_and_stability(self):
        self.config["hardware"].update(device_id="synthetic", software_id="unit",
                                       condition_id="isolated-test")
        reference = predict(self.config, catalog=True)
        key = next(k for k, spec in reference["primitive_catalog"].items()
                   if spec["kind"] == "operator" and spec["stage"] == "forward")
        point = dict(key=key, groups_ns=[[10**9]*30 for _ in range(3)], warmup=5,
                     resolution_ns=1, timestamps=True, counters=True)
        table = dict(source="isolated_microbenchmark", points=[point])
        self.config["microbenchmarks"] = table
        self.config["hardware"]["reserve_gib"] = 0
        self.config["training"]["effective_tokens_per_step"] = 2048
        estimate = predict(self.config)
        self.assertEqual(estimate["measured_keys"], [key])
        self.assertGreater(estimate["step_ms"], reference["step_ms"])
        for bad in (dict(warmup=4), dict(groups_ns=[[100]*30]*2),
                    dict(groups_ns=[[100]*30, [100]*30, [106]*30]),
                    dict(key="unmatched"), dict(stage_ms=1)):
            table["points"] = [dict(point, **bad)]
            with self.assertRaises(ValueError):
                predict(self.config)
        table.update(source="training", points=[point])
        with self.assertRaises(ValueError):
            predict(self.config)


if __name__ == "__main__":
    unittest.main()
